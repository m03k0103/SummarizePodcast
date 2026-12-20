# -*- coding: utf-8 -*-
"""
Source/gemini_asr.py - Gemini マルチモーダル音声認識・モデル優先順位・チャンク分割・フォールバック
"""

import contextlib
import json
import re
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

from audio_chunker import (
    adjust_timestamps,
    build_chunk_prompt,
    extract_speaker_profile_and_tail,
    format_transcribe_annotations,
    get_audio_duration,
    normalize_transcript_style,
    split_audio_into_chunks,
)
from download_and_summarize_podcast import find_ffmpeg
from output_store import format_duration


class NullReporter:
    """進捗出力を行わないデフォルトレポーター（テスト・サイレント実行用）"""

    def write(self, message: str) -> None:
        pass

    def caption(self, message: str) -> None:
        pass

    def info(self, message: str) -> None:
        pass

    def spinner(self, message: str):
        return contextlib.nullcontext()

    def progress(self, ratio: float, text: str = "") -> None:
        pass

    def progress_done(self) -> None:
        pass


class ConsoleReporter(NullReporter):
    """標準出力へ進捗を表示する CLI 用レポーター"""

    def write(self, message: str) -> None:
        print(message, flush=True)

    def caption(self, message: str) -> None:
        print(message, flush=True)

    def info(self, message: str) -> None:
        print(message, flush=True)

    def spinner(self, message: str):
        print(message, flush=True)
        return contextlib.nullcontext()

    def progress(self, ratio: float, text: str = "") -> None:
        clamped = max(0.0, min(1.0, float(ratio)))
        pct = int(round(clamped * 100))
        if text:
            print(f"[{pct:3d}%] {text}", flush=True)


GEMINI_ASR_FALLBACK_ORDER = [
    "gemini-transcribe-1",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-transcribe",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]
TRANSCRIBE_MAX_DURATION_SEC = 50 * 60  # 50分未満限定 (gemini-3.5-transcribe の 98,304トークン上限対策)
GEMINI_MONOLOGUE_CHUNK_MINUTES: dict[str, int | None] = {
    "gemini-transcribe-1": None,  # 一人語りは分割なし
    "gemini-3.5-transcribe": 45,
    "gemini-3.6-flash": 25,
    "gemini-3.8-flash": 25,
    "gemini-3.5-flash-lite": 25,
    "gemini-3.1-flash-lite": 25,
}
GEMINI_DIALOGUE_CHUNK_MINUTES: dict[str, int] = {
    "gemini-transcribe-1": 14,  # 話者分離ありは14分分割
}
DEFAULT_MONOLOGUE_CHUNK_MINUTES = 25
DIALOGUE_CHUNK_MINUTES = 15
RESPLIT_MARGIN_SEC = 3 * 60  # split_audio_into_chunks の min_chunk_minutes=3 吸収マージン
RETRY_BACKOFF_DELAYS = (4, 8)  # 503/429 リトライ待機秒数（計3回試行）


def get_chunk_minutes_for_model(model_name: str, is_monologue: bool) -> int | None:
    """モデルと出演者構成に応じた標準チャンク分割分数（分）を返す（None は分割なし）"""
    clean_model = (model_name or "gemini-transcribe-1").strip()
    if clean_model.startswith("models/"):
        clean_model = clean_model[len("models/"):]
    if not is_monologue:
        return GEMINI_DIALOGUE_CHUNK_MINUTES.get(clean_model, DIALOGUE_CHUNK_MINUTES)
    if clean_model in GEMINI_MONOLOGUE_CHUNK_MINUTES:
        return GEMINI_MONOLOGUE_CHUNK_MINUTES[clean_model]
    return DEFAULT_MONOLOGUE_CHUNK_MINUTES


def needs_fallback_resplit(try_model: str, duration_sec: float | None, is_monologue: bool) -> bool:
    """フォールバック先モデルに対して現在の音声尺が推奨チャンク上限を超過しているか判定"""
    if duration_sec is None or duration_sec <= 0:
        return False
    target_min = get_chunk_minutes_for_model(try_model, is_monologue)
    if target_min is None or target_min <= 0:
        return False
    return duration_sec > (target_min * 60 + RESPLIT_MARGIN_SEC)


def build_asr_candidate_models(selected_model: str, duration_sec: float | None = None) -> list[str]:
    """音声尺(gemini-3.5-transcribe の50分未満制限)と優先順位に基づきASR候補モデルリストを構築"""
    clean_model = (selected_model or "gemini-transcribe-1").strip()
    if clean_model.startswith("models/"):
        clean_model = clean_model[len("models/"):]

    allow_transcribe = duration_sec is not None and 0 < duration_sec < TRANSCRIBE_MAX_DURATION_SEC
    candidates: list[str] = []

    if clean_model != "gemini-3.5-transcribe" or allow_transcribe:
        candidates.append(clean_model)

    for fallback in GEMINI_ASR_FALLBACK_ORDER:
        if fallback == "gemini-3.5-transcribe" and not allow_transcribe:
            continue
        if fallback not in candidates:
            candidates.append(fallback)
    return candidates


def _build_interactions_request_body(file_uri: str, is_monologue: bool) -> dict:
    """gemini-transcribe-1 用 Interactions API リクエストボディを構築"""
    mode_cfg: dict = {
        "type": "verbatim",
        "timestamp_granularities": ["word"],
    }
    if not is_monologue:
        mode_cfg["diarization_mode"] = "speaker"
    return {
        "model": "gemini-transcribe-1",
        "input": [
            {
                "type": "audio",
                "uri": file_uri,
                "mime_type": "audio/mp3",
            }
        ],
        "generation_config": {
            "transcription_config": {
                "mode": mode_cfg,
            }
        },
        "store": False,
    }


def _extract_interactions_transcript_and_annotations(resp: dict) -> tuple[str, list[dict]]:
    """Interactions API レスポンス（outputs / steps 形式）から全文テキストとアノテーションを抽出"""
    text_parts: list[str] = []
    annotations: list[dict] = []

    outputs = resp.get("outputs")
    if isinstance(outputs, list):
        for item in outputs:
            if not isinstance(item, dict):
                continue
            if item.get("text"):
                text_parts.append(str(item["text"]))
            anns = item.get("annotations")
            if isinstance(anns, list):
                annotations.extend(a for a in anns if isinstance(a, dict))

    if not text_parts:
        steps = resp.get("steps")
        if isinstance(steps, list):
            for step in steps:
                if not isinstance(step, dict):
                    continue
                contents = step.get("content")
                if not isinstance(contents, list):
                    continue
                for content_item in contents:
                    if not isinstance(content_item, dict):
                        continue
                    if content_item.get("text"):
                        text_parts.append(str(content_item["text"]))
                    anns = content_item.get("annotations")
                    if isinstance(anns, list):
                        annotations.extend(a for a in anns if isinstance(a, dict))

    full_text = "".join(text_parts).strip()
    if not full_text and resp.get("output_text"):
        full_text = str(resp["output_text"]).strip()
    return full_text, annotations


def _transcribe_single_audio_file_with_gemini(
    audio_path: Path,
    api_key: str,
    model_name: str,
    prompt: str,
    caption_prefix: str = "",
    duration_sec: float | None = None,
    is_monologue: bool = False,
    fallback_resplit_fn=None,
    reporter: NullReporter | None = None,
) -> str:
    """単一の音声ファイルを Gemini File API 経由でアップロードし文字起こしを実行"""
    rep = reporter if reporter is not None else NullReporter()

    clean_key = api_key.strip()
    file_size = audio_path.stat().st_size
    display_name = audio_path.name

    prefix_str = f"[{caption_prefix}] " if caption_prefix else ""
    rep.caption(f"{prefix_str}☁️ Gemini File API へ音声ファイル ({display_name}, {file_size / (1024 * 1024):.1f} MB) をアップロード中...")

    # 1. Resumable Upload の初期化
    init_url = "https://generativelanguage.googleapis.com/upload/v1beta/files"
    init_headers = {
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(file_size),
        "X-Goog-Upload-Header-Content-Type": "audio/mp3",
        "Content-Type": "application/json",
        "x-goog-api-key": clean_key,
    }
    init_body = json.dumps({"file": {"display_name": display_name}}).encode("utf-8")
    init_req = urllib.request.Request(init_url, data=init_body, headers=init_headers, method="POST")

    try:
        with urllib.request.urlopen(init_req, timeout=60) as resp:
            upload_url = resp.headers.get("X-Goog-Upload-URL")
    except urllib.error.HTTPError as e:
        err_msg = e.read().decode("utf-8", errors="ignore")
        raise ValueError(f"Gemini 音声アップロード初期化エラー ({e.code}): {err_msg}")

    if not upload_url:
        raise ValueError("Gemini Upload URL の取得に失敗しました。")

    file_name = None
    file_uri = None

    try:
        # 2. 音声バイナリのアップロード
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        upload_headers = {
            "Content-Length": str(file_size),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        }
        upload_req = urllib.request.Request(upload_url, data=audio_bytes, headers=upload_headers, method="POST")

        with urllib.request.urlopen(upload_req, timeout=300) as resp:
            file_info = json.loads(resp.read().decode("utf-8")).get("file", {})

        file_name = file_info.get("name")
        file_uri = file_info.get("uri")

        if not file_uri or not file_name:
            raise ValueError(f"アップロード後のファイル情報取得に失敗しました: {file_info}")

        # 3. サーバー側での音声ファイル前処理待ち
        with rep.spinner(f"{prefix_str}Gemini クラウド側で音声ファイルを解析・前処理中..."):
            max_wait = 180
            elapsed = 0
            while file_info.get("state") == "PROCESSING" and elapsed < max_wait:
                time.sleep(3)
                elapsed += 3
                get_url = f"https://generativelanguage.googleapis.com/v1beta/{file_name}"
                with urllib.request.urlopen(urllib.request.Request(get_url, headers={"x-goog-api-key": clean_key}), timeout=30) as resp:
                    file_info = json.loads(resp.read().decode("utf-8"))

        if file_info.get("state") == "FAILED":
            raise ValueError("Gemini サーバー側での音声ファイル処理に失敗しました。")

        # 4. generateContent による文字起こし＆話者分離 (フォールバック機構付き)
        candidate_models = build_asr_candidate_models(model_name, duration_sec=duration_sec)

        req_body = {
            "contents": [
                {
                    "parts": [
                        {
                            "file_data": {
                                "mime_type": "audio/mp3",
                                "file_uri": file_uri,
                            }
                        },
                        {
                            "text": prompt,
                        },
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
            },
            "safetySettings": [
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_CIVIC_INTEGRITY", "threshold": "BLOCK_NONE"},
            ],
        }

        last_error = None
        for try_model in candidate_models:
            if fallback_resplit_fn is not None and needs_fallback_resplit(try_model, duration_sec, is_monologue):
                target_chunk_min = get_chunk_minutes_for_model(try_model, is_monologue)
                rep.caption(f"{prefix_str}🔄 {try_model} 向けに {target_chunk_min} 分単位へ再分割して処理を継続します...")
                return fallback_resplit_fn(try_model, target_chunk_min)

            rep.caption(f"{prefix_str}🧠 Gemini ({try_model}) で音声認識と話者分離を実行中...")
            is_interactions = try_model == "gemini-transcribe-1"
            if is_interactions:
                gen_url = "https://generativelanguage.googleapis.com/v1beta/interactions"
                payload_obj = _build_interactions_request_body(file_uri, is_monologue)
            else:
                gen_url = f"https://generativelanguage.googleapis.com/v1beta/models/{try_model}:generateContent"
                payload_obj = req_body

            gen_req = urllib.request.Request(
                gen_url,
                data=json.dumps(payload_obj).encode("utf-8"),
                headers={"Content-Type": "application/json", "x-goog-api-key": clean_key},
                method="POST",
            )

            max_attempts = len(RETRY_BACKOFF_DELAYS) + 1
            for attempt in range(max_attempts):
                try:
                    with urllib.request.urlopen(gen_req, timeout=300) as resp:
                        gen_resp = json.loads(resp.read().decode("utf-8"))

                    if is_interactions:
                        full_transcript, annotations = _extract_interactions_transcript_and_annotations(gen_resp)
                        has_loop = bool(re.search(r"(.{2,30}?)\1{8,}", full_transcript))
                        if full_transcript and not has_loop:
                            if annotations:
                                return format_transcribe_annotations(
                                    full_transcript,
                                    annotations,
                                    is_monologue=is_monologue,
                                )
                            return normalize_transcript_style(full_transcript, is_monologue=is_monologue)
                        elif has_loop:
                            last_error = f"{try_model}: 異常な繰り返し（ループ）を検出しました"
                        else:
                            status_val = gen_resp.get("status", "UNKNOWN")
                            last_error = f"{try_model}: 生成テキストが空でした (status: {status_val})"
                    else:
                        candidates = gen_resp.get("candidates", [])
                        if candidates:
                            cand = candidates[0]
                            finish_reason = cand.get("finishReason", "UNKNOWN")
                            parts = cand.get("content", {}).get("parts", [])

                            text_chunks = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text") and not p.get("thought")]
                            if not text_chunks:
                                text_chunks = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]

                            full_transcript = "".join(text_chunks).strip()

                            # リピートループ（異常な繰り返し）の検出
                            has_loop = bool(re.search(r"(.{2,30}?)\1{8,}", full_transcript))
                            if full_transcript and not has_loop:
                                return normalize_transcript_style(full_transcript, is_monologue=is_monologue)
                            elif has_loop:
                                last_error = f"{try_model}: 異常な繰り返し（ループ）を検出しました"
                            else:
                                last_error = f"{try_model}: 生成テキストが空でした (finishReason: {finish_reason})"
                        else:
                            prompt_fb = gen_resp.get("promptFeedback", {})
                            last_error = f"{try_model}: 候補が返されませんでした (promptFeedback: {prompt_fb})"

                    rep.caption(f"⚠️ {last_error}。代替モデルへフォールバックします...")
                    break

                except urllib.error.HTTPError as e:
                    err_body = e.read().decode("utf-8", errors="ignore")
                    last_error = f"{try_model} (HTTP {e.code}): {err_body}"
                    if e.code in (429, 503) and attempt < max_attempts - 1:
                        wait_sec = RETRY_BACKOFF_DELAYS[attempt]
                        rep.caption(f"⚠️ {try_model} が混雑中 (HTTP {e.code})。{wait_sec}秒待機後に再試行します... ({attempt + 1}/{len(RETRY_BACKOFF_DELAYS)})")
                        time.sleep(wait_sec)
                        continue
                    else:
                        rep.caption(f"⚠️ {last_error}。代替モデルへフォールバックします...")
                        break
                except Exception as e:
                    last_error = f"{try_model} 通信エラー: {e}"
                    rep.caption(f"⚠️ {last_error}。代替モデルへフォールバックします...")
                    break

        raise ValueError(f"すべてのGeminiモデルで文字起こしに失敗しました。最新エラー: {last_error}")

    finally:
        # 5. クリーンアップ (Googleサーバー上の一時ファイル削除)
        if file_name:
            try:
                del_url = f"https://generativelanguage.googleapis.com/v1beta/{file_name}"
                del_req = urllib.request.Request(del_url, headers={"x-goog-api-key": clean_key}, method="DELETE")
                with urllib.request.urlopen(del_req, timeout=30):
                    pass
            except Exception:
                pass


def transcribe_audio_with_gemini(
    audio_path: Path,
    api_key: str,
    model_name: str = "gemini-transcribe-1",
    podcast_title: str = "",
    chunk_minutes: int | None = None,
    is_monologue: bool = False,
    base_offset_sec: int = 0,
    _allow_fallback_resplit: bool = True,
    reporter: NullReporter | None = None,
) -> str:
    """
    Gemini Files REST API を用いて音声を文字起こし。
    長尺音声はモデルおよび出演者構成に応じた分割分数（一人語り: gemini-transcribe-1 は分割なし、
    gemini-3.5-transcribe は45分、その他汎用モデルは25分 / 複数人対談: gemini-transcribe-1 は14分、
    その他モデルは15分）で自動チャンク分割し、前パートの文脈を引き継いで結合する。
    """
    rep = reporter if reporter is not None else NullReporter()

    if chunk_minutes is None:
        chunk_minutes = get_chunk_minutes_for_model(model_name, is_monologue)

    ffmpeg_path = find_ffmpeg()
    duration_sec = 0.0
    if ffmpeg_path:
        try:
            duration_sec = get_audio_duration(audio_path, ffmpeg_path)
        except Exception:
            duration_sec = 0.0

    # 分割なし指定、分割閾値以下、または ffmpeg 検出不能な場合は単一処理
    if not ffmpeg_path or chunk_minutes is None or chunk_minutes <= 0 or duration_sec <= chunk_minutes * 60:
        prompt = build_chunk_prompt(
            podcast_title=podcast_title,
            chunk_index=1,
            total_chunks=1,
            is_monologue=is_monologue,
        )
        resplit_used = {"flag": False}
        resplit_cb = None
        if ffmpeg_path and _allow_fallback_resplit:
            def resplit_cb(fb_model: str, fb_chunk_min: int) -> str:
                resplit_used["flag"] = True
                return transcribe_audio_with_gemini(
                    audio_path=audio_path,
                    api_key=api_key,
                    model_name=fb_model,
                    podcast_title=podcast_title,
                    chunk_minutes=fb_chunk_min,
                    is_monologue=is_monologue,
                    base_offset_sec=base_offset_sec,
                    _allow_fallback_resplit=False,
                    reporter=rep,
                )

        raw_text = _transcribe_single_audio_file_with_gemini(
            audio_path=audio_path,
            api_key=api_key,
            model_name=model_name,
            prompt=prompt,
            duration_sec=duration_sec if duration_sec > 0 else None,
            is_monologue=is_monologue,
            fallback_resplit_fn=resplit_cb,
            reporter=rep,
        )
        if not resplit_used["flag"] and base_offset_sec > 0:
            return adjust_timestamps(raw_text, base_offset_sec)
        return raw_text

    # 分割閾値超の場合はチャンク分割処理
    chunks = split_audio_into_chunks(audio_path, ffmpeg_path, chunk_minutes=chunk_minutes)
    total_chunks = len(chunks)
    split_reason = "一人語りの文脈維持" if is_monologue else "話者分離の精度維持"
    clean_display_model = (model_name or "gemini-transcribe-1").strip()
    if clean_display_model.startswith("models/"):
        clean_display_model = clean_display_model[len("models/"):]
    rep.info(
        f"⏱️ 長尺音声（{format_duration(duration_sec)}）を検出しました。"
        f"{split_reason}および {clean_display_model} の安定処理のため {total_chunks} 個のパート（各 {chunk_minutes} 分）に自動分割して順次文字起こしを実行します。"
    )

    transcripts = []
    accumulated_speakers = []
    last_tail = ""
    temp_dir_to_clean = None

    try:
        rep.progress(0.0, text="音声チャンクの文字起こしを開始します...")
        for idx, (chunk_file, start_sec, dur_sec) in enumerate(chunks):
            if chunk_file != audio_path and chunk_file.parent.name.startswith("audio_chunks_"):
                temp_dir_to_clean = chunk_file.parent

            part_num = idx + 1
            abs_start_sec = base_offset_sec + start_sec
            start_str = format_duration(abs_start_sec, allow_zero=True)
            end_str = format_duration(abs_start_sec + dur_sec, allow_zero=True)
            caption_prefix = f"パート {part_num}/{total_chunks} ({start_str}〜{end_str})"
            rep.progress(idx / total_chunks, text=f"🎙️ {caption_prefix} を処理中...")

            # コンテキスト引き継ぎプロンプトの構築
            prompt = build_chunk_prompt(
                podcast_title=podcast_title,
                chunk_index=part_num,
                total_chunks=total_chunks,
                previous_speakers=accumulated_speakers,
                previous_tail=last_tail,
                is_monologue=is_monologue,
            )

            resplit_used = {"flag": False}
            resplit_cb = None
            if _allow_fallback_resplit:
                def resplit_cb(
                    fb_model: str,
                    fb_chunk_min: int,
                    _cfile: Path = chunk_file,
                    _offset: int = abs_start_sec,
                    _rstate: dict = resplit_used,
                ) -> str:
                    _rstate["flag"] = True
                    return transcribe_audio_with_gemini(
                        audio_path=_cfile,
                        api_key=api_key,
                        model_name=fb_model,
                        podcast_title=podcast_title,
                        chunk_minutes=fb_chunk_min,
                        is_monologue=is_monologue,
                        base_offset_sec=_offset,
                        _allow_fallback_resplit=False,
                        reporter=rep,
                    )

            # チャンク文字起こし実行
            raw_chunk_text = _transcribe_single_audio_file_with_gemini(
                audio_path=chunk_file,
                api_key=api_key,
                model_name=model_name,
                prompt=prompt,
                caption_prefix=caption_prefix,
                duration_sec=dur_sec,
                is_monologue=is_monologue,
                fallback_resplit_fn=resplit_cb,
                reporter=rep,
            )

            # 相対タイムスタンプに開始秒数を加算（サブ分割時は既に絶対時間補正済みのため二重加算を防止）
            adjusted_text = raw_chunk_text if resplit_used["flag"] else adjust_timestamps(raw_chunk_text, abs_start_sec)
            transcripts.append(adjusted_text)

            # 次パートへの引き継ぎコンテキストを抽出
            found_spks, tail = extract_speaker_profile_and_tail(raw_chunk_text)
            for spk in found_spks:
                if spk not in accumulated_speakers:
                    accumulated_speakers.append(spk)
            last_tail = tail

            # チャンク一時ファイルの削除
            if chunk_file != audio_path and chunk_file.exists():
                try:
                    chunk_file.unlink()
                except Exception:
                    pass

        rep.progress(1.0, text=f"✅ 全 {total_chunks} パートの文字起こしが完了しました！結合中...")

    finally:
        if temp_dir_to_clean and temp_dir_to_clean.exists():
            try:
                shutil.rmtree(temp_dir_to_clean, ignore_errors=True)
            except Exception:
                pass

    # シームレスに結合し、全チャンク・全モデルのスタイルを最終統一
    full_transcript = normalize_transcript_style("\n\n".join(transcripts), is_monologue=is_monologue)
    return full_transcript
