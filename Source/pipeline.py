# -*- coding: utf-8 -*-
"""
Source/pipeline.py - Haas 推論・言語判定・音声ダウンロード・エピソード処理パイプライン
"""

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

from audio_chunker import (
    format_whisper_segments,
    normalize_transcript_style,
)
from download_and_summarize_podcast import (
    find_ffmpeg,
    generate_english_summary,
    generate_japanese_summary,
    load_whisper_model,
    transcribe_audio,
)
from gemini_asr import (
    ConsoleReporter,
    NullReporter,
    transcribe_audio_with_gemini,
)
from output_store import (
    find_output_file,
    format_date_ymd,
    get_podcast_output_dir,
    sanitize_filename,
)
from state_store import save_processed_guid

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HAAS_MODEL_ID = "StudioYebisu-ship-it/Haas-ja-v1.0-Ternary"
HAAS_MODEL_PATH = PROJECT_ROOT / "models" / "haas-ja-ternary.safetensors"
HAAS_MODEL_SIZE = 174_627_045
HAAS_MODEL_SHA256 = "d213d05ce39b86a345ed165eec036d3620b040c0945ca66508297b98d3b5d84f"

__all__ = [
    "ConsoleReporter",
    "HAAS_MODEL_ID",
    "HAAS_MODEL_PATH",
    "HAAS_MODEL_SHA256",
    "HAAS_MODEL_SIZE",
    "NullReporter",
    "compute_file_sha256",
    "download_episode_audio",
    "ensure_haas_model",
    "execute_episode_pipeline",
    "is_japanese_podcast",
    "load_haas_model_uncached",
    "transcribe_with_haas",
]


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """ファイルをチャンク単位で読み込み SHA-256 ダイジェストを算出"""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def ensure_haas_model(model_path: Path | None = None) -> Path:
    """Haas モデル重みの存在とサイズ/SHA-256 を検証し、未取得ならダウンロード"""
    target_path = model_path if model_path is not None else HAAS_MODEL_PATH
    if target_path.exists() and target_path.stat().st_size == HAAS_MODEL_SIZE:
        return target_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{HAAS_MODEL_ID}/resolve/main/haas-ja-ternary.safetensors"
    temp_path = target_path.with_suffix(".safetensors.tmp")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "PodcastAISummarizer/1.0"})
        with urllib.request.urlopen(request, timeout=300) as response, open(temp_path, "wb") as out:
            shutil.copyfileobj(response, out)
        if temp_path.stat().st_size != HAAS_MODEL_SIZE:
            raise ValueError("Haas モデルのダウンロードサイズが一致しません。")
        digest = compute_file_sha256(temp_path)
        if digest != HAAS_MODEL_SHA256:
            raise ValueError("Haas モデルの SHA-256 検証に失敗しました。")
        temp_path.replace(target_path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise
    return target_path


def load_haas_model_uncached(model_path: str):
    """キャッシュを使用せず Haas モデルをロード"""
    import torch
    from haas import Haas, inference_dtype

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    return Haas.load(model_path, device=device, dtype=inference_dtype(device))


def transcribe_with_haas(
    audio_path: Path,
    model_loader=None,
    reporter: NullReporter | None = None,
) -> str:
    """Haas-ja-v1.0-Ternary による日本語ローカル文字起こし"""
    from haas import load_audio, segments

    rep = reporter if reporter is not None else NullReporter()
    loader = model_loader if model_loader is not None else load_haas_model_uncached

    model_path = ensure_haas_model()
    model = loader(str(model_path))
    ffmpeg_path = find_ffmpeg()
    if not ffmpeg_path:
        raise RuntimeError("Haas の音声デコードには FFmpeg が必要です。FFmpeg のパスを確認してください。")
    with tempfile.TemporaryDirectory(prefix="haas_asr_") as temp_dir:
        wav_path = Path(temp_dir) / "audio.wav"
        command = [ffmpeg_path, "-y", "-i", str(audio_path), "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path)]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        wave = load_audio(str(wav_path))
    parts = list(segments(wave))
    if not parts:
        return ""
    rep.progress(0.0, text="Haas で日本語音声を認識中...")
    segments_out: list[dict] = []
    offset_samples = 0
    try:
        for index, part in enumerate(parts, 1):
            start_sec = offset_samples / 16000.0
            part_text = model.transcribe([part])[0]
            if part_text and part_text.strip():
                segments_out.append({"start": start_sec, "text": part_text.strip()})
            offset_samples += len(part)
            rep.progress(index / len(parts), text=f"Haas 文字起こし: {index}/{len(parts)} パート")
    finally:
        rep.progress_done()
    if not segments_out:
        return ""
    return normalize_transcript_style(format_whisper_segments(segments_out), is_monologue=True)


def is_japanese_podcast(
    podcast_name: str = "",
    feed_language: str = "",
    text_sample: str = "",
    saved_lang: str | None = None,
) -> bool:
    """
    番組が日本語ポッドキャストかどうかを判定。
    1. saved_podcasts に設定がある場合はそれを優先 ("ja" / "en")
    2. フィード言語コード（ja, ja-JP 等）の判定
    3. 番組名やテキストサンプルの日本語文字（ひらがな・カタカナ・漢字）の含有判定
    """
    if saved_lang:
        return saved_lang.lower().startswith("ja")
    if feed_language and feed_language.lower().startswith("ja"):
        return True
    combined = f"{podcast_name} {text_sample}"
    ja_chars = len(re.findall(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]", combined))
    return ja_chars >= 5


def download_episode_audio(
    ep_title: str,
    ep_media_url: str,
    podcast_name: str = "",
    ep_published: str = "",
    ep_guid: str = "",
) -> tuple[Path, bool]:
    """
    エピソードの音声（.mp3）をダウンロードして保存。
    既存ファイルが存在する場合はダウンロードをスキップしてそのパスを返却。
    戻り値: (audio_path, is_downloaded: bool)
    """
    safe_title = sanitize_filename(ep_title)
    ymd = format_date_ymd(ep_published)
    prefix = ymd if ymd else (ep_guid if ep_guid else "")
    output_base = f"{prefix}_{safe_title}" if prefix else safe_title

    target_dir = get_podcast_output_dir(podcast_name)
    audio_path = target_dir / f"{output_base}.mp3"

    existing_audio = find_output_file(output_base, ".mp3", podcast_name)
    if not existing_audio and ep_guid:
        legacy_base = f"{ep_guid}_{safe_title}"
        existing_audio = find_output_file(legacy_base, ".mp3", podcast_name)

    if existing_audio and existing_audio.exists() and existing_audio.stat().st_size > 0:
        return existing_audio, False

    if not ep_media_url:
        raise ValueError(f"エピソード「{ep_title}」の音声 URL が取得できませんでした。")

    req = urllib.request.Request(ep_media_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(audio_path, "wb") as out:
        shutil.copyfileobj(resp, out)

    return audio_path, True


def execute_episode_pipeline(
    ep_title: str,
    ep_guid: str,
    ep_media_url: str,
    model_size: str,
    llm_prov: str,
    podcast_key: str | None = None,
    is_latest: bool = False,
    asr_engine: str = "gemini",
    gemini_key: str | None = None,
    gemini_model: str = "gemini-transcribe-1",
    podcast_name: str = "",
    is_monologue: bool = False,
    ep_published: str = "",
    podcast_language: str = "ja",
    whisper_model_loader=None,
    haas_model_loader=None,
    reporter: NullReporter | None = None,
) -> tuple[str, str, str]:
    """1エピソードをダウンロード -> 文字起こし(Whisper / Gemini / Haas) -> 要約 -> 保存 -> GUID更新"""
    rep = reporter if reporter is not None else NullReporter()
    w_loader = whisper_model_loader if whisper_model_loader is not None else load_whisper_model
    h_loader = haas_model_loader if haas_model_loader is not None else load_haas_model_uncached

    safe_title = sanitize_filename(ep_title)
    ymd = format_date_ymd(ep_published)
    prefix = ymd if ymd else (ep_guid if ep_guid else "")
    output_base = f"{prefix}_{safe_title}" if prefix else safe_title

    # ポッドキャストごとの保存先ディレクトリを取得
    target_dir = get_podcast_output_dir(podcast_name)

    txt_path = target_dir / f"{output_base}.txt"
    ja_path = target_dir / f"{output_base}.summary.ja.md"
    en_path = target_dir / f"{output_base}.summary.en.md"

    # 既存の音声ファイル探索（新YYYYMMDD優先、旧GUIDフォールバック）
    existing_audio = find_output_file(output_base, ".mp3", podcast_name)
    if not existing_audio and ep_guid:
        legacy_base = f"{ep_guid}_{safe_title}"
        existing_audio = find_output_file(legacy_base, ".mp3", podcast_name)

    if existing_audio and existing_audio.exists() and existing_audio.stat().st_size > 0:
        rep.write(f"📁 **既存のローカル音声ファイルを使用します:** `{existing_audio.name}`")
        audio_path = existing_audio
    else:
        rep.write(f"📥 **ステップ 1/3: 音声をダウンロード中... ({target_dir.name} フォルダに保存)**")
        rep.caption(f"URL: `{ep_media_url}`")
        audio_path, _ = download_episode_audio(
            ep_title=ep_title,
            ep_media_url=ep_media_url,
            podcast_name=podcast_name,
            ep_published=ep_published,
            ep_guid=ep_guid,
        )
        rep.write(f"✅ 音声ファイル保存完了: `{audio_path.name}`")

    # 文字起こし実行
    if asr_engine == "gemini":
        if not gemini_key:
            raise ValueError("Gemini 文字起こしを利用するには Gemini API Key の設定が必要です。")
        mode_label = "（一人語りモード）" if is_monologue else "＆話者分離"
        rep.write(f"🎙️ **ステップ 2/3: Gemini ({gemini_model}) マルチモーダルで文字起こし{mode_label}を実行中...**")
        full_title = f"{podcast_name} - {ep_title}" if podcast_name else ep_title
        transcript_text = transcribe_audio_with_gemini(
            audio_path=audio_path,
            api_key=gemini_key,
            model_name=gemini_model,
            podcast_title=full_title,
            is_monologue=is_monologue,
            reporter=rep,
        )
    elif asr_engine == "haas":
        rep.write("🎙️ **ステップ 2/3: Haas-ja-v1.0-Ternary で日本語文字起こし中...**")
        transcript_text = transcribe_with_haas(
            audio_path=audio_path,
            model_loader=h_loader,
            reporter=rep,
        )
    else:
        # FFmpeg 設定
        ffmpeg_path = find_ffmpeg()
        if ffmpeg_path:
            os.environ["FFMPEG_BINARY"] = ffmpeg_path
            os.environ["PATH"] = str(Path(ffmpeg_path).parent) + os.pathsep + os.environ.get("PATH", "")

        # Whisper 文字起こし
        rep.write(f"🎙️ **ステップ 2/3: Whisper ({model_size}) で文字起こし中...** (長尺音声の場合は数分かかります)")
        model = w_loader(model_size)
        transcript_text, segments = transcribe_audio(model, audio_path, "auto")
        if segments:
            transcript_text = format_whisper_segments(segments)
        transcript_text = normalize_transcript_style(transcript_text, is_monologue=True)

    txt_path.write_text(transcript_text, encoding="utf-8")
    rep.write(f"✅ 文字起こし完了: `{txt_path.name}` ({len(transcript_text):,} 文字)")

    # LLM 要約（日本語ポッドキャストでは英語サマリ作成をスキップ）
    is_ja = is_japanese_podcast(
        podcast_name=podcast_name,
        text_sample=transcript_text[:300],
        saved_lang=podcast_language,
    )

    if is_ja:
        rep.write(f"🧠 **ステップ 3/3: LLM ({llm_prov}) で日本語要約を生成中... (※日本語番組のため英語サマリ作成はスキップ)**")
        ja_sum = generate_japanese_summary(transcript_text, "ja", llm_provider=llm_prov)
        en_sum = ""
        ja_path.write_text(ja_sum or "(要約生成失敗)", encoding="utf-8")
        rep.write("✅ 日本語要約保存完了（英語サマリはスキップ）")
    else:
        rep.write(f"🧠 **ステップ 3/3: LLM ({llm_prov}) で日英要約を生成中...**")
        ja_sum = generate_japanese_summary(transcript_text, "en", llm_provider=llm_prov)
        en_sum = generate_english_summary(transcript_text, "en", llm_provider=llm_prov)
        ja_path.write_text(ja_sum or "(要約生成失敗)", encoding="utf-8")
        en_path.write_text(en_sum or "(要約生成失敗)", encoding="utf-8")
        rep.write("✅ 日本語・英語の要約保存完了")

    # GUID を更新
    if ep_guid:
        save_key = podcast_key if podcast_key else "default"
        save_processed_guid(save_key, ep_guid)
        rep.write(f"🔖 処理済み GUID を更新しました: `{ep_guid}`")

    return transcript_text, ja_sum, en_sum
