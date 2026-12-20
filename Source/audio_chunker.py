"""
音声チャンク分割 & 話者コンテキスト引き継ぎ & タイムスタンプ調整モジュール
Track [Diarization] (Drop 5): 長尺音声の自動チャンク分割処理
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

# Windows文字コード安全保護
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def find_ffprobe(ffmpeg_path: str | None = None) -> str | None:
    """ffmpeg パスまたは環境から ffprobe の実行可能パスを取得"""
    for exe in ["ffprobe", "ffprobe.exe"]:
        p = shutil.which(exe)
        if p:
            return p

    if ffmpeg_path:
        candidate = Path(ffmpeg_path).with_name("ffprobe.exe" if sys.platform == "win32" else "ffprobe")
        if candidate.exists():
            return str(candidate)

    # 共通探索ディレクトリ
    home = Path.home()
    extra_dirs = [
        home / "OneDrive" / "dev" / "ffmpeg" / "ffmpeg-master-latest-win64-gpl-shared" / "bin",
        Path(r"C:\Users\m03k0\OneDrive\dev\ffmpeg\ffmpeg-master-latest-win64-gpl-shared\bin"),
    ]
    for d in extra_dirs:
        probe = d / "ffprobe.exe"
        if probe.exists():
            return str(probe)

    return None


def get_audio_duration(audio_path: Path, ffmpeg_path: str | None = None) -> float:
    """ffprobe を用いて音声ファイルの再生時間（秒）を正確に取得"""
    ffprobe = find_ffprobe(ffmpeg_path)
    if not ffprobe:
        raise FileNotFoundError("ffprobe が見つかりませんでした。FFmpeg のインストールおよび PATH を確認してください。")

    cmd = [
        str(ffprobe),
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(audio_path)
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out = res.stdout.strip()
    return float(out) if out else 0.0


def split_audio_into_chunks(
    audio_path: Path,
    ffmpeg_path: str,
    chunk_minutes: int = 15,
    min_chunk_minutes: int = 3
) -> list[tuple[Path, int, int]]:
    """
    音声を指定分数（デフォルト15分）ごとのチャンクにロスレス高速分割する。
    戻り値: [(chunk_file_path, start_offset_seconds, duration_seconds), ...]
    ※ 最後のチャンクが極端に短い（min_chunk_minutes 未満）場合は直前のチャンクと統合する。
    """
    total_seconds = int(get_audio_duration(audio_path, ffmpeg_path))
    chunk_size_sec = chunk_minutes * 60
    min_chunk_sec = min_chunk_minutes * 60

    if total_seconds <= chunk_size_sec:
        # 分割不要
        return [(audio_path, 0, total_seconds)]

    # 分割計画の算出
    ranges = []
    current_start = 0
    while current_start < total_seconds:
        remaining = total_seconds - current_start
        if remaining <= chunk_size_sec:
            ranges.append((current_start, remaining))
            break
        # 次の残りが極端に短い場合は延長してマージ
        if (remaining - chunk_size_sec) < min_chunk_sec:
            ranges.append((current_start, remaining))
            break
        ranges.append((current_start, chunk_size_sec))
        current_start += chunk_size_sec

    # ffmpeg でロスレス分割 (-acodec copy)
    temp_dir = Path(tempfile.mkdtemp(prefix="audio_chunks_"))
    results = []

    for idx, (start_sec, dur_sec) in enumerate(ranges, start=1):
        chunk_file = temp_dir / f"chunk_{idx:02d}_{start_sec}s_{dur_sec}s.mp3"
        cmd = [
            str(ffmpeg_path),
            "-y",
            "-ss", str(start_sec),
            "-t", str(dur_sec),
            "-i", str(audio_path),
            "-acodec", "copy",
            str(chunk_file)
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        results.append((chunk_file, start_sec, dur_sec))

    return results


def extract_speaker_profile_and_tail(transcript: str, tail_lines_count: int = 4) -> tuple[list[str], str]:
    """
    直前チャンクの文字起こし結果から、出現した話者ラベル一覧と、直前数行の会話テキストを抽出する。
    """
    if not transcript.strip():
        return [], ""

    lines = [line.strip() for line in transcript.splitlines() if line.strip()]
    
    # 話者ラベルの検出（例: [話者1 (深井)], [話者2 (けんすう)], [話者1] 等）
    speaker_pattern = re.compile(r'\[(話者\s*\d+[^\]]*)\]')
    found_speakers = []
    for line in lines:
        for m in speaker_pattern.finditer(line):
            spk = m.group(1).strip()
            if spk and spk not in found_speakers:
                found_speakers.append(spk)

    # 見つからない場合は汎用的なラベル（[深井] 等）をフォールバック探索
    if not found_speakers:
        fallback_pattern = re.compile(r'\[(?:\d{1,2}:\d{2}(?::\d{2})?)?\]?\s*\[(.*?)\]')
        for line in lines:
            for m in fallback_pattern.finditer(line):
                spk = m.group(1).strip()
                if spk and not re.match(r'^\d{1,2}:\d{2}', spk) and spk not in found_speakers:
                    found_speakers.append(spk)

    # 末尾の数行
    tail_lines = lines[-tail_lines_count:] if len(lines) >= tail_lines_count else lines
    tail_text = "\n".join(tail_lines)

    return found_speakers, tail_text


def adjust_timestamps(transcript: str, offset_seconds: int) -> str:
    """
    チャンクごとの文字起こし結果に含まれる相対タイムスタンプ [MM:SS] に、
    そのチャンクの開始秒数（offset_seconds）を加算して絶対タイムスタンプに変換する。
    """
    if offset_seconds <= 0:
        return transcript

    def replace_ts(match):
        ts_str = match.group(1)
        parts = ts_str.split(":")
        try:
            if len(parts) == 2:
                m, s = int(parts[0]), int(parts[1])
                sec = m * 60 + s
            elif len(parts) == 3:
                h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
                sec = h * 3600 + m * 60 + s
            else:
                return match.group(0)
        except ValueError:
            return match.group(0)

        # モデルが相対時間で出力している場合にオフセットを加算
        # （すでにオフセット以上の絶対時間を出力している場合は二重加算を防止）
        if sec < offset_seconds:
            new_sec = sec + offset_seconds
        else:
            new_sec = sec

        nm, ns = divmod(new_sec, 60)
        nh, nm = divmod(nm, 60)
        if nh > 0:
            return f"[{nh:02d}:{nm:02d}:{ns:02d}]"
        return f"[{nm:02d}:{ns:02d}]"

    # [00:15] や [01:23:45] を置換
    return re.sub(r'\[(\d{1,2}:\d{2}(?::\d{2})?)\]', replace_ts, transcript)


def build_chunk_prompt(
    podcast_title: str,
    chunk_index: int,
    total_chunks: int,
    previous_speakers: list[str] | None = None,
    previous_tail: str | None = None,
    is_monologue: bool = False
) -> str:
    """
    チャンク分割時のコンテキスト引き継ぎ用プロンプトを構築する。
    - is_monologue=False (デフォルト): 対話ポッドキャストとして話者を同定し、[話者1 (深井)] のような形式で出力させる。
    - is_monologue=True: 一人語りポッドキャストとして話者ラベルを付与せず、[MM:SS] 発言内容 の自然な文章として出力させる。
    """
    title_context = f"ポッドキャスト/エピソード名: {podcast_title}\n" if podcast_title else ""
    part_info = f"【パート {chunk_index}/{total_chunks}】\n" if total_chunks > 1 else ""

    if is_monologue:
        context_injection = ""
        if chunk_index > 1 and previous_tail:
            context_injection = (
                f"【直前パートからの継続コンテキスト】\n"
                f"直前のパートから続く単独音声です。文脈の連続性を保って書き起こしてください。\n"
                f"- 前パート直前の発言内容（この直後から始まります）:\n"
                f"```\n{previous_tail}\n```\n"
            )

        prompt = (
            f"このポッドキャストの音声を詳細かつ忠実に文字起こししてください。\n"
            f"{title_context}"
            f"{part_info}"
            f"{context_injection}"
            "【要件】\n"
            "1. 【最重要：一人語り・自然な段落書き起こし】\n"
            "   - 本音声は単独パーソナリティによる一人語り・独白ポッドキャストです。\n"
            "   - 【話者分離・話者ラベルの付与は不要です】。[話者1] や [話者2]、出演者名などの話者ラベルは一切付与しないでください。\n"
            "   - 段落や話題の区切り（目安: 30〜60秒ごと、または話の切れ目）で、行頭にタイムスタンプを付与し `[MM:SS] 発言内容...` のフォーマットで自然な文章として書き起こしてください。全体を1行にまとめないでください。\n"
            "     （例: `[00:00] みなさんこんにちは。今日は〇〇について話します。`、`[00:45] さて、次の話題ですが...`）\n"
            "   - 存在しない別人の相槌や発言を捏造・幻覚（ハルシネーション）しないでください。\n"
            "2. 冒頭（`[00:00]` 等）および各段落の先頭にタイムスタンプ（例: `[00:15]`）を必ず付与してください（この音声区間の開始位置からの相対時間で記述してください）。\n"
            "3. 発言内容を要約・省略せず、忠実に漏れなく書き起こしてください。\n"
            "4. 【リピートループ禁止】同一単語やフレーズの異常な繰り返し（リピートループ・幻覚）は絶対に避けてください。言い淀みは自然に整形してください。\n"
            "5. 【出力フォーマット統一】各段落の間には必ず 1 行の空行（改行 2 つ）を入れてください。前置き文（例: 『以下が文字起こしです』）や Markdown のコードブロック（```）は出力せず、本文のみを出力してください。\n"
        )
        return prompt

    # パーソナリティ・ゲストに関するヒントの推測（対談用）
    hints = []
    if podcast_title:
        if any(k in podcast_title for k in ["幻会議", "深井", "件数", "けんすう"]):
            hints.append("本番組（深井件数の幻会議）のレギュラー出演者は「深井龍之介（深井）」と「けんすう（古川健介）」の2名です。発言者の声や役割に応じて [話者1 (深井)]、[話者2 (けんすう)] のように名前を明記してください。")
        m_guest = re.search(r"【初?ゲスト回?】?([^\sさん]+(?:さん|氏|様)?)", podcast_title)
        if m_guest and not any(k in m_guest.group(1) for k in ["深井", "件数", "けんすう"]):
            hints.append(f"ゲストとして「{m_guest.group(1)}」が参加している可能性があります。登場時は [話者3 (名前)] 等として識別してください。")

    hint_context = ""
    if hints:
        hint_context = "【出演者ヒント】\n" + "\n".join([f"- {h}" for h in hints]) + "\n"

    context_injection = ""
    if chunk_index > 1 and previous_speakers:
        speakers_str = "、".join([f"[{s}]" for s in previous_speakers])
        context_injection = (
            f"【直前パートからの継続コンテキスト】\n"
            f"直前のパートから続く対談音声です。登場人物の話者番号および名前ラベルを前パートと完全に一致させてください。\n"
            f"- 前パートで確認された話者ラベル: {speakers_str}\n"
        )
        if previous_tail:
            context_injection += (
                f"- 前パート直前の会話内容（この直後から始まります）:\n"
                f"```\n{previous_tail}\n```\n"
            )

    prompt = (
        f"このポッドキャストの音声を詳細かつ忠実に文字起こししてください。\n"
        f"{title_context}"
        f"{hint_context}"
        f"{part_info}"
        f"{context_injection}"
        "【要件】\n"
        "1. 【最重要：話者分離と話者名の明記】\n"
        "   - 本音声は複数名による対話・対談ポッドキャストです（1人の独白ではありません）。\n"
        "   - 各発言行の先頭は必ず `[MM:SS] [話者X (名前)]: 発言内容` のフォーマットで統一してください。\n"
        "     （例: `[00:00] [話者1 (深井)]: 幻会議の幻会議。`、`[00:04] [話者2 (けんすう)]: はい、...`、`[00:30] [話者3 (川邊)]: よろしくお願いします。`）\n"
        "   - タイトルコール、自己紹介、会話内の呼びかけ（「〇〇さん」等）から話者の名前を特定し、必ず【話者番号＋括弧内に名前】を付けてください。名前が判明しない場合のみ `[話者1]` や `[話者2]` とし、会話途中で名前が判明した場合は以降その名前付きラベルを使用してください。\n"
        "   - 【話者膠着・偏りの禁止】会話の中で一方の話者が長く語る場合でも、相手からの相槌（「うん」「はい」「なるほど」「確かに」など）や短い質問が必ず挟まれます。相槌や短いリアクションであっても声が変わっていれば必ず相手側の話者ラベルに切り替えてください。直前の話者ラベルの慣性に引きずられて、1人の話者ラベル（例: [話者2] のみ）が何分間も連続して出力される状態は絶対に避けてください。\n"
        "2. おおよそのタイムスタンプ（例: [00:15]）を各発言行に付与してください（この音声区間の開始位置からの相対時間で記述してください）。\n"
        "3. 会話内容を要約・省略せず、発言内容を忠実に漏れなく書き起こしてください。\n"
        "4. 【リピートループ禁止】同一単語やフレーズの異常な繰り返し（リピートループ・幻覚）は絶対に避けてください。言い淀みは自然に整形してください。\n"
        "5. 【出力フォーマット統一】各発言（または各段落）の間には必ず 1 行の空行を入れてください。前置き文（例: 『以下が文字起こしです』）や Markdown のコードブロック（```）は出力せず、本文のみを出力してください。\n"
    )
    return prompt


def _format_ts_token(ts_raw: str) -> str:
    """M:SS / MM:SS / H:MM:SS 形式を 2桁ゼロ埋め [MM:SS] または [HH:MM:SS] に正規化"""
    parts = ts_raw.strip().split(":")
    try:
        if len(parts) == 2:
            m, s = int(parts[0]), int(parts[1])
            total = m * 60 + s
        elif len(parts) == 3:
            h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
            total = h * 3600 + m * 60 + s
        else:
            return f"[{ts_raw.strip()}]"
    except ValueError:
        return f"[{ts_raw.strip()}]"

    nm, ns = divmod(total, 60)
    nh, nm = divmod(nm, 60)
    if nh > 0:
        return f"[{nh:02d}:{nm:02d}:{ns:02d}]"
    return f"[{nm:02d}:{ns:02d}]"


def _format_speaker_label(raw_label: str) -> str:
    """話者ラベル表記揺れを [話者X (名前)] または [話者X] へ統一"""
    cleaned = re.sub(r"\s+", " ", raw_label.strip())
    m = re.match(r"^話者\s*(\d+)(?:\s*\(([^)]+)\))?$", cleaned)
    if not m:
        return f"[{cleaned}]"
    num = m.group(1)
    name = (m.group(2) or "").strip()
    if name:
        return f"[話者{num} ({name})]"
    return f"[話者{num}]"


def normalize_transcript_style(text: str, is_monologue: bool = False) -> str:
    """
    モデル・実行経路を問わず文字起こしテキストのスタイルを標準フォーマットへ統一する。
    - 対談 (`is_monologue=False`): `[MM:SS] [話者X (名前)]: 発言内容`
    - 単独 (`is_monologue=True`): `[MM:SS] 発言内容`
    - タイムスタンプ無し生テキスト出力時はタイムスタンプを捏造せず段落間空行のみ統一。
    - 全ブロック間を空行1行 (`\\n\\n`) で結合する。
    """
    if not text or not text.strip():
        return ""

    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\xa0", " ").replace("\u200b", "")
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

    preamble_re = re.compile(
        r"^(?:以下(?:は|が).*文字起こし.*[:：]?|承知(?:いた)?しました[。！]?)$"
    )
    pat_ts_spk = re.compile(
        r"^\[?(\d{1,2}:\d{2}(?::\d{2})?)\]?\s*\[?(話者\s*\d+(?:\s*\([^)\]]+\))?)\]?\s*:\s*(.*)$"
    )
    pat_spk_ts = re.compile(
        r"^\[?(話者\s*\d+(?:\s*\([^)\]]+\))?)\]?\s*:?\s*\[?(\d{1,2}:\d{2}(?::\d{2})?)\]?\s*:?\s*(.*)$"
    )
    pat_ts_named = re.compile(
        r"^\[?(\d{1,2}:\d{2}(?::\d{2})?)\]?\s*\[([^\]\d][^\]]*)\]\s*:\s*(.*)$"
    )
    pat_ts_only = re.compile(
        r"^\[?(\d{1,2}:\d{2}(?::\d{2})?)\]?\s*[:\-]?\s*(.*)$"
    )
    pat_spk_only = re.compile(
        r"^\[?(話者\s*\d+(?:\s*\([^)\]]+\))?)\]?\s*:\s*(.*)$"
    )

    normalized_lines: list[str] = []
    for raw_line in normalized.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            continue
        if line.startswith("```"):
            continue
        if not normalized_lines and preamble_re.match(line):
            continue

        # 行頭の箇条書きプレフィックスを除去
        line = re.sub(r"^[-*•]\s+", "", line).strip()
        # タイムスタンプ・話者ラベル周辺の太字マークダウン装飾 (**) を除去
        line = re.sub(
            r"\*\*(\[?\d{1,2}:\d{2}(?::\d{2})?\]?|\[?話者\s*\d+[^*\]]*\]?:?)\*\*",
            r"\1",
            line,
        )
        line = re.sub(r"^\*\*(\[?(?:\d{1,2}:\d{2}|話者))", r"\1", line)
        line = re.sub(r":\*\*\s*", ": ", line)
        line = re.sub(r"\s+", " ", line).strip()

        # 1行内に複数の [MM:SS] が連結されている場合はブロック分割（逆順 [話者X]: [MM:SS] は保護）
        if pat_spk_ts.match(line):
            sub_lines = [line]
        else:
            sub_lines = [
                part.strip()
                for part in re.split(r"(?<=\S)\s*(?=\[\d{1,2}:\d{2}(?::\d{2})?\])", line)
                if part.strip()
            ]

        for sub_line in sub_lines:
            m1 = pat_ts_spk.match(sub_line)
            if m1:
                ts, spk, body = m1.group(1), m1.group(2), m1.group(3).strip()
                ts_tok = _format_ts_token(ts)
                if is_monologue:
                    normalized_lines.append(f"{ts_tok} {body}".strip())
                else:
                    normalized_lines.append(f"{ts_tok} {_format_speaker_label(spk)}: {body}".strip())
                continue

            m2 = pat_spk_ts.match(sub_line)
            if m2:
                spk, ts, body = m2.group(1), m2.group(2), m2.group(3).strip()
                ts_tok = _format_ts_token(ts)
                if is_monologue:
                    normalized_lines.append(f"{ts_tok} {body}".strip())
                else:
                    normalized_lines.append(f"{ts_tok} {_format_speaker_label(spk)}: {body}".strip())
                continue

            m3 = pat_ts_named.match(sub_line)
            if m3:
                ts, name, body = m3.group(1), m3.group(2).strip(), m3.group(3).strip()
                ts_tok = _format_ts_token(ts)
                if is_monologue:
                    normalized_lines.append(f"{ts_tok} {body}".strip())
                else:
                    normalized_lines.append(f"{ts_tok} [{name}]: {body}".strip())
                continue

            m4 = pat_ts_only.match(sub_line)
            if m4:
                ts, body = m4.group(1), m4.group(2).strip()
                normalized_lines.append(f"{_format_ts_token(ts)} {body}".strip())
                continue

            if not is_monologue:
                m5 = pat_spk_only.match(sub_line)
                if m5:
                    spk, body = m5.group(1), m5.group(2).strip()
                    normalized_lines.append(f"{_format_speaker_label(spk)}: {body}".strip())
                    continue

            # タイムスタンプ・話者ラベル無しの生テキスト行（捏造せず本文のみ保持）
            normalized_lines.append(sub_line)

    return "\n\n".join(normalized_lines)


def _parse_offset_seconds(val) -> float | None:
    """Interactions API のオフセット表現 ('12.340s' / 数値 / {'seconds','nanos'}) を秒数 float へ変換"""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return max(0.0, float(val))
    if isinstance(val, str):
        s = val.strip().rstrip("s")
        try:
            return max(0.0, float(s))
        except ValueError:
            return None
    if isinstance(val, dict):
        secs = val.get("seconds", 0) or 0
        nanos = val.get("nanos", 0) or 0
        try:
            return max(0.0, float(secs) + float(nanos) / 1_000_000_000.0)
        except (TypeError, ValueError):
            return None
    return None


def _format_seconds_to_ts(seconds: float) -> str:
    """秒数を [MM:SS] または [HH:MM:SS] へ整形"""
    total_sec = max(0, int(seconds))
    nm, ns = divmod(total_sec, 60)
    nh, nm = divmod(nm, 60)
    if nh > 0:
        return f"[{nh:02d}:{nm:02d}:{ns:02d}]"
    return f"[{nm:02d}:{ns:02d}]"


def _normalize_diarization_speaker(raw_speaker) -> str:
    """'spk:0' / 'speaker_0' / '0' 等の話者 ID を [話者X] 形式へ統一"""
    if raw_speaker is None:
        return ""
    s = str(raw_speaker).strip()
    if not s:
        return ""
    m = re.match(r"^(?:spk|speaker)[:_\-\s]*(\d+)$", s, re.IGNORECASE)
    if m:
        num = int(m.group(1))
        return f"[話者{num + 1}]"
    if s.isdigit():
        return f"[話者{int(s) + 1}]"
    return _format_speaker_label(s)


def format_transcribe_annotations(
    full_text: str,
    annotations: list[dict],
    is_monologue: bool = False,
    paragraph_min_sec: float = 35.0,
    paragraph_max_sec: float = 65.0,
    silence_gap_sec: float = 2.0,
) -> str:
    """
    gemini-transcribe-1（Interactions API）の annotations（UTF-8 バイトオフセット + タイムスタンプ + 話者）
    から、冒頭 [MM:SS] 付与・改行2つ (\\n\\n) 区切りの段落テキストを生成する。
    """
    if not annotations:
        return normalize_transcript_style(full_text, is_monologue=is_monologue)

    raw_bytes = full_text.encode("utf-8") if full_text else b""
    sentence_end_chars = ("。", "！", "？", ".", "!", "?", "」", "』", ")")

    def _to_int(value) -> int | None:
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    blocks: list[str] = []
    cur_parts: list[str] = []
    cur_start_sec: float | None = None
    cur_speaker = ""
    prev_end_sec: float | None = None
    prev_end_byte = 0
    used_byte_offsets = False

    def _flush() -> None:
        nonlocal cur_parts, cur_start_sec, cur_speaker
        text_body = "".join(cur_parts).strip()
        if not text_body:
            cur_parts = []
            cur_start_sec = None
            return
        ts_tok = _format_seconds_to_ts(cur_start_sec if cur_start_sec is not None else 0.0)
        if not is_monologue and cur_speaker:
            blocks.append(f"{ts_tok} {cur_speaker}: {text_body}")
        else:
            blocks.append(f"{ts_tok} {text_body}")
        cur_parts = []
        cur_start_sec = None

    for ann in annotations:
        if not isinstance(ann, dict):
            continue
        start_byte = _to_int(ann.get("start_index"))
        end_byte = _to_int(ann.get("end_index"))
        start_sec = _parse_offset_seconds(ann.get("start_offset"))
        end_sec = _parse_offset_seconds(ann.get("end_offset"))
        speaker_tok = _normalize_diarization_speaker(ann.get("speaker")) if not is_monologue else ""

        gap_text = ""
        if (
            raw_bytes
            and start_byte is not None
            and end_byte is not None
            and 0 <= start_byte <= end_byte <= len(raw_bytes)
        ):
            used_byte_offsets = True
            if start_byte > prev_end_byte:
                gap_text = raw_bytes[prev_end_byte:start_byte].decode("utf-8", errors="ignore")
            word_text = raw_bytes[start_byte:end_byte].decode("utf-8", errors="ignore")
            prev_end_byte = max(prev_end_byte, end_byte)
        else:
            word_text = str(ann.get("text", "") or "")

        if not word_text and not gap_text:
            continue

        should_break = False
        if cur_parts:
            if not is_monologue and speaker_tok and cur_speaker and speaker_tok != cur_speaker:
                should_break = True
            elif is_monologue:
                elapsed = (
                    (start_sec - cur_start_sec)
                    if (start_sec is not None and cur_start_sec is not None)
                    else 0.0
                )
                gap_sec = (
                    (start_sec - prev_end_sec)
                    if (start_sec is not None and prev_end_sec is not None)
                    else 0.0
                )
                joined_tail = ("".join(cur_parts) + gap_text).rstrip()
                if gap_sec >= silence_gap_sec:
                    should_break = True
                elif elapsed >= paragraph_min_sec and joined_tail.endswith(sentence_end_chars):
                    should_break = True
                elif elapsed >= paragraph_max_sec:
                    should_break = True

        if should_break:
            # 直前ブロック末尾に句読点のみが付随する隙間バイト列を移動
            m_punct = re.match(r"^([。！？、,.!?」』)]+)(.*)$", gap_text, re.DOTALL)
            if m_punct:
                cur_parts.append(m_punct.group(1))
                gap_text = m_punct.group(2)
            _flush()
            gap_text = gap_text.lstrip()

        if not cur_parts:
            cur_start_sec = start_sec if start_sec is not None else (prev_end_sec if prev_end_sec is not None else 0.0)
            cur_speaker = speaker_tok
        elif speaker_tok and not cur_speaker:
            cur_speaker = speaker_tok

        if gap_text:
            cur_parts.append(gap_text)
        cur_parts.append(word_text)
        if end_sec is not None:
            prev_end_sec = end_sec
        elif start_sec is not None:
            prev_end_sec = start_sec

    if used_byte_offsets and raw_bytes and prev_end_byte < len(raw_bytes):
        tail_text = raw_bytes[prev_end_byte:].decode("utf-8", errors="ignore")
        if tail_text:
            cur_parts.append(tail_text)
    _flush()

    if not blocks:
        return normalize_transcript_style(full_text, is_monologue=is_monologue)
    return normalize_transcript_style("\n\n".join(blocks), is_monologue=is_monologue)


def format_whisper_segments(segments: list[dict]) -> str:
    """Whisper の segments リストから [MM:SS] テキスト形式の文字起こし文字列を生成する"""
    if not segments:
        return ""
    blocks: list[str] = []
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        seg_text = re.sub(r"\s+", " ", str(seg.get("text", "") or "")).strip()
        if not seg_text:
            continue
        start_sec = seg.get("start", 0.0) or 0.0
        total_sec = max(0, int(start_sec))
        nm, ns = divmod(total_sec, 60)
        nh, nm = divmod(nm, 60)
        ts_tok = f"[{nh:02d}:{nm:02d}:{ns:02d}]" if nh > 0 else f"[{nm:02d}:{ns:02d}]"
        blocks.append(f"{ts_tok} {seg_text}")
    return "\n\n".join(blocks)
