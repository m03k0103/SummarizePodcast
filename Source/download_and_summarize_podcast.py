# -*- coding: utf-8 -*-
"""
Source/download_and_summarize_podcast.py - 後方互換ファサードおよび単発 CLI エントリポイント
実体は media_utils.py / llm_clients.py / summarizer.py へ分割済み。
"""

import argparse
import os
import re
import sys
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

_SOURCE_DIR = Path(__file__).resolve().parent
if str(_SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(_SOURCE_DIR))

from llm_clients import (
    call_gemini_api,
    call_ollama_api,
    call_openai_api,
    summarize_with_llm,
)
from media_utils import (
    USER_AGENT,
    choose_output_name,
    download_file,
    extract_download_url,
    fetch_episodes_from_podcast_url,
    fetch_text,
    find_ffmpeg,
    get_project_root,
    install_package,
    load_whisper_model,
    normalize_text,
    remove_boilerplate,
    resolve_output_base,
    transcribe_audio,
)
from summarizer import (
    STOPWORDS,
    build_sentence_vector,
    detect_language_from_text,
    generate_english_summary,
    generate_japanese_summary,
    is_mostly_english,
    sentence_similarity,
    sentence_tokens,
    split_sentences,
    summarize_text,
    tokenize,
    translate_text,
    translate_text_in_chunks,
    translate_text_via_google_api,
    translate_text_via_libretranslate,
    translate_text_via_mymemory,
)

__all__ = [
    "STOPWORDS",
    "USER_AGENT",
    "build_sentence_vector",
    "call_gemini_api",
    "call_ollama_api",
    "call_openai_api",
    "choose_output_name",
    "detect_language_from_text",
    "download_file",
    "extract_download_url",
    "fetch_episodes_from_podcast_url",
    "fetch_text",
    "find_ffmpeg",
    "generate_english_summary",
    "generate_japanese_summary",
    "get_project_root",
    "install_package",
    "is_mostly_english",
    "load_whisper_model",
    "normalize_text",
    "remove_boilerplate",
    "resolve_output_base",
    "sentence_similarity",
    "sentence_tokens",
    "split_sentences",
    "summarize_text",
    "summarize_with_llm",
    "tokenize",
    "transcribe_audio",
    "translate_text",
    "translate_text_in_chunks",
    "translate_text_via_google_api",
    "translate_text_via_libretranslate",
    "translate_text_via_mymemory",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download a podcast episode, transcribe it, or summarize an existing transcript."
    )
    parser.add_argument("input", help="Podcast episode/page URL or path to existing transcript text file")
    parser.add_argument("-o", "--output", help="Base output name or output directory")
    parser.add_argument("-n", "--count", type=int, default=1, help="Number of latest episodes to download and summarize (default: 1)")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading audio and summarize an existing transcript file directly")
    parser.add_argument("--model", default="tiny", help="Whisper model size: tiny, base, small, medium, large")
    parser.add_argument(
        "--language",
        "--source-language",
        dest="source_language",
        default="auto",
        help="Original audio/transcript language code for transcription and summarization, e.g. en, ja (default: auto detect)",
    )
    parser.add_argument("--summary-sentences", type=int, default=0, help="Maximum number of sentences in the summary (0 = no maximum; use ratio only)")
    parser.add_argument("--summary-ratio", type=float, default=0.25, help="Target summary length ratio relative to input text by character length (0.2-0.3 recommended)")
    parser.add_argument("--llm-provider", choices=["auto", "gemini", "openai", "ollama", "textrank"], default="auto", help="Summarizer provider: auto, gemini, openai, ollama, textrank (default: auto)")
    parser.add_argument("--llm-model", default=None, help="LLM model name (e.g. gemini-3.8-flash, gpt-4o-mini, llama3)")
    parser.add_argument("--gemini-api-key", default=None, help="Gemini API Key (or set GEMINI_API_KEY env var)")
    parser.add_argument("--openai-api-key", default=None, help="OpenAI API Key (or set OPENAI_API_KEY env var)")
    parser.add_argument("--openai-base-url", default=None, help="OpenAI API Base URL (default: https://api.openai.com/v1)")
    parser.add_argument("--ollama-base-url", default=None, help="Ollama Base URL (default: http://localhost:11434)")
    args = parser.parse_args()

    llm_kwargs = {
        "llm_provider": args.llm_provider,
        "gemini_key": args.gemini_api_key,
        "openai_key": args.openai_api_key,
        "llm_model": args.llm_model,
        "openai_base_url": args.openai_base_url,
        "ollama_base_url": args.ollama_base_url,
    }

    if args.skip_download:
        transcript_path = Path(args.input)
        if not transcript_path.exists() or not transcript_path.is_file():
            print(f"Transcript file not found: {transcript_path}", file=sys.stderr)
            return 2

        transcript_text = transcript_path.read_text(encoding="utf-8")
        output_dir, output_base = resolve_output_base(args.output, transcript_path.stem)
        output_dir.mkdir(parents=True, exist_ok=True)

        english_summary = generate_english_summary(
            transcript_text, args.source_language, max_sentences=args.summary_sentences, ratio=args.summary_ratio, **llm_kwargs
        )
        if not english_summary:
            english_summary = "(Transcription is empty; summary could not be created.)"
        english_summary_path = output_dir / f"{output_base}.summary.en.md"
        if not args.source_language.lower().startswith("en") and not is_mostly_english(english_summary):
            note = "(English translation unavailable; original summary in source language follows)\n\n"
            english_summary_path.write_text(note + english_summary, encoding="utf-8")
        else:
            english_summary_path.write_text(english_summary, encoding="utf-8")
        print(f"Saved English summary to: {english_summary_path}")

        japanese_summary = generate_japanese_summary(
            transcript_text, args.source_language, max_sentences=args.summary_sentences, ratio=args.summary_ratio, **llm_kwargs
        )
        if not japanese_summary:
            japanese_summary = "(文字起こしが空です。概要を作成できませんでした。)"
        japanese_summary_path = output_dir / f"{output_base}.summary.ja.md"
        japanese_summary_path.write_text(japanese_summary, encoding="utf-8")
        print(f"Saved Japanese summary to: {japanese_summary_path}")
        return 0

    if not args.input.startswith("http"):
        print("Please provide a valid http(s) URL unless --skip-download is used.", file=sys.stderr)
        return 2

    print(f"Fetching podcast episodes from URL: {args.input} (Requested latest {args.count} episodes)")
    episodes = fetch_episodes_from_podcast_url(args.input, count=args.count)
    if not episodes:
        print("Could not find any downloadable episodes from the URL.", file=sys.stderr)
        return 1

    ffmpeg_path = find_ffmpeg()
    if not ffmpeg_path:
        print("ffmpeg was not found. Please install FFmpeg and make sure 'ffmpeg' is on PATH.", file=sys.stderr)
        return 3

    os.environ["FFMPEG_BINARY"] = ffmpeg_path
    os.environ["PATH"] = str(Path(ffmpeg_path).parent) + os.pathsep + os.environ.get("PATH", "")

    model = load_whisper_model(args.model)

    print(f"Found {len(episodes)} episode(s) to process. (1ファイルずつ順番にダウンロード＆要約処理)")
    for idx, ep in enumerate(episodes, start=1):
        ep_title = ep["title"]
        download_url = ep["media_url"]
        ep_uuid = ep["uuid"]

        if not download_url:
            print(f"[{idx}/{len(episodes)}] Skipping '{ep_title}' (No media URL)")
            continue

        print("\n==================================================")
        print(f" [ファイル {idx}/{len(episodes)}] 個別処理開始: {ep_title}")
        print("==================================================")

        safe_title = re.sub(r'[\\/*?:"<>|]', "", ep_title).strip()
        safe_title = re.sub(r"\s+", "_", safe_title)
        audio_base = f"{ep_uuid}_{safe_title}" if ep_uuid else safe_title

        output_dir, output_base = resolve_output_base(args.output, audio_base)
        output_dir.mkdir(parents=True, exist_ok=True)

        audio_path = output_dir / f"{output_base}.mp3"

        try:
            # 1. 当該エピソード（1ファイル）のみダウンロード
            print(f"1/4. 単一ファイルの音声ダウンロード中: {download_url}")
            download_file(download_url, audio_path)

            # 2. 当該エピソード（1ファイル）のみ Whisper 文字起こし
            print(f"2/4. Whisper ({args.model}) で文字起こし中...")
            transcript_text, segments = transcribe_audio(model, audio_path, args.source_language)

            transcript_path = output_dir / f"{output_base}.txt"
            transcript_path.write_text(transcript_text, encoding="utf-8")
            print(f"Saved transcription to: {transcript_path}")

        finally:
            # 3. 文字起こし完了後、直ちに音声ファイル（1ファイル）を即時削除してストレージ解放
            if audio_path.exists():
                audio_path.unlink()
                print("3/4. 音声ファイル（1ファイル）の即時削除完了 (ストレージ解放)")

        # 4. LLM要約生成
        print("4/4. LLM要約生成中...")
        english_summary = generate_english_summary(
            transcript_text, args.source_language, max_sentences=args.summary_sentences, ratio=args.summary_ratio, **llm_kwargs
        )
        if not english_summary:
            english_summary = "(Transcription is empty; summary could not be created.)"
        english_summary_path = output_dir / f"{output_base}.summary.en.md"
        english_summary_path.write_text(english_summary, encoding="utf-8")
        print(f"Saved English summary to: {english_summary_path}")

        japanese_summary = generate_japanese_summary(
            transcript_text, args.source_language, max_sentences=args.summary_sentences, ratio=args.summary_ratio, **llm_kwargs
        )
        if not japanese_summary:
            japanese_summary = "(文字起こしが空です。概要を作成できませんでした。)"
        japanese_summary_path = output_dir / f"{output_base}.summary.ja.md"
        japanese_summary_path.write_text(japanese_summary, encoding="utf-8")
        print(f"Saved Japanese summary to: {japanese_summary_path}")

        print(f"--> [ファイル {idx}/{len(episodes)}] の全処理完了。次のファイルのダウンロードへ進みます。\n")

    print("\n=== All requested episodes processed successfully ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
