#!/usr/bin/env python3
"""
Behind the Markets Podcast 自動要約・差分監視 CLI スクリプト
Source/ の共通モジュール（state_store / pipeline）を利用して
新着エピソードの監視 -> ダウンロード -> 文字起こし(Whisper / Gemini / Haas) -> 要約を実行します。
"""

import argparse
import os
import sys
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Source フォルダから共通モジュールをインポート
PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_DIR = PROJECT_ROOT / "Source"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from pipeline import ConsoleReporter, execute_episode_pipeline
from state_store import fetch_feed_data, is_episode_processed

PODCAST_PAGE_URL = "https://pocketcasts.com/podcast/behind-the-markets-podcast/13110350-be7f-0134-10a8-25324e2a541d"
PODCAST_UUID = "13110350-be7f-0134-10a8-25324e2a541d"


def main() -> int:
    parser = argparse.ArgumentParser(description="Behind the Markets Podcast 新着自動要約スクリプト")
    parser.add_argument("--force", action="store_true", help="差分チェックをスキップして強制的に最新エピソードを再処理")
    parser.add_argument("--model", default="tiny", help="Whisper モデルサイズ (tiny, base, small, medium, large)")
    parser.add_argument("--asr", choices=["whisper", "gemini", "haas"], default="whisper", help="文字起こしエンジン")
    parser.add_argument("--gemini-model", default="gemini-transcribe-1", help="Gemini 文字起こしモデル名")
    parser.add_argument("--monologue", action="store_true", help="単独出演（一人語り）モードで文字起こし")
    parser.add_argument(
        "--llm",
        choices=["auto", "gemini", "openai", "ollama", "textrank"],
        default="auto",
        help="要約生成に利用する LLM プロバイダ",
    )
    args = parser.parse_args()

    print("=== Behind the Markets Podcast 新着チェック開始 ===")
    try:
        podcast_info, episodes = fetch_feed_data(PODCAST_UUID)
    except Exception as e:
        print(f"ERROR: ポッドキャスト情報の取得に失敗しました: {e}", file=sys.stderr)
        return 1

    if not episodes:
        print("エピソードが見つかりませんでした。")
        return 0

    latest_ep = episodes[0]
    ep_guid = latest_ep.get("uuid") or latest_ep.get("id") or latest_ep.get("url") or ""
    ep_title = latest_ep.get("title") or "Untitled Episode"
    ep_media_url = latest_ep.get("url") or ""
    ep_published = latest_ep.get("published") or ""
    podcast_title = podcast_info.get("title", "")

    print(f"最新エピソード: '{ep_title}'")
    print(f"GUID: {ep_guid}")

    if not args.force and is_episode_processed(
        ep_guid=ep_guid,
        ep_title=ep_title,
        podcast_key=PODCAST_UUID,
        podcast_name=podcast_title,
        ep_published=ep_published,
    ):
        print(f"処理済みエピソードと一致しました（GUID: '{ep_guid}'）。スキップします。")
        return 0

    if not ep_media_url:
        print("ERROR: エピソードの MP3 ダウンロード URL が取得できませんでした。", file=sys.stderr)
        return 1

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip() or None
    if args.asr == "gemini" and not gemini_key:
        print("ERROR: --asr gemini を利用するには環境変数 GEMINI_API_KEY の設定が必要です。", file=sys.stderr)
        return 1

    podcast_lang = "en"
    feed_lang = str(podcast_info.get("language") or "").lower()
    if feed_lang.startswith("ja"):
        podcast_lang = "ja"

    execute_episode_pipeline(
        ep_title=ep_title,
        ep_guid=ep_guid,
        ep_media_url=ep_media_url,
        model_size=args.model,
        llm_prov=args.llm,
        podcast_key=PODCAST_UUID,
        is_latest=True,
        asr_engine=args.asr,
        gemini_key=gemini_key,
        gemini_model=args.gemini_model,
        podcast_name=podcast_title,
        is_monologue=args.monologue,
        ep_published=ep_published,
        podcast_language=podcast_lang,
        reporter=ConsoleReporter(),
    )

    print("=== 全処理が正常終了しました ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
