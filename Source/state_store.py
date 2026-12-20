# -*- coding: utf-8 -*-
"""
Source/state_store.py - 番組設定・処理済みGUID履歴の永続化、フィード取得、処理済み判定
"""

import gzip
import json
import os
import re
import tempfile
import time
import urllib.request
from pathlib import Path

from download_and_summarize_podcast import (
    fetch_episodes_from_podcast_url,
    normalize_text,
)
from output_store import (
    OUTPUT_DIR,
    find_output_file,
    format_date_ymd,
    sanitize_filename,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PODCAST_LIST_FILE = OUTPUT_DIR / "saved_podcasts.json"
LEGACY_PODCAST_LIST_FILE = PROJECT_ROOT / "saved_podcasts.json"
PROCESSED_GUIDS_FILE = PROJECT_ROOT / "processed_guids.json"
LEGACY_GUID_FILE = PROJECT_ROOT / "last_processed_guid.txt"


def _atomic_write_text(path: Path, content: str, retries: int = 3, delay_sec: float = 0.05) -> None:
    """一時ファイル経由でアトミックにテキストファイルを保存（Windows一時ロック対策のリトライ付き）"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            delete=False,
            suffix=".tmp",
        ) as tmp_file:
            tmp_file.write(content)
            tmp_path = Path(tmp_file.name)
        for attempt in range(retries):
            try:
                os.replace(tmp_path, path)
                tmp_path = None
                return
            except PermissionError:
                if attempt + 1 >= retries:
                    raise
                time.sleep(delay_sec)
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def load_saved_podcasts(podcast_list_file: Path | None = None) -> list[dict]:
    """登録済みポッドキャスト一覧を取得（旧ルート配置が存在する場合は Output/saved_podcasts.json へ自動移行）"""
    list_file = podcast_list_file if podcast_list_file is not None else PODCAST_LIST_FILE
    podcasts = []
    migrated_from_legacy = False
    if list_file.exists():
        try:
            podcasts = json.loads(list_file.read_text(encoding="utf-8"))
        except Exception:
            podcasts = []
    elif podcast_list_file is None and LEGACY_PODCAST_LIST_FILE.exists():
        try:
            podcasts = json.loads(LEGACY_PODCAST_LIST_FILE.read_text(encoding="utf-8"))
            migrated_from_legacy = bool(podcasts)
        except Exception:
            podcasts = []
    if not podcasts:
        podcasts = [
            {
                "name": "Behind the Markets Podcast",
                "url": "https://pocketcasts.com/podcast/behind-the-markets-podcast/13110350-be7f-0134-10a8-25324e2a541d",
                "default_is_monologue": False,
            }
        ]
        save_saved_podcasts(podcasts, podcast_list_file=list_file)
    else:
        for p in podcasts:
            if "default_is_monologue" not in p:
                p["default_is_monologue"] = False
            if "language" not in p:
                p["language"] = "ja" if re.search(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]", p.get("name", "")) else "en"
        if migrated_from_legacy:
            save_saved_podcasts(podcasts, podcast_list_file=list_file)
    return podcasts


def save_saved_podcasts(podcasts: list[dict], podcast_list_file: Path | None = None) -> None:
    """登録済みポッドキャスト一覧を保存"""
    list_file = podcast_list_file if podcast_list_file is not None else PODCAST_LIST_FILE
    _atomic_write_text(list_file, json.dumps(podcasts, ensure_ascii=False, indent=2))


def _normalize_guid_entry(raw_val) -> dict[str, object]:
    """単一文字列・リスト・辞書形式の GUID エントリを標準構造へ正規化"""
    guids: list[str] = []
    last_guid = ""

    if isinstance(raw_val, str):
        val = raw_val.strip()
        if val:
            guids.append(val)
            last_guid = val
    elif isinstance(raw_val, list):
        for item in raw_val:
            if isinstance(item, str):
                val = item.strip()
                if val and val not in guids:
                    guids.append(val)
        last_guid = guids[-1] if guids else ""
    elif isinstance(raw_val, dict):
        raw_list = raw_val.get("processed_guids")
        if isinstance(raw_list, list):
            for item in raw_list:
                if isinstance(item, str):
                    val = item.strip()
                    if val and val not in guids:
                        guids.append(val)
        raw_last = raw_val.get("last_guid")
        if isinstance(raw_last, str) and raw_last.strip():
            last_guid = raw_last.strip()
            if last_guid not in guids:
                guids.append(last_guid)
        elif guids:
            last_guid = guids[-1]

    return {"last_guid": last_guid, "processed_guids": guids}


def load_processed_guids(
    processed_guids_file: Path | None = None,
    legacy_guid_file: Path | None = None,
) -> dict[str, dict[str, object]]:
    """番組別またはGUID別の処理済み記録を標準構造（last_guid / processed_guids）で取得"""
    pg_file = processed_guids_file if processed_guids_file is not None else PROCESSED_GUIDS_FILE
    lg_file = legacy_guid_file if legacy_guid_file is not None else LEGACY_GUID_FILE

    records: dict[str, dict[str, object]] = {}
    if pg_file.exists():
        try:
            raw_records = json.loads(pg_file.read_text(encoding="utf-8"))
        except Exception:
            raw_records = {}
        if isinstance(raw_records, dict):
            for key, val in raw_records.items():
                records[str(key)] = _normalize_guid_entry(val)

    # 既存の legacy txt があれば統合
    if lg_file.exists():
        legacy_val = lg_file.read_text(encoding="utf-8").strip()
        if legacy_val:
            legacy_entry = _normalize_guid_entry(records.get("legacy"))
            legacy_guids = legacy_entry["processed_guids"]
            if legacy_val not in legacy_guids:
                legacy_guids.append(legacy_val)
            if not legacy_entry["last_guid"]:
                legacy_entry["last_guid"] = legacy_val
            records["legacy"] = legacy_entry
    return records


def is_guid_recorded(records: dict, podcast_key: str, ep_guid: str) -> bool:
    """指定エピソード GUID が該当番組（または legacy）の処理済み履歴に含まれるかを判定"""
    clean_guid = (ep_guid or "").strip()
    if not clean_guid:
        return False
    for key in [k for k in (podcast_key, "legacy") if k]:
        entry = _normalize_guid_entry(records.get(key))
        if clean_guid in entry["processed_guids"] or clean_guid == entry["last_guid"]:
            return True
    return False


def save_processed_guid(
    podcast_key: str,
    guid: str,
    processed_guids_file: Path | None = None,
    legacy_guid_file: Path | None = None,
) -> None:
    """処理済みGUIDを番組ごとの履歴リストへ重複なく追記し、アトミックに保存"""
    clean_guid = (guid or "").strip()
    if not clean_guid:
        return
    pg_file = processed_guids_file if processed_guids_file is not None else PROCESSED_GUIDS_FILE
    lg_file = legacy_guid_file if legacy_guid_file is not None else LEGACY_GUID_FILE

    records = load_processed_guids(processed_guids_file=pg_file, legacy_guid_file=lg_file)
    entry = _normalize_guid_entry(records.get(podcast_key))
    guids = entry["processed_guids"]
    if clean_guid not in guids:
        guids.append(clean_guid)
    entry["last_guid"] = clean_guid
    records[podcast_key] = entry
    _atomic_write_text(pg_file, json.dumps(records, ensure_ascii=False, indent=2))
    # レガシーファイルも互換性のため更新
    _atomic_write_text(lg_file, clean_guid)


def extract_podcast_uuid(url_or_uuid: str) -> str | None:
    """URLまたは文字列から Pocket Casts の UUID を抽出"""
    m = re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", url_or_uuid, re.I)
    return m.group(0).lower() if m else None


def is_podcast_already_saved(url_or_uuid: str, podcasts: list[dict]) -> bool:
    """URLまたはUUIDがすでに登録済み番組リストに存在するか判定"""
    target_uuid = extract_podcast_uuid(url_or_uuid)
    clean_target = url_or_uuid.strip().lower()
    for p in podcasts:
        p_url = p.get("url", "").strip().lower()
        if p_url == clean_target:
            return True
        p_uuid = extract_podcast_uuid(p_url)
        if target_uuid and p_uuid and target_uuid == p_uuid:
            return True
    return False


def fetch_feed_data(url_or_uuid: str) -> tuple[dict, list[dict]]:
    """Pocket Casts Cache API または URL から番組情報とエピソード一覧を取得"""
    uuid = extract_podcast_uuid(url_or_uuid)
    if uuid:
        cache_url = f"https://cache.pocketcasts.com/podcast/full/{uuid}"
        req = urllib.request.Request(
            cache_url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read()

        try:
            data_str = gzip.decompress(content).decode("utf-8")
        except Exception:
            data_str = content.decode("utf-8", errors="ignore")

        data = json.loads(data_str)
        podcast_info = data.get("podcast", {})
        if isinstance(podcast_info, dict):
            for key in ("title", "author", "description"):
                if podcast_info.get(key):
                    podcast_info[key] = normalize_text(str(podcast_info[key]), single_line=(key != "description"))
        episodes = podcast_info.get("episodes", [])
        for ep in episodes:
            if isinstance(ep, dict) and ep.get("title"):
                ep["title"] = normalize_text(str(ep["title"]), single_line=True)
        return podcast_info, episodes

    # UUID が見つからない場合は汎用パーサー
    episodes = fetch_episodes_from_podcast_url(url_or_uuid, count=30)
    podcast_info = {
        "title": "カスタムポッドキャスト",
        "author": "不明",
        "description": url_or_uuid,
        "uuid": "",
    }
    return podcast_info, episodes


def is_episode_processed(
    ep_guid: str,
    ep_title: str,
    podcast_key: str = "",
    podcast_name: str = "",
    ep_published: str = "",
) -> bool:
    """エピソードが処理済みかどうかを判定（YYYYMMDD または GUID プレフィックスのファイルの存在、または GUID 記録）"""
    safe_title = sanitize_filename(ep_title)

    # 1. YYYYMMDD 形式での探索
    ymd = format_date_ymd(ep_published)
    if ymd:
        output_base_ymd = f"{ymd}_{safe_title}"
        ja_file = find_output_file(output_base_ymd, ".summary.ja.md", podcast_name)
        if ja_file and ja_file.exists():
            return True

    # 2. GUID 形式（旧形式）での探索
    if ep_guid:
        output_base_guid = f"{ep_guid}_{safe_title}"
        ja_file = find_output_file(output_base_guid, ".summary.ja.md", podcast_name)
        if ja_file and ja_file.exists():
            return True

    # 3. プレフィックスなしでの探索
    ja_file = find_output_file(safe_title, ".summary.ja.md", podcast_name)
    if ja_file and ja_file.exists():
        return True

    # 4. GUID チェック
    records = load_processed_guids()
    if is_guid_recorded(records, podcast_key, ep_guid):
        return True

    return False
