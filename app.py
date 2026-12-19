import datetime
import gzip
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path
import hashlib

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
import streamlit as st

# Source フォルダからモジュールインポート
PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_DIR = PROJECT_ROOT / "Source"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from download_and_summarize_podcast import (
    find_ffmpeg,
    generate_english_summary,
    generate_japanese_summary,
    load_whisper_model,
    transcribe_audio,
    download_file,
    fetch_episodes_from_podcast_url,
    extract_download_url,
    fetch_text,
    normalize_text,
)
from audio_chunker import (
    get_audio_duration,
    split_audio_into_chunks,
    extract_speaker_profile_and_tail,
    adjust_timestamps,
    build_chunk_prompt,
    normalize_transcript_style,
    format_whisper_segments,
)

HAAS_MODEL_ID = "StudioYebisu-ship-it/Haas-ja-v1.0-Ternary"
HAAS_MODEL_PATH = PROJECT_ROOT / "models" / "haas-ja-ternary.safetensors"


@st.cache_resource(show_spinner=False)
def load_haas_model(model_path: str):
    import torch
    from haas import Haas, inference_dtype

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    return Haas.load(model_path, device=device, dtype=inference_dtype(device))


@st.cache_resource(show_spinner=False)
def get_cached_whisper_model(model_name: str):
    return load_whisper_model(model_name)


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def ensure_haas_model() -> Path:
    if HAAS_MODEL_PATH.exists() and HAAS_MODEL_PATH.stat().st_size == 174_627_045:
        return HAAS_MODEL_PATH
    HAAS_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{HAAS_MODEL_ID}/resolve/main/haas-ja-ternary.safetensors"
    temp_path = HAAS_MODEL_PATH.with_suffix(".safetensors.tmp")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "PodcastAISummarizer/1.0"})
        with urllib.request.urlopen(request, timeout=300) as response, open(temp_path, "wb") as out:
            shutil.copyfileobj(response, out)
        if temp_path.stat().st_size != 174_627_045:
            raise ValueError("Haas モデルのダウンロードサイズが一致しません。")
        digest = compute_file_sha256(temp_path)
        if digest != "d213d05ce39b86a345ed165eec036d3620b040c0945ca66508297b98d3b5d84f":
            raise ValueError("Haas モデルの SHA-256 検証に失敗しました。")
        temp_path.replace(HAAS_MODEL_PATH)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise
    return HAAS_MODEL_PATH


def transcribe_with_haas(audio_path: Path) -> str:
    from haas import load_audio, segments

    model_path = ensure_haas_model()
    model = load_haas_model(str(model_path))
    ffmpeg_path = find_ffmpeg()
    if not ffmpeg_path:
        raise RuntimeError("Haas の音声デコードには FFmpeg が必要です。FFmpeg のパスを確認してください。")
    with tempfile.TemporaryDirectory(prefix="haas_asr_") as temp_dir:
        wav_path = Path(temp_dir) / "audio.wav"
        command = [ffmpeg_path, "-y", "-i", str(audio_path), "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path)]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        wave = load_audio(str(wav_path))
    duration = len(wave) / 16000
    parts = list(segments(wave))
    progress = st.progress(0, text="Haas で日本語音声を認識中...")
    texts = []
    for index, part in enumerate(parts, 1):
        texts.append(model.transcribe([part])[0])
        progress.progress(index / len(parts), text=f"Haas 文字起こし: {index}/{len(parts)} パート")
    progress.empty()
    return "".join(texts)

# 保存先・管理ファイル
OUTPUT_DIR = PROJECT_ROOT / "Output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_podcast_output_dir(podcast_name: str | None = None) -> Path:
    """
    ポッドキャスト番組名に基づく保存先ディレクトリを返却（存在しない場合は自動作成）。
    既存のサブフォルダ（例: 'まぼろし会議', 'Howard Marks', 'Behind the Markets'）との柔軟な一致を優先。
    """
    if not podcast_name or not podcast_name.strip():
        folder = OUTPUT_DIR / "default"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    name = podcast_name.strip()
    safe_name = sanitize_filename(name)

    # 1. 完全一致する既存サブフォルダがあり、かつ中身がある場合は即座に再利用
    direct_match = OUTPUT_DIR / safe_name
    if direct_match.exists() and direct_match.is_dir() and any(direct_match.iterdir()):
        return direct_match

    # 2. 既存サブフォルダの部分一致探索（ファイルが存在するフォルダを優先）
    matching_dirs = []
    for d in OUTPUT_DIR.iterdir():
        if d.is_dir():
            d_name = d.name.lower()
            if d_name and (d_name in name.lower() or name.lower() in d_name):
                has_files = any(d.iterdir())
                matching_dirs.append((has_files, d))

    if matching_dirs:
        # ファイルが存在するフォルダを最優先、次いで名前の適合度
        matching_dirs.sort(key=lambda x: (not x[0], len(x[1].name)))
        return matching_dirs[0][1]

    # 3. なければ safe_name で新規作成
    folder = OUTPUT_DIR / safe_name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def canonical_filename_key(name: str) -> str:
    """ファイル名やベース名の NFD/NFC/NFKC 差異・全角記号・大文字小文字を吸収する照合用正規化キーを生成"""
    if not name:
        return ""
    normalized = normalize_text(name, single_line=True)
    return sanitize_filename(normalized).lower()


def strip_episode_prefix(stem: str) -> str:
    """先頭の YYYYMMDD_ または UUID_ プレフィックスを除去してタイトル部を取り出す"""
    if not stem:
        return ""
    m = re.match(
        r"^(?:\d{8}|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})_(.+)$",
        stem,
    )
    return m.group(1) if m else stem


def _split_output_suffix(filename: str) -> tuple[str, str] | None:
    """ファイル名から既知の拡張子（種別）を分離して (base, kind) を返す。対象外は None"""
    for sfx, kind in (
        (".summary.ja.md", "summary_ja"),
        (".summary.ja.txt", "summary_ja"),
        (".summary.en.md", "summary_en"),
        (".summary.en.txt", "summary_en"),
        (".mp3", "mp3"),
        (".txt", "txt"),
    ):
        if filename.endswith(sfx):
            return filename[:-len(sfx)], kind
    return None


def _suffix_to_kind(suffix: str) -> str | None:
    """拡張子指定を内部種別へマップ"""
    if suffix in (".summary.ja.md", ".summary.ja.txt"):
        return "summary_ja"
    if suffix in (".summary.en.md", ".summary.en.txt"):
        return "summary_en"
    if suffix == ".mp3":
        return "mp3"
    if suffix == ".txt":
        return "txt"
    return None


def build_local_output_index(podcast_name: str | None = None, output_root: Path | None = None) -> dict:
    """
    ローカルの Output/ 配下の実ファイルを1回スキャンし、
    正規化ベース名および正規化タイトル部による高速照合インデックスを構築する。
    優先順位:
      1. 対象番組フォルダ内の正規化ベース名一致 (local_exact)
      2. Output/ 全体の正規化ベース名一致 (global_exact)
      3. 対象番組フォルダ内の正規化タイトル一致 (local_title)
      4. Output/ 全体の正規化タイトル一致 (global_title)
    ※ .summary.* は .md を .txt より優先。0 バイトファイルは未済扱いとして除外。
    """
    root = output_root or OUTPUT_DIR
    preferred_dir: Path | None = None
    if podcast_name:
        if output_root is None:
            preferred_dir = get_podcast_output_dir(podcast_name)
        else:
            direct = root / sanitize_filename(podcast_name.strip())
            if direct.exists() and direct.is_dir():
                preferred_dir = direct
            else:
                low = podcast_name.strip().lower()
                for d in root.iterdir():
                    if d.is_dir() and (d.name.lower() in low or low in d.name.lower()):
                        preferred_dir = d
                        break

    index: dict[str, dict[tuple[str, str], Path]] = {
        "local_exact": {},
        "global_exact": {},
        "local_title": {},
        "global_title": {},
    }

    if not root.exists():
        return index

    def _register(bucket: dict[tuple[str, str], Path], key: tuple[str, str], path: Path) -> None:
        existing = bucket.get(key)
        if existing is None:
            bucket[key] = path
            return
        if path.name.endswith(".md") and not existing.name.endswith(".md"):
            bucket[key] = path

    pref_resolved = preferred_dir.resolve() if preferred_dir is not None else None
    for f in root.rglob("*"):
        if not f.is_file():
            continue
        try:
            if f.stat().st_size <= 0:
                continue
        except OSError:
            continue
        parsed = _split_output_suffix(f.name)
        if not parsed:
            continue
        base, kind = parsed
        exact_key = canonical_filename_key(base)
        title_key = canonical_filename_key(strip_episode_prefix(base))

        is_in_preferred = pref_resolved is not None and f.parent.resolve() == pref_resolved
        if exact_key:
            if is_in_preferred:
                _register(index["local_exact"], (exact_key, kind), f)
            _register(index["global_exact"], (exact_key, kind), f)
        if title_key:
            if is_in_preferred:
                _register(index["local_title"], (title_key, kind), f)
            _register(index["global_title"], (title_key, kind), f)

    return index


def lookup_local_output_file(
    index: dict,
    output_base: str,
    suffix: str,
    title_only: str | None = None,
) -> Path | None:
    """build_local_output_index で構築したインデックスからローカル実ファイルを解決"""
    kind = _suffix_to_kind(suffix)
    if not kind:
        return None
    exact_key = canonical_filename_key(output_base)
    title_src = title_only if title_only is not None else strip_episode_prefix(output_base)
    title_key = canonical_filename_key(title_src)

    if exact_key:
        hit = index["local_exact"].get((exact_key, kind))
        if hit and hit.exists():
            return hit
        hit = index["global_exact"].get((exact_key, kind))
        if hit and hit.exists():
            return hit
    if title_key:
        hit = index["local_title"].get((title_key, kind))
        if hit and hit.exists():
            return hit
        hit = index["global_title"].get((title_key, kind))
        if hit and hit.exists():
            return hit
    return None


def find_output_file(output_base: str, suffix: str, podcast_name: str | None = None) -> Path | None:
    """
    指定エピソードのファイルを探索して Path を返却。
    1. 対象フォルダ・ルートでの直接完全一致（0 バイト除外）
    2. Unicode NFKC 正規化・NFD/NFC 差異・全角記号・プレフィックス違いを吸収したローカル実態照合
    ※ .summary.* の場合は .md と .txt の相互フォールバック探索を透過的に実施
    """
    suffixes_to_try = [suffix]
    if suffix.endswith(".md"):
        suffixes_to_try.append(suffix[:-3] + ".txt")
    elif suffix.endswith(".txt"):
        suffixes_to_try.insert(0, suffix[:-4] + ".md")

    dirs_to_check = []
    if podcast_name:
        dirs_to_check.append(get_podcast_output_dir(podcast_name))
    dirs_to_check.append(OUTPUT_DIR)

    # 1. 直接一致パス探索（O(1) パス）
    for sfx in suffixes_to_try:
        filename = f"{output_base}{sfx}"
        for d in dirs_to_check:
            p = d / filename
            try:
                if p.exists() and p.is_file() and p.stat().st_size > 0:
                    return p
            except OSError:
                continue

    # 2. 既知拡張子なら正規化インデックス照合（NFD/NFC/NFKC・全角記号・プレフィックス違い吸収）
    if _suffix_to_kind(suffix) is not None:
        local_idx = build_local_output_index(podcast_name)
        return lookup_local_output_file(local_idx, output_base, suffix)

    # 3. 未知の拡張子向けフォールバック探索
    for sfx in suffixes_to_try:
        filename = f"{output_base}{sfx}"
        matched = [f for f in OUTPUT_DIR.rglob(filename) if f.is_file()]
        if matched:
            return matched[0]
        for d in dirs_to_check:
            matched_wild = [f for f in d.glob(f"*_{filename}") if f.is_file()]
            if matched_wild:
                return matched_wild[0]
        matched_wild_all = [f for f in OUTPUT_DIR.rglob(f"*_{filename}") if f.is_file()]
        if matched_wild_all:
            return matched_wild_all[0]

    return None
PODCAST_LIST_FILE = PROJECT_ROOT / "saved_podcasts.json"
PROCESSED_GUIDS_FILE = PROJECT_ROOT / "processed_guids.json"
LEGACY_GUID_FILE = PROJECT_ROOT / "last_processed_guid.txt"

# ページ基本設定
st.set_page_config(
    page_title="Podcast AI Summarizer",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# スタイル読み込み (Design.md §1.1 / BAN-09 準拠: 外部 CSS 一本化)
def load_css(css_path: Path) -> None:
    if css_path.exists():
        css_content = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)


load_css(PROJECT_ROOT / "styles.css")


# --- ユーティリティ・管理関数 ---
def sanitize_filename(name: str) -> str:
    name = re.sub(r'[\\/*?:"<>|]', "", name)
    name = re.sub(r"\s+", "_", name)
    return name.strip("_")


def format_duration(seconds: int | float | None, allow_zero: bool = False) -> str:
    if seconds is None or seconds < 0 or (seconds == 0 and not allow_zero):
        return "不明"
    total_sec = int(seconds)
    m, s = divmod(total_sec, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}時間{m:02d}分{s:02d}秒"
    return f"{m}分{s:02d}秒"


def format_date_ymd(iso_str: str) -> str:
    """エピソードの公開日時から YYYYMMDD 文字列を抽出（取得不能時は空文字）"""
    if not iso_str:
        return ""
    try:
        dt = datetime.datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        local_dt = dt.astimezone()
        return local_dt.strftime("%Y%m%d")
    except Exception:
        import re
        m = re.search(r"(\d{4})[-/]?(\d{2})[-/]?(\d{2})", iso_str)
        if m:
            return f"{m.group(1)}{m.group(2)}{m.group(3)}"
        return ""


def format_date(iso_str: str) -> str:
    if not iso_str:
        return "不明"
    try:
        dt = datetime.datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        local_dt = dt.astimezone()
        return local_dt.strftime("%Y年%m月%d日 %H:%M")
    except Exception:
        return iso_str


def load_saved_podcasts() -> list[dict]:
    """登録済みポッドキャスト一覧を取得"""
    podcasts = []
    if PODCAST_LIST_FILE.exists():
        try:
            podcasts = json.loads(PODCAST_LIST_FILE.read_text(encoding="utf-8"))
        except Exception:
            podcasts = []
    if not podcasts:
        # デフォルト候補
        podcasts = [
            {
                "name": "Behind the Markets Podcast",
                "url": "https://pocketcasts.com/podcast/behind-the-markets-podcast/13110350-be7f-0134-10a8-25324e2a541d",
                "default_is_monologue": False
            }
        ]
        save_saved_podcasts(podcasts)
    else:
        for p in podcasts:
            if "default_is_monologue" not in p:
                p["default_is_monologue"] = False
            if "language" not in p:
                p["language"] = "ja" if re.search(r"[぀-ゟ゠-ヿ一-鿿]", p.get("name", "")) else "en"
    return podcasts


def save_saved_podcasts(podcasts: list[dict]) -> None:
    """登録済みポッドキャスト一覧を保存"""
    PODCAST_LIST_FILE.write_text(json.dumps(podcasts, ensure_ascii=False, indent=2), encoding="utf-8")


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


def load_processed_guids() -> dict[str, dict[str, object]]:
    """番組別またはGUID別の処理済み記録を標準構造（last_guid / processed_guids）で取得"""
    records: dict[str, dict[str, object]] = {}
    if PROCESSED_GUIDS_FILE.exists():
        try:
            raw_records = json.loads(PROCESSED_GUIDS_FILE.read_text(encoding="utf-8"))
        except Exception:
            raw_records = {}
        if isinstance(raw_records, dict):
            for key, val in raw_records.items():
                records[str(key)] = _normalize_guid_entry(val)

    # 既存の legacy txt があれば統合
    if LEGACY_GUID_FILE.exists():
        legacy_val = LEGACY_GUID_FILE.read_text(encoding="utf-8").strip()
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


def save_processed_guid(podcast_key: str, guid: str) -> None:
    """処理済みGUIDを番組ごとの履歴リストへ重複なく追記し、アトミックに保存"""
    clean_guid = (guid or "").strip()
    if not clean_guid:
        return
    records = load_processed_guids()
    entry = _normalize_guid_entry(records.get(podcast_key))
    guids = entry["processed_guids"]
    if clean_guid not in guids:
        guids.append(clean_guid)
    entry["last_guid"] = clean_guid
    records[podcast_key] = entry
    _atomic_write_text(PROCESSED_GUIDS_FILE, json.dumps(records, ensure_ascii=False, indent=2))
    # レガシーファイルも互換性のため更新
    _atomic_write_text(LEGACY_GUID_FILE, clean_guid)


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



@st.cache_data(ttl=180, show_spinner=False)
def fetch_feed_data(url_or_uuid: str) -> tuple[dict, list[dict]]:
    """Pocket Casts Cache API または URL から番組情報とエピソード一覧を取得"""
    uuid = extract_podcast_uuid(url_or_uuid)
    if uuid:
        cache_url = f"https://cache.pocketcasts.com/podcast/full/{uuid}"
        req = urllib.request.Request(
            cache_url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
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


def is_episode_processed(ep_guid: str, ep_title: str, podcast_key: str = "", podcast_name: str = "", ep_published: str = "") -> bool:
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


GEMINI_ASR_FALLBACK_ORDER = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-transcribe",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]
TRANSCRIBE_MAX_DURATION_SEC = 50 * 60  # 50分未満限定 (98,304トークン上限対策)
GEMINI_MONOLOGUE_CHUNK_MINUTES = {
    "gemini-3.5-transcribe": 45,
    "gemini-3.6-flash": 25,
    "gemini-3.8-flash": 25,
    "gemini-3.5-flash-lite": 25,
    "gemini-3.1-flash-lite": 25,
}
DEFAULT_MONOLOGUE_CHUNK_MINUTES = 25
DIALOGUE_CHUNK_MINUTES = 15
RESPLIT_MARGIN_SEC = 3 * 60  # split_audio_into_chunks の min_chunk_minutes=3 吸収マージン
RETRY_BACKOFF_DELAYS = (4, 8)  # 503/429 リトライ待機秒数（計3回試行）


def get_chunk_minutes_for_model(model_name: str, is_monologue: bool) -> int:
    """モデルと出演者構成に応じた標準チャンク分割分数（分）を返す"""
    if not is_monologue:
        return DIALOGUE_CHUNK_MINUTES
    clean_model = (model_name or "gemini-3.8-flash").strip()
    if clean_model.startswith("models/"):
        clean_model = clean_model[len("models/"):]
    return GEMINI_MONOLOGUE_CHUNK_MINUTES.get(clean_model, DEFAULT_MONOLOGUE_CHUNK_MINUTES)


def needs_fallback_resplit(try_model: str, duration_sec: float | None, is_monologue: bool) -> bool:
    """フォールバック先モデルに対して現在の音声尺が推奨チャンク上限を超過しているか判定"""
    if duration_sec is None or duration_sec <= 0:
        return False
    target_min = get_chunk_minutes_for_model(try_model, is_monologue)
    return duration_sec > (target_min * 60 + RESPLIT_MARGIN_SEC)


def build_asr_candidate_models(selected_model: str, duration_sec: float | None = None) -> list[str]:
    """音声尺(50分未満制限)と優先順位に基づきASR候補モデルリストを構築"""
    clean_model = (selected_model or "gemini-3.8-flash").strip()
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


def _transcribe_single_audio_file_with_gemini(
    audio_path: Path,
    api_key: str,
    model_name: str,
    prompt: str,
    caption_prefix: str = "",
    duration_sec: float | None = None,
    is_monologue: bool = False,
    fallback_resplit_fn=None,
) -> str:
    """単一の音声ファイルを Gemini File API 経由でアップロードし文字起こしを実行"""
    import json
    import time
    import urllib.request
    import urllib.error

    clean_key = api_key.strip()
    file_size = audio_path.stat().st_size
    display_name = audio_path.name

    prefix_str = f"[{caption_prefix}] " if caption_prefix else ""
    st.caption(f"{prefix_str}☁️ Gemini File API へ音声ファイル ({display_name}, {file_size / (1024*1024):.1f} MB) をアップロード中...")

    # 1. Resumable Upload の初期化
    init_url = "https://generativelanguage.googleapis.com/upload/v1beta/files"
    init_headers = {
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(file_size),
        "X-Goog-Upload-Header-Content-Type": "audio/mp3",
        "Content-Type": "application/json",
        "x-goog-api-key": clean_key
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
            "X-Goog-Upload-Command": "upload, finalize"
        }
        upload_req = urllib.request.Request(upload_url, data=audio_bytes, headers=upload_headers, method="POST")

        with urllib.request.urlopen(upload_req, timeout=300) as resp:
            file_info = json.loads(resp.read().decode("utf-8")).get("file", {})

        file_name = file_info.get("name")
        file_uri = file_info.get("uri")

        if not file_uri or not file_name:
            raise ValueError(f"アップロード後のファイル情報取得に失敗しました: {file_info}")

        # 3. サーバー側での音声ファイル前処理待ち
        with st.spinner(f"{prefix_str}Gemini クラウド側で音声ファイルを解析・前処理中..."):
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
                                "file_uri": file_uri
                            }
                        },
                        {
                            "text": prompt
                        }
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.2
            },
            "safetySettings": [
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_CIVIC_INTEGRITY", "threshold": "BLOCK_NONE"}
            ]
        }

        last_error = None
        for try_model in candidate_models:
            if fallback_resplit_fn is not None and needs_fallback_resplit(try_model, duration_sec, is_monologue):
                target_chunk_min = get_chunk_minutes_for_model(try_model, is_monologue)
                st.caption(f"{prefix_str}🔄 {try_model} 向けに {target_chunk_min} 分単位へ再分割して処理を継続します...")
                return fallback_resplit_fn(try_model, target_chunk_min)

            st.caption(f"{prefix_str}🧠 Gemini ({try_model}) で音声認識と話者分離を実行中...")
            gen_url = f"https://generativelanguage.googleapis.com/v1beta/models/{try_model}:generateContent"
            gen_req = urllib.request.Request(
                gen_url,
                data=json.dumps(req_body).encode("utf-8"),
                headers={"Content-Type": "application/json", "x-goog-api-key": clean_key},
                method="POST"
            )

            max_attempts = len(RETRY_BACKOFF_DELAYS) + 1
            for attempt in range(max_attempts):
                try:
                    with urllib.request.urlopen(gen_req, timeout=300) as resp:
                        gen_resp = json.loads(resp.read().decode("utf-8"))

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
                        has_loop = bool(re.search(r'(.{2,30}?)\1{8,}', full_transcript))
                        if full_transcript and not has_loop:
                            return normalize_transcript_style(full_transcript, is_monologue=is_monologue)
                        elif has_loop:
                            last_error = f"{try_model}: 異常な繰り返し（ループ）を検出しました"
                        else:
                            last_error = f"{try_model}: 生成テキストが空でした (finishReason: {finish_reason})"
                    else:
                        prompt_fb = gen_resp.get("promptFeedback", {})
                        last_error = f"{try_model}: 候補が返されませんでした (promptFeedback: {prompt_fb})"

                    st.caption(f"⚠️ {last_error}。代替モデルへフォールバックします...")
                    break

                except urllib.error.HTTPError as e:
                    err_body = e.read().decode("utf-8", errors="ignore")
                    last_error = f"{try_model} (HTTP {e.code}): {err_body}"
                    if e.code in (429, 503) and attempt < max_attempts - 1:
                        wait_sec = RETRY_BACKOFF_DELAYS[attempt]
                        st.caption(f"⚠️ {try_model} が混雑中 (HTTP {e.code})。{wait_sec}秒待機後に再試行します... ({attempt + 1}/{len(RETRY_BACKOFF_DELAYS)})")
                        time.sleep(wait_sec)
                        continue
                    else:
                        st.caption(f"⚠️ {last_error}。代替モデルへフォールバックします...")
                        break
                except Exception as e:
                    last_error = f"{try_model} 通信エラー: {e}"
                    st.caption(f"⚠️ {last_error}。代替モデルへフォールバックします...")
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
    model_name: str = "gemini-3.8-flash",
    podcast_title: str = "",
    chunk_minutes: int | None = None,
    is_monologue: bool = False,
    base_offset_sec: int = 0,
    _allow_fallback_resplit: bool = True,
) -> str:
    """
    Gemini Files REST API を用いて音声を文字起こし。
    長尺音声はモデルおよび出演者構成に応じた分割分数（一人語り: gemini-3.5-transcribe は45分、
    その他汎用モデルは25分 / 複数人対談: 15分）で自動チャンク分割し、前パートの文脈を引き継いで結合する。
    """
    if chunk_minutes is None:
        chunk_minutes = get_chunk_minutes_for_model(model_name, is_monologue)

    ffmpeg_path = find_ffmpeg()
    duration_sec = 0.0
    if ffmpeg_path:
        try:
            duration_sec = get_audio_duration(audio_path, ffmpeg_path)
        except Exception:
            duration_sec = 0.0

    # 分割閾値以下、または ffmpeg 検出不能な場合は単一処理
    threshold_sec = chunk_minutes * 60
    if not ffmpeg_path or duration_sec <= threshold_sec:
        prompt = build_chunk_prompt(
            podcast_title=podcast_title,
            chunk_index=1,
            total_chunks=1,
            is_monologue=is_monologue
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
                )

        raw_text = _transcribe_single_audio_file_with_gemini(
            audio_path=audio_path,
            api_key=api_key,
            model_name=model_name,
            prompt=prompt,
            duration_sec=duration_sec if duration_sec > 0 else None,
            is_monologue=is_monologue,
            fallback_resplit_fn=resplit_cb,
        )
        if not resplit_used["flag"] and base_offset_sec > 0:
            return adjust_timestamps(raw_text, base_offset_sec)
        return raw_text

    # 分割閾値超の場合はチャンク分割処理
    chunks = split_audio_into_chunks(audio_path, ffmpeg_path, chunk_minutes=chunk_minutes)
    total_chunks = len(chunks)
    split_reason = "一人語りの文脈維持" if is_monologue else "話者分離の精度維持"
    clean_display_model = (model_name or "gemini-3.8-flash").strip()
    if clean_display_model.startswith("models/"):
        clean_display_model = clean_display_model[len("models/"):]
    st.info(
        f"⏱️ 長尺音声（{format_duration(duration_sec)}）を検出しました。"
        f"{split_reason}および {clean_display_model} の安定処理のため {total_chunks} 個のパート（各 {chunk_minutes} 分）に自動分割して順次文字起こしを実行します。"
    )

    transcripts = []
    accumulated_speakers = []
    last_tail = ""
    temp_dir_to_clean = None

    try:
        progress_bar = st.progress(0, text="音声チャンクの文字起こしを開始します...")
        for idx, (chunk_file, start_sec, dur_sec) in enumerate(chunks):
            if chunk_file != audio_path and chunk_file.parent.name.startswith("audio_chunks_"):
                temp_dir_to_clean = chunk_file.parent

            part_num = idx + 1
            abs_start_sec = base_offset_sec + start_sec
            start_str = format_duration(abs_start_sec, allow_zero=True)
            end_str = format_duration(abs_start_sec + dur_sec, allow_zero=True)
            caption_prefix = f"パート {part_num}/{total_chunks} ({start_str}〜{end_str})"
            progress_bar.progress(int((idx / total_chunks) * 100), text=f"🎙️ {caption_prefix} を処理中...")

            # コンテキスト引き継ぎプロンプトの構築
            prompt = build_chunk_prompt(
                podcast_title=podcast_title,
                chunk_index=part_num,
                total_chunks=total_chunks,
                previous_speakers=accumulated_speakers,
                previous_tail=last_tail,
                is_monologue=is_monologue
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

        progress_bar.progress(100, text=f"✅ 全 {total_chunks} パートの文字起こしが完了しました！結合中...")

    finally:
        if temp_dir_to_clean and temp_dir_to_clean.exists():
            try:
                shutil.rmtree(temp_dir_to_clean, ignore_errors=True)
            except Exception:
                pass

    # シームレスに結合し、全チャンク・全モデルのスタイルを最終統一
    full_transcript = normalize_transcript_style("\n\n".join(transcripts), is_monologue=is_monologue)
    return full_transcript



def is_japanese_podcast(podcast_name: str = "", feed_language: str = "", text_sample: str = "", saved_lang: str | None = None) -> bool:
    """
    番組が日本語ポッドキャストかどうかを判定。
    1. saved_podcasts に設定がある場合はそれを最優先 ("ja" / "en")
    2. フィード言語コード（ja, ja-JP 等）の判定
    3. 番組名やテキストサンプルの日本語文字（ひらがな・カタカナ・漢字）の含有判定
    """
    if saved_lang:
        return saved_lang.lower().startswith("ja")
    if feed_language and feed_language.lower().startswith("ja"):
        return True
    combined = f"{podcast_name} {text_sample}"
    ja_chars = len(re.findall(r"[぀-ゟ゠-ヿ一-鿿]", combined))
    return ja_chars >= 5


def download_episode_audio(
    ep_title: str,
    ep_media_url: str,
    podcast_name: str = "",
    ep_published: str = "",
    ep_guid: str = ""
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
    gemini_model: str = "gemini-3.8-flash",
    podcast_name: str = "",
    is_monologue: bool = False,
    ep_published: str = "",
    podcast_language: str = "ja"
):
    """1エピソードをダウンロード -> 文字起こし(Whisper or Gemini) -> 要約 -> 保存 -> GUID更新"""
    safe_title = sanitize_filename(ep_title)
    ymd = format_date_ymd(ep_published)
    prefix = ymd if ymd else (ep_guid if ep_guid else "")
    output_base = f"{prefix}_{safe_title}" if prefix else safe_title

    # ポッドキャストごとの保存先ディレクトリを取得
    target_dir = get_podcast_output_dir(podcast_name)

    txt_path = target_dir / f"{output_base}.txt"
    ja_path = target_dir / f"{output_base}.summary.ja.md"
    en_path = target_dir / f"{output_base}.summary.en.md"
    audio_path = target_dir / f"{output_base}.mp3"

    # 既存の音声ファイル探索（新YYYYMMDD優先、旧GUIDフォールバック）
    existing_audio = find_output_file(output_base, ".mp3", podcast_name)
    if not existing_audio and ep_guid:
        legacy_base = f"{ep_guid}_{safe_title}"
        existing_audio = find_output_file(legacy_base, ".mp3", podcast_name)

    if existing_audio and existing_audio.exists() and existing_audio.stat().st_size > 0:
        st.write(f"📁 **既存のローカル音声ファイルを使用します:** `{existing_audio.name}`")
        audio_path = existing_audio
    else:
        st.write(f"📥 **ステップ 1/3: 音声をダウンロード中... ({target_dir.name} フォルダに保存)**")
        st.caption(f"URL: `{ep_media_url}`")
        req = urllib.request.Request(ep_media_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(audio_path, "wb") as out:
            shutil.copyfileobj(resp, out)
        st.write(f"✅ 音声ファイル保存完了: `{audio_path.name}`")

    # 文字起こし実行
    if asr_engine == "gemini":
        if not gemini_key:
            raise ValueError("Gemini 文字起こしを利用するには Gemini API Key の設定が必要です。サイドバーで入力してください。")
        mode_label = "（一人語りモード）" if is_monologue else "＆話者分離"
        st.write(f"🎙️ **ステップ 2/3: Gemini ({gemini_model}) マルチモーダルで文字起こし{mode_label}を実行中...**")
        full_title = f"{podcast_name} - {ep_title}" if podcast_name else ep_title
        transcript_text = transcribe_audio_with_gemini(
            audio_path=audio_path,
            api_key=gemini_key,
            model_name=gemini_model,
            podcast_title=full_title,
            is_monologue=is_monologue
        )
    elif asr_engine == "haas":
        st.write("🎙️ **ステップ 2/3: Haas-ja-v1.0-Ternary で日本語文字起こし中...**")
        transcript_text = transcribe_with_haas(audio_path)
    else:
        # FFmpeg 設定
        ffmpeg_path = find_ffmpeg()
        if ffmpeg_path:
            os.environ["FFMPEG_BINARY"] = ffmpeg_path
            os.environ["PATH"] = str(Path(ffmpeg_path).parent) + os.pathsep + os.environ.get("PATH", "")

        # Whisper 文字起こし
        st.write(f"🎙️ **ステップ 2/3: Whisper ({model_size}) で文字起こし中...** (長尺音声の場合は数分かかります)")
        model = get_cached_whisper_model(model_size)
        transcript_text, segments = transcribe_audio(model, audio_path, "auto")
        if segments:
            transcript_text = format_whisper_segments(segments)
        transcript_text = normalize_transcript_style(transcript_text, is_monologue=True)

    txt_path.write_text(transcript_text, encoding="utf-8")
    st.write(f"✅ 文字起こし完了: `{txt_path.name}` ({len(transcript_text):,} 文字)")

    # LLM 要約（日本語ポッドキャストでは英語サマリ作成をスキップ）
    is_ja = is_japanese_podcast(podcast_name=podcast_name, text_sample=transcript_text[:300], saved_lang=podcast_language)

    if is_ja:
        st.write(f"🧠 **ステップ 3/3: LLM ({llm_prov}) で日本語要約を生成中... (※日本語番組のため英語サマリ作成はスキップ)**")
        ja_sum = generate_japanese_summary(transcript_text, "ja", llm_provider=llm_prov)
        en_sum = ""
        ja_path.write_text(ja_sum or "(要約生成失敗)", encoding="utf-8")
        st.write("✅ 日本語要約保存完了（英語サマリはスキップ）")
    else:
        st.write(f"🧠 **ステップ 3/3: LLM ({llm_prov}) で日英要約を生成中...**")
        ja_sum = generate_japanese_summary(transcript_text, "en", llm_provider=llm_prov)
        en_sum = generate_english_summary(transcript_text, "en", llm_provider=llm_prov)
        ja_path.write_text(ja_sum or "(要約生成失敗)", encoding="utf-8")
        en_path.write_text(en_sum or "(要約生成失敗)", encoding="utf-8")
        st.write("✅ 日本語・英語の要約保存完了")

    # GUID を更新
    if ep_guid:
        save_key = podcast_key if podcast_key else "default"
        save_processed_guid(save_key, ep_guid)
        st.write(f"🔖 処理済み GUID を更新しました: `{ep_guid}`")

    return transcript_text, ja_sum, en_sum



# --- サイドバー設定 ---
st.sidebar.title("⚙️ 設定")

st.sidebar.subheader("🤖 AI 要約設定")
llm_provider = st.sidebar.selectbox(
    "LLM プロバイダー",
    ["auto", "gemini", "openai", "ollama", "textrank"],
    index=0,
    help="auto: APIキーがあればGemini/OpenAI、無ければTextRankに自動フォールバック"
)

default_gemini_key = os.environ.get("GEMINI_API_KEY", "")
gemini_key_input = st.sidebar.text_input(
    "🔑 Gemini API Key",
    value=default_gemini_key,
    type="password",
    help="GEMINI_API_KEY 環境変数がセットされている場合は自動読込されます"
)
if gemini_key_input:
    os.environ["GEMINI_API_KEY"] = gemini_key_input

default_openai_key = os.environ.get("OPENAI_API_KEY", "")
openai_key_input = st.sidebar.text_input(
    "🔑 OpenAI API Key",
    value=default_openai_key,
    type="password",
    help="OPENAI_API_KEY 環境変数がセットされている場合は自動読込されます"
)
if openai_key_input:
    os.environ["OPENAI_API_KEY"] = openai_key_input

st.sidebar.subheader("🎙️ 文字起こし設定")
asr_engine = st.sidebar.selectbox(
    "文字起こしエンジン",
    [
        "Gemini (マルチモーダル / 話者分離対応)",
        "Whisper (ローカルモデル)",
        "Haas-ja-v1.0-Ternary (日本語 / ローカル)"
    ],
    index=0,
    help="Gemini: 音声を直接Geminiに渡して話者分離付きで文字起こし / Whisper: PC上でローカル実行"
)

whisper_model = "base"
gemini_asr_model = "gemini-3.8-flash"
if asr_engine.startswith("Whisper"):
    whisper_model = st.sidebar.selectbox(
        "Whisper モデルサイズ",
        ["tiny", "base", "small", "medium", "large"],
        index=0,
        help="tiny: 軽量 / base: 標準 / small, medium, large: 拡張モデル"
    )
else:
    model_choice = st.sidebar.selectbox(
        "Gemini モデル",
        [
            "gemini-3.8-flash (第一選択 / 標準推奨)",
            "gemini-3.6-flash (標準予備 / 単独25分分割)",
            "gemini-3.5-transcribe (短尺特化: 50分未満 / 単独45分分割)",
            "gemini-3.5-flash-lite (軽量 / 高枠)",
            "gemini-3.1-flash-lite (最終予備)"
        ],
        index=0,
        help="音声認識および話者分離に使用するGeminiモデル（単独音声の標準分割サイズ: 3.5-transcribe は 45分、3.6 / 3.8 / lite系は 25分、複数人対談は全モデル 15分）"
    )
    gemini_asr_model = model_choice.split()[0]
    if not gemini_key_input:
        st.sidebar.warning("⚠️ Gemini API Key を設定してください")





st.sidebar.markdown("---")
st.sidebar.subheader("💡 システム状態")
ffmpeg_path = find_ffmpeg()
if ffmpeg_path:
    st.sidebar.success("✅ FFmpeg 検出済み")
else:
    st.sidebar.error("❌ FFmpeg 未検出 (音声変換に必要です)")

# --- メインエリア ---
st.markdown('<div class="main-header">🎙️ Podcast AI Summarizer</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">ポッドキャストの監視 ➔ 音声取得 ➔ 文字起こし ➔ AI 要約</div>', unsafe_allow_html=True)

if "pipeline_errors" not in st.session_state:
    st.session_state["pipeline_errors"] = []
if st.session_state["pipeline_errors"]:
    st.error(f"前回の処理で {len(st.session_state['pipeline_errors'])} 件のエラーが発生しました。詳細を確認してください。")
    for error_record in reversed(st.session_state["pipeline_errors"]):
        with st.expander(f"{error_record['title']} — {error_record['message'][:160]}"):
            st.code(error_record["traceback"] or error_record["message"])
    if st.button("エラー履歴を消去", key="clear_pipeline_errors"):
        st.session_state["pipeline_errors"] = []
        st.rerun()

# ポッドキャスト選択・入力バー
saved_podcasts = load_saved_podcasts()
st.markdown("### 📻 対象ポッドキャストの指定")

podcast_options = [p["name"] for p in saved_podcasts] + ["✏️ URLを直接指定"]
default_idx = 0
current_selected = st.session_state.get("selected_podcast_name")
if current_selected in podcast_options:
    default_idx = podcast_options.index(current_selected)

col_sel, col_del, col_custom = st.columns([5, 1, 6])

with col_sel:
    selected_option = st.selectbox("登録済み番組から選択", podcast_options, index=default_idx)
    st.session_state["selected_podcast_name"] = selected_option

with col_del:
    st.write("")
    st.write("")
    if selected_option != "✏️ URLを直接指定":
        if st.button("🗑️", key="del_selected_pod", help=f"「{selected_option}」を登録から削除"):
            saved_podcasts = [p for p in saved_podcasts if p["name"] != selected_option]
            save_saved_podcasts(saved_podcasts)
            st.session_state["selected_podcast_name"] = saved_podcasts[0]["name"] if saved_podcasts else "✏️ URLを直接指定"
            st.toast(f"🗑️ 「{selected_option}」の登録を解除しました", icon="ℹ️")
            st.rerun()

active_entry = next((p for p in saved_podcasts if p["name"] == selected_option), None)
current_podcast_is_monologue = active_entry.get("default_is_monologue", False) if active_entry else False
current_podcast_language = active_entry.get("language", "ja") if active_entry else "ja"

with col_custom:
    if selected_option == "✏️ URLを直接指定":
        active_url = st.text_input("Pocket Casts 番組 URL または UUID (入力すると自動保存されます)", placeholder="https://pocketcasts.com/podcast/...")
    else:
        active_url = active_entry["url"] if active_entry else ""
        c_mode, c_lang = st.columns([1, 1])
        with c_mode:
            selected_default_mode = st.radio(
                "⚙️ 標準構成",
                ["👥 対談", "🎙️ 単独"],
                index=1 if current_podcast_is_monologue else 0,
                horizontal=True,
                key=f"default_speaker_mode_{selected_option}",
                help="この番組のエピソード要約時に初期選択される構成です。"
            )
        with c_lang:
            selected_lang_label = st.radio(
                "🌐 番組言語",
                ["🇯🇵 日本語", "🇺🇸 英語"],
                index=0 if current_podcast_language == "ja" else 1,
                horizontal=True,
                key=f"podcast_language_{selected_option}",
                help="日本語番組では英語サマリ作成を省略し、API消費を50%削減します。"
            )

        new_default_mono = selected_default_mode.startswith("🎙️")
        new_lang = "ja" if selected_lang_label.startswith("🇯🇵") else "en"

        changed = False
        if active_entry and new_default_mono != current_podcast_is_monologue:
            active_entry["default_is_monologue"] = new_default_mono
            changed = True
        if active_entry and new_lang != current_podcast_language:
            active_entry["language"] = new_lang
            changed = True

        if changed:
            save_saved_podcasts(saved_podcasts)
            st.toast(f"💾 「{selected_option}」の設定を更新しました", icon="✅")
            st.rerun()

# ポッドキャストデータ取得
podcast_info, episodes = {}, []
podcast_key = extract_podcast_uuid(active_url) or sanitize_filename(selected_option)

if active_url.strip():
    try:
        podcast_info, episodes = fetch_feed_data(active_url.strip())
    except Exception as e:
        st.error(f"ポッドキャスト情報の取得に失敗しました: {e}")

# URL直接指定時の自動登録処理
if selected_option == "✏️ URLを直接指定" and active_url.strip() and episodes:
    if not is_podcast_already_saved(active_url.strip(), saved_podcasts):
        p_title = podcast_info.get("title") or "新規ポッドキャスト"
        existing_names = [p["name"] for p in saved_podcasts]
        final_name = p_title
        counter = 2
        while final_name in existing_names:
            final_name = f"{p_title} ({counter})"
            counter += 1

        saved_podcasts.append({
            "name": final_name,
            "url": active_url.strip(),
            "default_is_monologue": False
        })
        save_saved_podcasts(saved_podcasts)
        st.session_state["selected_podcast_name"] = final_name
        st.toast(f"📌 「{final_name}」を登録済み番組として自動保存しました！", icon="✅")
        st.rerun()

# 番組メタデータの表示
if podcast_info and episodes:
    p_title = normalize_text(podcast_info.get("title") or selected_option, single_line=True)
    p_author = normalize_text(podcast_info.get("author") or "不明", single_line=True)
    p_desc = normalize_text(podcast_info.get("description") or "", single_line=True)
    p_desc_short = p_desc[:220] + ("..." if len(p_desc) > 220 else "")

    st.markdown(f"""
<div class="podcast-card">
    <div class="podcast-card-title">{html.escape(p_title)}</div>
    <div class="podcast-card-meta">👤 <b>配信者:</b> {html.escape(p_author)} &nbsp;&nbsp;|&nbsp;&nbsp; 📦 <b>エピソード数:</b> {len(episodes)} 件</div>
    <div class="podcast-card-desc">{html.escape(p_desc_short)}</div>
</div>
""", unsafe_allow_html=True)


# タブ構成 (エピソード一覧・テキスト要約・アーカイブの3大構成)
tab1, tab2, tab3 = st.tabs([
    "📋 エピソード一覧",
    "📄 テキスト要約",
    "📚 アーカイブ閲覧"
])


# ==========================================
# タブ 1: 📋 エピソード一覧 (統合タブ)
# ==========================================
with tab1:
    st.subheader("📋 エピソード一覧")

    col_btn, col_blank = st.columns([1, 4])
    with col_btn:
        if st.button("🔄 最新フィード再取得", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    if not episodes:
        st.info("ポッドキャストのURLを指定すると、エピソード一覧が表示されます。")
    else:
        # ローカルの出力実ファイルを一括スキャン（NFD/NFC差異・全角記号・プレフィックス違いを吸収）
        local_index = build_local_output_index(p_title)

        # エピソードごとの処理状態を判定
        table_rows = []
        for idx, ep in enumerate(episodes):
            t_title = ep.get("title") or "Untitled Episode"
            t_guid = ep.get("uuid") or ep.get("id") or ep.get("url") or ""
            t_pub = ep.get("published") or ""
            t_dur = ep.get("duration")
            t_url = ep.get("url") or ep.get("media_url") or ""
            safe_title = sanitize_filename(t_title)
            ymd = format_date_ymd(t_pub)
            prefix = ymd if ymd else (t_guid if t_guid else "")
            output_base = f"{prefix}_{safe_title}" if prefix else safe_title

            audio_file = lookup_local_output_file(local_index, output_base, ".mp3", title_only=safe_title)
            has_audio = bool(audio_file and audio_file.exists() and audio_file.stat().st_size > 0)
            summary_file = lookup_local_output_file(local_index, output_base, ".summary.ja.md", title_only=safe_title)
            has_summary = bool(summary_file and summary_file.exists() and summary_file.stat().st_size > 0)

            table_rows.append({
                "選択": False,
                "No": idx + 1,
                "公開日": ymd if ymd else format_date(t_pub),
                "タイトル": t_title,
                "再生時間": format_duration(t_dur),
                "音声データ": "✅ 済" if has_audio else "⏳ 未",
                "要約データ": "✅ 済" if has_summary else "⏳ 未",
                "_idx": idx,
                "_has_audio": has_audio,
                "_has_summary": has_summary
            })

        df_episodes = pd.DataFrame(table_rows)

        # クイック選択ツールバー
        col_q1, col_q2, col_q3, col_q4, col_q_space = st.columns([1.5, 1.5, 1.2, 1.2, 3])
        
        # 選択状態のセッションキー管理
        select_state_key = f"selected_rows_{podcast_key}"
        editor_ver_key = f"ep_editor_ver_{podcast_key}"
        if select_state_key not in st.session_state:
            st.session_state[select_state_key] = [False] * len(episodes)
        elif len(st.session_state[select_state_key]) != len(episodes):
            st.session_state[select_state_key] = [False] * len(episodes)
        if editor_ver_key not in st.session_state:
            st.session_state[editor_ver_key] = 0

        with col_q1:
            if st.button("🆕 最新回を選択", key=f"q_latest_{podcast_key}", use_container_width=True):
                new_state = [False] * len(episodes)
                if new_state:
                    new_state[0] = True
                st.session_state[select_state_key] = new_state
                st.session_state[editor_ver_key] += 1
                st.rerun()

        with col_q2:
            if st.button("⚡ 未処理を選択", key=f"q_unproc_{podcast_key}", use_container_width=True):
                st.session_state[select_state_key] = [not row["_has_summary"] for row in table_rows]
                st.session_state[editor_ver_key] += 1
                st.rerun()

        with col_q3:
            if st.button("☑️ 全選択", key=f"q_all_{podcast_key}", use_container_width=True):
                st.session_state[select_state_key] = [True] * len(episodes)
                st.session_state[editor_ver_key] += 1
                st.rerun()

        with col_q4:
            if st.button("⬜ 全解除", key=f"q_clear_{podcast_key}", use_container_width=True):
                st.session_state[select_state_key] = [False] * len(episodes)
                st.session_state[editor_ver_key] += 1
                st.rerun()

        # セッションの選択状態を DataFrame に適用
        df_episodes["選択"] = st.session_state[select_state_key]

        # 高密度1行ステータスバー (Design.md §1.4-2)
        total_eps = len(table_rows)
        audio_done_cnt = sum(1 for r in table_rows if r["_has_audio"])
        summary_done_cnt = sum(1 for r in table_rows if r["_has_summary"])
        st.markdown(
            f'<div class="status-strip">'
            f'<span class="status-strip-item"><span class="status-strip-label">全エピソード:</span> <span class="status-strip-value">{total_eps} 件</span></span>'
            f'<span class="status-strip-item"><span class="status-strip-label">音声DL済:</span> <span class="status-strip-value">{audio_done_cnt} 件</span></span>'
            f'<span class="status-strip-item"><span class="status-strip-label">要約済:</span> <span class="status-strip-value">{summary_done_cnt} 件</span></span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # エピソード一覧表 (st.data_editor)
        edited_df = st.data_editor(
            df_episodes[["選択", "No", "公開日", "タイトル", "再生時間", "音声データ", "要約データ", "_idx"]],
            hide_index=True,
            disabled=["No", "公開日", "タイトル", "再生時間", "音声データ", "要約データ"],
            column_config={
                "選択": st.column_config.CheckboxColumn("選択", default=False, width="small"),
                "No": st.column_config.NumberColumn("No", width="small"),
                "公開日": st.column_config.TextColumn("公開日", width="small"),
                "タイトル": st.column_config.TextColumn("タイトル", width="large"),
                "再生時間": st.column_config.TextColumn("時間", width="small"),
                "音声データ": st.column_config.TextColumn("音声データ", width="small"),
                "要約データ": st.column_config.TextColumn("要約データ", width="small"),
                "_idx": None  # 非表示
            },
            use_container_width=True,
            key=f"ep_editor_{podcast_key}_{st.session_state[editor_ver_key]}"
        )

        # 現在選択されているインデックスを取得（手動編集時は入力DataFrameを書き戻さず編集状態を維持）
        selected_indices = edited_df[edited_df["選択"] == True]["_idx"].tolist()

        # 実行設定 & アクションバー
        st.markdown("---")
        st.markdown(f"#### ⚙️ 実行設定 & アクション （選択中: **{len(selected_indices)}** 件）")

        col_cfg1, col_cfg2 = st.columns([1, 1])
        with col_cfg1:
            tab1_dialogue_mode = st.radio(
                "出演者構成（話者分離設定）",
                ["👥 複数人対談（話者分離あり）", "🎙️ 単独出演（話者分離なし）"],
                index=1 if current_podcast_is_monologue else 0,
                horizontal=True,
                key=f"tab1_dialogue_mode_{podcast_key}",
                help="選択したエピソード群の出演者構成を指定します（初期値: この番組の標準設定）。個別回に合わせて変更可能です。"
            )
            tab1_is_monologue = tab1_dialogue_mode.startswith("🎙️")

        with col_cfg2:
            skip_already_processed = st.checkbox("要約済みのエピソードはスキップする", value=True, key="skip_done_unified")
            force_run = st.checkbox("差分チェックを無視して強制的に再処理", value=False, key="force_run_unified")

        col_act1, col_act2 = st.columns([1, 1])
        with col_act1:
            btn_audio_only = st.button(
                "📥 選択エピソードの音声をダウンロードのみ実行",
                key=f"btn_audio_only_{podcast_key}",
                disabled=len(selected_indices) == 0,
                use_container_width=True,
                help="音声ファイル（.mp3）のみを取得・保存します。Gemini API などの要約クォータを一切消費しません。"
            )
        with col_act2:
            btn_summarize = st.button(
                "🚀 選択エピソードの要約を実行",
                key=f"btn_summarize_{podcast_key}",
                type="primary",
                disabled=len(selected_indices) == 0,
                use_container_width=True,
                help="音声取得（既存があれば再利用）➔ 文字起こし ➔ 日英要約作成を順次実行します。"
            )

        # アクション 1: 音声ダウンロードのみ
        if btn_audio_only:
            with st.status(f"選択された {len(selected_indices)} 件の音声をダウンロード中...", expanded=True) as status:
                dl_count = 0
                reuse_count = 0
                for rank, s_idx in enumerate(selected_indices, start=1):
                    ep = episodes[s_idx]
                    t_title = ep.get("title") or "Untitled Episode"
                    t_media_url = ep.get("url") or ep.get("media_url") or ""
                    t_published = ep.get("published") or ""
                    t_guid = ep.get("uuid") or ep.get("id") or ""
                    st.write(f"[{rank}/{len(selected_indices)}] `{t_title}` を取得中...")
                    try:
                        audio_path, is_downloaded = download_episode_audio(
                            ep_title=t_title,
                            ep_media_url=t_media_url,
                            podcast_name=p_title,
                            ep_published=t_published,
                            ep_guid=t_guid
                        )
                        if is_downloaded:
                            st.write(f"  ✅ ダウンロード完了: `{audio_path.name}`")
                            dl_count += 1
                        else:
                            st.write(f"  📁 既存のローカル音声ファイルを使用: `{audio_path.name}`")
                            reuse_count += 1
                    except Exception as e:
                        st.error(f"  ❌ 取得失敗: {e}")
                status.update(label=f"🎉 音声ダウンロード完了！（新規保存: {dl_count} 件, 既存利用: {reuse_count} 件）", state="complete")
                st.toast(f"📥 音声保存完了: 新規 {dl_count} 件 / 既存 {reuse_count} 件", icon="✅")
                if dl_count > 0:
                    st.rerun()

        # アクション 2: 要約実行
        if btn_summarize:
            with st.status(f"選択された {len(selected_indices)} 件の要約処理を実行中...", expanded=True) as status:
                success_count = 0
                skip_count = 0
                error_count = 0
                last_result_summary = None

                for rank, s_idx in enumerate(selected_indices, start=1):
                    ep = episodes[s_idx]
                    t_title = ep.get("title") or "Untitled Episode"
                    t_media_url = ep.get("url") or ep.get("media_url") or ""
                    t_guid = ep.get("uuid") or ep.get("id") or ep.get("url") or ""
                    t_published = ep.get("published") or ""

                    # 処理済みチェック
                    is_done = is_episode_processed(t_guid, t_title, podcast_key, p_title, t_published)
                    if is_done and skip_already_processed and not force_run:
                        st.write(f"[{rank}/{len(selected_indices)}] ⏭️ `{t_title}`: 処理済みのためスキップ")
                        skip_count += 1
                        continue

                    st.write(f"[{rank}/{len(selected_indices)}] 🚀 **`{t_title}` の処理を開始...**")
                    try:
                        transcript, ja_sum, en_sum = execute_episode_pipeline(
                            ep_title=t_title,
                            ep_guid=t_guid,
                            ep_media_url=t_media_url,
                            model_size=whisper_model,
                            llm_prov=llm_provider,
                            podcast_key=podcast_key,
                            is_latest=(s_idx == 0),
                            asr_engine="gemini" if "Gemini" in asr_engine else ("haas" if "Haas" in asr_engine else "whisper"),
                            gemini_key=gemini_key_input,
                            gemini_model=gemini_asr_model,
                            podcast_name=p_title,
                            is_monologue=tab1_is_monologue,
                            ep_published=t_published,
                            podcast_language=current_podcast_language
                        )
                        success_count += 1
                        safe_title = sanitize_filename(t_title)
                        ymd = format_date_ymd(t_published)
                        output_base = f"{ymd}_{safe_title}" if ymd else f"{t_guid}_{safe_title}"
                        last_result_summary = {
                            "title": t_title,
                            "ja": ja_sum,
                            "en": en_sum,
                            "transcript": transcript,
                            "base_name": output_base,
                            "podcast_name": p_title
                        }
                    except Exception as e:
                        st.session_state["pipeline_errors"].append({
                            "title": t_title,
                            "message": str(e),
                            "traceback": traceback.format_exc(),
                        })
                        error_count += 1
                        st.error(f"❌ エピソード「{t_title}」の処理中にエラーが発生しました: {e}")

                status_state = "error" if (error_count > 0 and success_count == 0) else "complete"
                status.update(label=f"🎉 要約処理完了！（成功: {success_count} 件, スキップ: {skip_count} 件, エラー: {error_count} 件）", state=status_state)
                if last_result_summary:
                    st.session_state["last_result"] = last_result_summary
                if success_count > 0:
                    st.balloons()
                    st.rerun()

        # 直前の要約結果表示（単一エピソード処理後または選択時）
        result_data = st.session_state.get("last_result")
        if result_data:
            st.markdown("---")
            st.subheader(f"📄 処理結果: {normalize_text(result_data['title'], single_line=True)}")

            res_tab1, res_tab2, res_tab3, res_tab4 = st.tabs(["🇯🇵 日本語要約", "🇬🇧 英語要約", "📝 全文文字起こし", "🎧 音声 (MP3)"])
            with res_tab1:
                st.download_button(
                    "📥 日本語要約 (.md) をダウンロード",
                    data=result_data["ja"],
                    file_name=f"{result_data['base_name']}.summary.ja.md",
                    mime="text/markdown",
                    key="res_dl_ja"
                )
                st.markdown(result_data["ja"])

            with res_tab2:
                if result_data.get("en"):
                    st.download_button(
                        "📥 英語要約 (.md) をダウンロード",
                        data=result_data["en"],
                        file_name=f"{result_data['base_name']}.summary.en.md",
                        mime="text/markdown",
                        key="res_dl_en"
                    )
                    st.markdown(result_data["en"])
                else:
                    st.info("💡 日本語ポッドキャストのため、英語サマリの作成はスキップされました（日本語要約のみ生成）。")

            with res_tab3:
                st.download_button(
                    "📥 文字起こしテキスト (.txt) をダウンロード",
                    data=result_data["transcript"],
                    file_name=f"{result_data['base_name']}.txt",
                    mime="text/plain",
                    key="res_dl_txt"
                )
                st.text_area("文字起こし本文", value=result_data["transcript"], height=400, key="res_transcript_area")

            with res_tab4:
                p_name = result_data.get("podcast_name", "")
                af = find_output_file(result_data["base_name"], ".mp3", p_name)
                if af and af.exists():
                    st.audio(str(af))
                    size_mb = af.stat().st_size / (1024 * 1024)
                    st.caption(f"ローカル保存先: `{af}` ({size_mb:.1f} MB)")
                    if st.checkbox("📥 MP3 ダウンロード用にファイルを読み込む", value=False, key=f"res_mp3_load_{af.name}"):
                        st.download_button(
                            "📥 音声ファイル (.mp3) をダウンロード",
                            data=af.read_bytes(),
                            file_name=af.name,
                            mime="audio/mpeg",
                            key="res_dl_mp3",
                        )
                else:
                    st.caption("ローカル音声ファイルがありません")

# ==========================================
# タブ 2: 📄 テキストファイル要約
# ==========================================
with tab2:
    st.subheader("既存の文字起こしテキストから要約")
    uploaded_file = st.file_uploader("文字起こしテキストファイル (.txt) をアップロード", type=["txt"])
    text_direct = st.text_area("またはテキストを直接貼り付け", height=200)

    if st.button("📝 テキストを要約", key="txt_btn", type="primary"):
        target_text = ""
        base_name = "custom_transcript"
        if uploaded_file:
            target_text = uploaded_file.read().decode("utf-8", errors="ignore")
            base_name = Path(uploaded_file.name).stem
        elif text_direct.strip():
            target_text = text_direct.strip()

        if not target_text:
            st.warning("テキストファイルまたはテキスト本文を入力してください。")
        else:
            with st.spinner("要約を生成中..."):
                ja_sum = generate_japanese_summary(target_text, "en", llm_provider=llm_provider)
                en_sum = generate_english_summary(target_text, "en", llm_provider=llm_provider)

                text_summary_dir = get_podcast_output_dir("テキスト要約")
                (text_summary_dir / f"{base_name}.summary.ja.md").write_text(ja_sum, encoding="utf-8")
                (text_summary_dir / f"{base_name}.summary.en.md").write_text(en_sum, encoding="utf-8")

                st.success("✅ 要約が生成されました！")
                col_ja, col_en = st.columns(2)
                with col_ja:
                    st.markdown("### 🇯🇵 日本語要約")
                    st.markdown(ja_sum)
                with col_en:
                    st.markdown("### 🇬🇧 英語要約")
                    st.markdown(en_sum)


# ==========================================
# タブ 3: 📚 要約アーカイブ閲覧
# ==========================================
with tab3:
    st.subheader("📚 保存済みアーカイブ")
    all_files = [f for f in OUTPUT_DIR.rglob("*") if f.is_file()]

    if not all_files:
        st.info("まだ Output フォルダに出力ファイルがありません。")
    else:
        grouped_records = {}
        for f in all_files:
            name = f.name
            rel_dir = f.parent.relative_to(OUTPUT_DIR)
            category = str(rel_dir).replace("\\", "/") if str(rel_dir) != "." else "（未分類）"

            parsed = _split_output_suffix(name)
            if not parsed:
                continue
            base, _ = parsed
            canon_base = canonical_filename_key(base)
            rec = grouped_records.setdefault((category, canon_base), {})
            rec.setdefault("display_base", normalize_text(base, single_line=True))

            if name.endswith(".summary.ja.md"):
                rec["ja"] = f
            elif name.endswith(".summary.ja.txt"):
                rec.setdefault("ja", f)
            elif name.endswith(".summary.en.md"):
                rec["en"] = f
            elif name.endswith(".summary.en.txt"):
                rec.setdefault("en", f)
            elif name.endswith(".txt"):
                rec["txt"] = f
            elif name.endswith(".mp3"):
                rec["mp3"] = f

        # ポッドキャスト番組一覧で絞り込み
        all_categories = sorted(list({k[0] for k in grouped_records.keys()}))
        filter_options = ["すべて表示"] + all_categories
        col_cat_filter, col_srch = st.columns([1, 2])
        with col_cat_filter:
            selected_cat = st.selectbox("🎙️ ポッドキャストで絞り込み", filter_options, index=0)

        # 候補一覧の生成
        items = []
        for (cat, canon_base), rec in grouped_records.items():
            if selected_cat != "すべて表示" and cat != selected_cat:
                continue
            display_base = rec.get("display_base") or canon_base
            display_label = f"[{cat}] {display_base}" if selected_cat == "すべて表示" else display_base
            items.append((display_label, cat, display_base, rec))

        items.sort(key=lambda x: x[0], reverse=True)

        with col_srch:
            search_query = st.text_input("🔍 アーカイブを検索（タイトルやGUID、キーワード）", "")
        if search_query.strip():
            q_norm = normalize_text(search_query, single_line=True).lower()
            items = [it for it in items if q_norm in normalize_text(it[0], single_line=True).lower()]

        if not items:
            st.info("検索条件に一致するアーカイブが見つかりませんでした。")
        else:
            choice_labels = [it[0] for it in items]
            selected_choice = st.selectbox("表示するアーカイブを選択", choice_labels)
            matched_item = next((it for it in items if it[0] == selected_choice), None)

            if matched_item:
                display_label, cat, selected_base, rec = matched_item
                st.markdown(f"#### 📂 {selected_base}  `({cat})`")

                arc_tab1, arc_tab2, arc_tab3, arc_tab4 = st.tabs(["🇯🇵 日本語要約", "🇬🇧 英語要約", "📝 文字起こし全文", "🎧 音声 (MP3)"])
                with arc_tab1:
                    if "ja" in rec:
                        ja_c = rec["ja"].read_text(encoding="utf-8", errors="ignore")
                        st.download_button("📥 日本語要約 (.md) をダウンロード", ja_c, file_name=rec["ja"].name, mime="text/markdown", key="arc_dl_ja")
                        st.markdown(ja_c)
                    else:
                        st.caption("日本語要約ファイルがありません")

                with arc_tab2:
                    if "en" in rec:
                        en_c = rec["en"].read_text(encoding="utf-8", errors="ignore")
                        st.download_button("📥 英語要約 (.md) をダウンロード", en_c, file_name=rec["en"].name, mime="text/markdown", key="arc_dl_en")
                        st.markdown(en_c)
                    else:
                        st.caption("英語要約ファイルがありません")

                with arc_tab3:
                    if "txt" in rec:
                        txt_c = rec["txt"].read_text(encoding="utf-8", errors="ignore")
                        st.download_button("📥 文字起こしテキストをダウンロード", txt_c, file_name=rec["txt"].name, mime="text/plain", key="arc_dl_txt")
                        st.text_area("全文テキスト", txt_c, height=450, key="arc_transcript_area")
                    else:
                        st.caption("文字起こしファイルがありません")

                with arc_tab4:
                    if "mp3" in rec:
                        mp3_f = rec["mp3"]
                        st.audio(str(mp3_f))
                        size_mb = mp3_f.stat().st_size / (1024 * 1024)
                        st.caption(f"ローカル保存先: `{mp3_f}` ({size_mb:.1f} MB)")
                        if st.checkbox("📥 MP3 ダウンロード用にファイルを読み込む", value=False, key=f"arc_mp3_load_{mp3_f.name}"):
                            st.download_button(
                                "📥 音声ファイル (.mp3) をダウンロード",
                                data=mp3_f.read_bytes(),
                                file_name=mp3_f.name,
                                mime="audio/mpeg",
                                key="arc_dl_mp3",
                            )
                    else:
                        st.caption("ローカル音声ファイルがありません")

