# -*- coding: utf-8 -*-
"""
Source/output_store.py - 出力ディレクトリ解決・ファイル命名・ローカル実態インデックス・Unicode正規化照合
"""

import datetime
import re
from pathlib import Path

from download_and_summarize_podcast import normalize_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "Output"


def sanitize_filename(name: str) -> str:
    """ファイル名に使用できない文字を除去し空白をアンダースコアへ正規化"""
    name = re.sub(r'[\\/*?:"<>|]', "", name)
    name = re.sub(r"\s+", "_", name)
    return name.strip("_")


def format_duration(seconds: int | float | None, allow_zero: bool = False) -> str:
    """秒数を日本語の長さ表記（H時間MM分SS秒 / M分SS秒）へ変換"""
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
        m = re.search(r"(\d{4})[-/]?(\d{2})[-/]?(\d{2})", iso_str)
        if m:
            return f"{m.group(1)}{m.group(2)}{m.group(3)}"
        return ""


def format_date(iso_str: str) -> str:
    """ISO 形式の日時文字列をローカル表示用（YYYY年MM月DD日 HH:MM）へ変換"""
    if not iso_str:
        return "不明"
    try:
        dt = datetime.datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        local_dt = dt.astimezone()
        return local_dt.strftime("%Y年%m月%d日 %H:%M")
    except Exception:
        return iso_str


def get_podcast_output_dir(podcast_name: str | None = None, output_root: Path | None = None) -> Path:
    """
    ポッドキャスト番組名に基づく保存先ディレクトリを返却（存在しない場合は自動作成）。
    既存のサブフォルダ（例: 'まぼろし会議', 'Howard Marks', 'Behind the Markets'）との柔軟な一致を優先。
    """
    root = output_root if output_root is not None else OUTPUT_DIR
    root.mkdir(parents=True, exist_ok=True)

    if not podcast_name or not podcast_name.strip():
        folder = root / "default"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    name = podcast_name.strip()
    safe_name = sanitize_filename(name)

    # 1. 完全一致する既存サブフォルダがあり、かつ中身がある場合は再利用
    direct_match = root / safe_name
    if direct_match.exists() and direct_match.is_dir() and any(direct_match.iterdir()):
        return direct_match

    # 2. 既存サブフォルダの部分一致探索（ファイルが存在するフォルダを優先）
    matching_dirs = []
    for d in root.iterdir():
        if d.is_dir():
            d_name = d.name.lower()
            if d_name and (d_name in name.lower() or name.lower() in d_name):
                has_files = any(d.iterdir())
                matching_dirs.append((has_files, d))

    if matching_dirs:
        matching_dirs.sort(key=lambda x: (not x[0], len(x[1].name)))
        return matching_dirs[0][1]

    # 3. なければ safe_name で新規作成
    folder = root / safe_name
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
    正規化ベース名および正規化タイトル部による照合インデックスを構築する。
    優先順位:
      1. 対象番組フォルダ内の正規化ベース名一致 (local_exact)
      2. Output/ 全体の正規化ベース名一致 (global_exact)
      3. 対象番組フォルダ内の正規化タイトル一致 (local_title)
      4. Output/ 全体の正規化タイトル一致 (global_title)
    ※ .summary.* は .md を .txt より優先。0 バイトファイルは未済扱いとして除外。
    """
    root = output_root if output_root is not None else OUTPUT_DIR
    preferred_dir: Path | None = None
    if podcast_name:
        if output_root is None:
            preferred_dir = get_podcast_output_dir(podcast_name, output_root=root)
        else:
            direct = root / sanitize_filename(podcast_name.strip())
            if direct.exists() and direct.is_dir():
                preferred_dir = direct
            elif root.exists():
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


def find_output_file(
    output_base: str,
    suffix: str,
    podcast_name: str | None = None,
    output_root: Path | None = None,
) -> Path | None:
    """
    指定エピソードのファイルを探索して Path を返却。
    1. 対象フォルダ・ルートでの直接完全一致（0 バイト除外）
    2. Unicode NFKC 正規化・NFD/NFC 差異・全角記号・プレフィックス違いを吸収したローカル実態照合
    ※ .summary.* の場合は .md と .txt の相互フォールバック探索を透過的に実施
    """
    root = output_root if output_root is not None else OUTPUT_DIR
    suffixes_to_try = [suffix]
    if suffix.endswith(".md"):
        suffixes_to_try.append(suffix[:-3] + ".txt")
    elif suffix.endswith(".txt"):
        suffixes_to_try.insert(0, suffix[:-4] + ".md")

    dirs_to_check = []
    if podcast_name:
        dirs_to_check.append(get_podcast_output_dir(podcast_name, output_root=root))
    dirs_to_check.append(root)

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
        local_idx = build_local_output_index(podcast_name, output_root=root)
        return lookup_local_output_file(local_idx, output_base, suffix)

    # 3. 未知の拡張子向けフォールバック探索
    if not root.exists():
        return None
    for sfx in suffixes_to_try:
        filename = f"{output_base}{sfx}"
        matched = [f for f in root.rglob(filename) if f.is_file()]
        if matched:
            return matched[0]
        for d in dirs_to_check:
            matched_wild = [f for f in d.glob(f"*_{filename}") if f.is_file()]
            if matched_wild:
                return matched_wild[0]
        matched_wild_all = [f for f in root.rglob(f"*_{filename}") if f.is_file()]
        if matched_wild_all:
            return matched_wild_all[0]

    return None
