# -*- coding: utf-8 -*-
"""
Source/media_utils.py - テキスト正規化・ボイラープレート除去・HTTP/MP3取得・FFmpeg/Whisper
"""

import gzip
import html
import json
import os
import re
import shutil
import subprocess
import sys
import unicodedata
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"


def normalize_text(text: str, single_line: bool = False) -> str:
    """NFKC正規化（康煕部首・互換漢字の標準化）および不可分空白(\xa0)等のクレンジング"""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\xa0", " ").replace("\u200b", "")
    if single_line:
        return re.sub(r"\s+", " ", normalized).strip()
    lines = [
        re.sub(r"[ \t\u3000]+", " ", line).strip()
        for line in normalized.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ]
    result = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", result)


def remove_boilerplate(text: str) -> str:
    """TED 等に由来する定型ボイラープレート文言を除去"""
    if not text:
        return text

    content = text

    # Prefer the actual TED Talk segment if present.
    start_match = re.search(r'(?i)and now our ted talk of the day[\.\!\?]*', content)
    if start_match:
        content = content[start_match.end():]

    end_match = re.search(
        r'(?i)(thank you[\.\!\?]*\s*that was .*|if you\'re curious about ted\'s curation.*|and that\'s it for today[\.\!\?]*)',
        content,
    )
    if end_match:
        content = content[:end_match.start()]

    # Remove promotional or fixed branding phrases inside the talk text.
    patterns = [
        r'(?i)ted(?: talks daily)?\s*(is|は) .*podcast',
        r'(?i)this episode was .*fact[- ]checked',
        r'(?i)produced and edited',
        r'(?i)produced.*edited',
        r'(?i)ted research team',
        r'(?i)curation guidelines',
        r'(?i)ted\.com.*curation',
        r'(?i)thank you\.?$',
        r'(?i)if you\'re curious about.*',
        r'(?i)and that\'s it for today\.?',
    ]
    for pattern in patterns:
        content = re.sub(pattern, "", content, flags=re.IGNORECASE)

    return content.strip()


def fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def extract_download_url(page_html: str) -> str | None:
    page_html = html.unescape(page_html)
    patterns = [
        r'https://feeds\.soundcloud\.com/stream/[^"\'\s<>]+\.mp3[^"\'\s<>]*',
        r'https://[^"\'\s<>]+/stream/[^"\'\s<>]+\.mp3[^"\'\s<>]*',
        r'href=["\']([^"\']+)["\']',
    ]

    for pattern in patterns:
        matches = re.findall(pattern, page_html, re.IGNORECASE)
        if not matches:
            continue
        if pattern.startswith("href"):
            for href in matches:
                href = html.unescape(href)
                if ".mp3" in href.lower() or "stream" in href.lower():
                    if href.startswith("http"):
                        return href
        else:
            for candidate in matches:
                candidate = html.unescape(candidate)
                if candidate.lower().endswith(".mp3") or ".mp3" in candidate.lower():
                    return candidate

    for match in re.finditer(r'Download file', page_html, re.IGNORECASE):
        start = max(0, match.start() - 300)
        end = min(len(page_html), match.end() + 600)
        snippet = page_html[start:end]
        hrefs = re.findall(r'href=["\']([^"\']+)["\']', snippet, re.IGNORECASE)
        for href in hrefs:
            if href.startswith("http") and (href.lower().endswith(".mp3") or ".mp3" in href.lower()):
                return href

    return None


def choose_output_name(url: str, download_url: str | None, explicit: str | None) -> str:
    if explicit:
        return explicit
    if download_url:
        parsed = urlparse(download_url)
        base = os.path.basename(parsed.path)
        if base:
            return base
    parsed = urlparse(url)
    path_parts = [part for part in parsed.path.split("/") if part]
    if path_parts:
        return f"{path_parts[-1]}.mp3"
    return "downloaded_audio.mp3"


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_output_base(output_arg: str | None, default_base: str) -> tuple[Path, str]:
    output_dir = get_project_root() / "Output"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir, default_base


def download_file(url: str, output_path: Path) -> Path:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp, open(output_path, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    return output_path


def find_ffmpeg() -> str | None:
    for exe in ["ffmpeg", "ffmpeg.exe"]:
        path = shutil.which(exe)
        if path:
            return path

    home = Path.home()
    extra_search_dirs = [
        home / "OneDrive" / "dev" / "ffmpeg",
        Path(r"C:\Users\m03k0\OneDrive\dev\ffmpeg"),
    ]

    start_dir = Path(__file__).resolve().parent
    search_roots = [start_dir, *start_dir.parents, *extra_search_dirs]

    for current in search_roots:
        if not current.exists():
            continue
        candidates = [
            current / "ffmpeg.exe",
            current / "bin" / "ffmpeg.exe",
            current / "ffmpeg-master-latest-win64-gpl-shared" / "bin" / "ffmpeg.exe",
            current / "ffmpeg" / "ffmpeg-master-latest-win64-gpl-shared" / "bin" / "ffmpeg.exe",
        ]
        for candidate in candidates:
            if candidate.exists():
                return str(candidate)

    return None


def install_package(package: str) -> None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])


def load_whisper_model(model_name: str):
    try:
        import whisper
    except ImportError:
        print("Installing openai-whisper...")
        install_package("openai-whisper")
        import whisper

    return whisper.load_model(model_name)


def transcribe_audio(model, mp3_path: Path, language: str) -> tuple[str, list[dict]]:
    print(f"Transcribing: {mp3_path}")
    if language and language.lower() != "auto":
        result = model.transcribe(str(mp3_path), language=language, fp16=False)
    else:
        result = model.transcribe(str(mp3_path), fp16=False)
    text = result.get("text", "").strip()
    segments = result.get("segments", [])
    return text, segments


def fetch_episodes_from_podcast_url(url: str, count: int = 10) -> list[dict]:
    """
    ポッドキャストの URL から最新 N 件のエピソード情報を取得
    戻り値: [{'title': ..., 'media_url': ..., 'uuid': ...}, ...]
    """
    uuid_match = re.search(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', url, re.I)
    if uuid_match:
        podcast_uuid = uuid_match.group(0)
        cache_api = f"https://cache.pocketcasts.com/podcast/full/{podcast_uuid}"
        try:
            req = urllib.request.Request(cache_api, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                content = resp.read()
            try:
                data_str = gzip.decompress(content).decode("utf-8")
            except Exception:
                data_str = content.decode("utf-8", errors="ignore")

            data = json.loads(data_str)
            raw_episodes = data.get("podcast", {}).get("episodes", [])
            results = []
            for ep in raw_episodes[:count]:
                results.append({
                    "title": normalize_text(ep.get("title") or "Untitled Episode", single_line=True),
                    "media_url": ep.get("url") or "",
                    "uuid": ep.get("uuid") or ep.get("id") or "",
                    "published": ep.get("published") or "",
                })
            if results:
                return results
        except Exception as e:
            print(f"Pocket Casts API fetch failed: {e}", file=sys.stderr)

    page_html = fetch_text(url)
    download_url = extract_download_url(page_html)
    if download_url:
        return [{
            "title": normalize_text(choose_output_name(url, download_url, None), single_line=True),
            "media_url": download_url,
            "uuid": "",
            "published": "",
        }]
    return []
