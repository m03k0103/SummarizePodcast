# -*- coding: utf-8 -*-
"""
Source/summarizer.py - 機械翻訳・TextRank 抽出型要約・日英要約生成
"""

import json
import re
import sys
import urllib.request
from urllib.parse import quote_plus

from llm_clients import summarize_with_llm
from media_utils import USER_AGENT, normalize_text, remove_boilerplate

STOPWORDS = {
    'the', 'and', 'of', 'to', 'a', 'in', 'that', 'it', 'is', 'was', 'for', 'on', 'with',
    'as', 'are', 'this', 'but', 'be', 'at', 'by', 'or', 'an', 'from', 'they', 'not',
    'have', 'which', 'we', 'you', 'their', 'has', 'more', 'who', 'when', 'your',
    'will', 'what', 'about', 'could', 'than', 'should', 'been', 'also', 'one', 'all',
}

__all__ = [
    "STOPWORDS",
    "build_sentence_vector",
    "detect_language_from_text",
    "generate_english_summary",
    "generate_japanese_summary",
    "is_mostly_english",
    "remove_boilerplate",
    "sentence_similarity",
    "sentence_tokens",
    "split_sentences",
    "summarize_text",
    "tokenize",
    "translate_text",
    "translate_text_in_chunks",
    "translate_text_via_google_api",
    "translate_text_via_libretranslate",
    "translate_text_via_mymemory",
]


def translate_text_via_google_api(text: str, source_language: str = "en", target_language: str = "ja") -> str:
    if not text.strip():
        return text

    translated_parts: list[str] = []
    max_chunk = 2000
    position = 0

    while position < len(text):
        chunk = text[position:position + max_chunk]
        position += max_chunk
        url = (
            "https://translate.googleapis.com/translate_a/single?client=gtx"
            f"&sl={source_language}&tl={target_language}&dt=t&q={quote_plus(chunk)}"
        )
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Referer": "https://translate.google.com/",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read().decode("utf-8")
                parsed = json.loads(raw)
                translated = "".join([part[0] for part in parsed[0] if part])
                translated_parts.append(translated)
        except Exception as exc:
            print(f"Translation failed: {exc}", file=sys.stderr)
            return ""

    return "".join(translated_parts)


def translate_text_via_mymemory(text: str, source_language: str = "en", target_language: str = "ja") -> str:
    if not text.strip():
        return ""
    try:
        url = (
            "https://api.mymemory.translated.net/get?"
            f"q={quote_plus(text)}&langpair={source_language}|{target_language}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            return parsed.get("responseData", {}).get("translatedText", "") or ""
    except Exception as exc:
        print(f"MyMemory translation failed: {exc}", file=sys.stderr)
        return ""


def translate_text_via_libretranslate(text: str, source_language: str = "en", target_language: str = "ja") -> str:
    if not text.strip():
        return ""
    try:
        url = "https://libretranslate.de/translate"
        payload = json.dumps({
            "q": text,
            "source": source_language,
            "target": target_language,
            "format": "text",
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            return parsed.get("translatedText", "") or ""
    except Exception as exc:
        print(f"LibreTranslate failed: {exc}", file=sys.stderr)
        return ""


def translate_text(text: str, source_language: str = "en", target_language: str = "ja") -> str:
    """Try Google translate endpoint first, then LibreTranslate, then MyMemory."""
    translated = translate_text_via_google_api(text, source_language=source_language, target_language=target_language)
    if translated and translated.strip():
        return translated
    translated = translate_text_via_libretranslate(text, source_language=source_language, target_language=target_language)
    if translated and translated.strip():
        return translated
    return translate_text_via_mymemory(text, source_language=source_language, target_language=target_language)


def translate_text_in_chunks(text: str, source_language: str = "en", target_language: str = "ja", max_chunk: int = 800) -> str:
    """Translate text by splitting into smaller pieces (sentences) to avoid URI-too-long errors."""
    if not text.strip():
        return ""

    parts = re.split(r'(?<=[。！？!?\.\!\?])\s+', text)
    if not parts:
        parts = [text]

    translated_parts: list[str] = []
    buffer = ""
    for part in parts:
        if len(buffer) + len(part) + 1 <= max_chunk:
            buffer = (buffer + " " + part).strip() if buffer else part
            continue

        t = translate_text(buffer, source_language=source_language, target_language=target_language)
        if t and t.strip():
            translated_parts.append(t)
        else:
            for sent in re.split(r'(?<=[。！？!?\.\!\?])\s+', buffer):
                tt = translate_text(sent, source_language=source_language, target_language=target_language)
                translated_parts.append(tt if tt and tt.strip() else sent)

        buffer = part

    if buffer:
        t = translate_text(buffer, source_language=source_language, target_language=target_language)
        if t and t.strip():
            translated_parts.append(t)
        else:
            for sent in re.split(r'(?<=[。！？!?\.\!\?])\s+', buffer):
                tt = translate_text(sent, source_language=source_language, target_language=target_language)
                translated_parts.append(tt if tt and tt.strip() else sent)

    return "\n".join(part for part in translated_parts if part)


def generate_english_summary(
    text: str,
    language: str,
    max_sentences: int = 3,
    ratio: float = 0.25,
    llm_provider: str = "auto",
    gemini_key: str | None = None,
    openai_key: str | None = None,
    llm_model: str | None = None,
    openai_base_url: str | None = None,
    ollama_base_url: str | None = None,
) -> str:
    if not text.strip():
        return ""

    llm_res = summarize_with_llm(
        text=text,
        target_language="en",
        provider=llm_provider,
        gemini_key=gemini_key,
        openai_key=openai_key,
        model=llm_model,
        openai_base_url=openai_base_url,
        ollama_base_url=ollama_base_url,
    )
    if llm_res and llm_res.strip():
        return normalize_text(llm_res)

    cleaned_text = remove_boilerplate(text)
    if not cleaned_text.strip():
        return ""

    source_language = language
    if source_language.lower().startswith("en"):
        summary = summarize_text(cleaned_text, max_sentences=max_sentences, ratio=ratio)
        if not summary.strip():
            summary = summarize_text(cleaned_text, max_sentences=max_sentences, ratio=0.5)
        return normalize_text(summary)

    english_text = translate_text(cleaned_text, source_language=source_language, target_language="en")
    if english_text.strip():
        summary = summarize_text(english_text, max_sentences=max_sentences, ratio=ratio)
        if not summary.strip():
            summary = summarize_text(english_text, max_sentences=max_sentences, ratio=0.5)
        return normalize_text(summary)

    source_summary = summarize_text(cleaned_text, max_sentences=max_sentences, ratio=ratio)
    if not source_summary.strip():
        source_summary = summarize_text(cleaned_text, max_sentences=max_sentences, ratio=0.5)

    translated_summary = translate_text(source_summary, source_language=source_language, target_language="en")
    if not translated_summary.strip():
        translated_summary = translate_text_in_chunks(source_summary, source_language=source_language, target_language="en")
    if translated_summary.strip():
        return normalize_text(translated_summary)

    return normalize_text(source_summary)


def generate_japanese_summary(
    text: str,
    language: str,
    max_sentences: int = 3,
    ratio: float = 0.25,
    llm_provider: str = "auto",
    gemini_key: str | None = None,
    openai_key: str | None = None,
    llm_model: str | None = None,
    openai_base_url: str | None = None,
    ollama_base_url: str | None = None,
) -> str:
    if not text.strip():
        return ""

    llm_res = summarize_with_llm(
        text=text,
        target_language="ja",
        provider=llm_provider,
        gemini_key=gemini_key,
        openai_key=openai_key,
        model=llm_model,
        openai_base_url=openai_base_url,
        ollama_base_url=ollama_base_url,
    )
    if llm_res and llm_res.strip():
        return normalize_text(llm_res)

    cleaned_text = remove_boilerplate(text)
    if not cleaned_text.strip():
        return ""

    source_language = language
    if source_language.lower().startswith("ja"):
        japanese_text = cleaned_text
        summary = summarize_text(japanese_text, max_sentences=max_sentences, ratio=ratio)
        if not summary.strip():
            summary = summarize_text(japanese_text, max_sentences=max_sentences, ratio=0.5)
        return normalize_text(summary)

    english_summary = generate_english_summary(text, language, max_sentences=max_sentences, ratio=ratio, llm_provider="textrank")
    if english_summary.strip():
        translated_summary = translate_text(english_summary, source_language="en", target_language="ja")
        if not translated_summary.strip():
            translated_summary = translate_text_in_chunks(english_summary, source_language="en", target_language="ja")
        if translated_summary.strip():
            return normalize_text(translated_summary)

    japanese_text = translate_text(cleaned_text, source_language=source_language, target_language="ja")
    summary = summarize_text(japanese_text, max_sentences=max_sentences, ratio=ratio)
    if not summary.strip():
        summary = summarize_text(japanese_text, max_sentences=max_sentences, ratio=0.5)
    return normalize_text(summary)


def tokenize(text: str) -> list[str]:
    return re.findall(r'[一-龥ぁ-んァ-ン]+|[A-Za-z0-9\']+', text)


def split_sentences(text: str) -> list[str]:
    if not text:
        return []
    sentences = re.split(r'(?<=[。！？!?\.\!\?])\s*', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if len(sentences) == 0:
        return [text.strip()]

    if len(sentences) == 1 and len(sentences[0]) > 300:
        s = sentences[0]
        chunks: list[str] = []
        start = 0
        maxlen = 200
        while start < len(s):
            end = min(len(s), start + maxlen)
            segment = s[start:end]
            last_punct = -1
            for p in ('。', '！', '？', '.', '!', '?'):
                i = segment.rfind(p)
                if i > last_punct:
                    last_punct = i
            if last_punct != -1:
                cut = start + last_punct + 1
            else:
                space_idx = segment.rfind(' ')
                if space_idx != -1:
                    cut = start + space_idx + 1
                else:
                    cut = end
            chunks.append(s[start:cut].strip())
            start = cut
        return [c for c in chunks if c]

    return sentences


def detect_language_from_text(text: str) -> str:
    if re.search(r'[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]', text):
        return "ja"
    if re.search(r'[A-Za-z]', text):
        return "en"
    return "en"


def sentence_tokens(sentence: str) -> list[str]:
    tokens = [token.lower() for token in tokenize(sentence)]
    return [token for token in tokens if len(token) > 1 and token not in STOPWORDS]


def is_mostly_english(text: str) -> bool:
    if not text:
        return True
    eng = len(re.findall(r'[A-Za-z]', text))
    noneng = len(re.findall(r'[一-龥ぁ-んァ-ン]', text))
    return eng >= max(1, noneng)


def build_sentence_vector(tokens: list[str]) -> dict[str, float]:
    freq: dict[str, float] = {}
    for token in tokens:
        freq[token] = freq.get(token, 0.0) + 1.0
    return freq


def sentence_similarity(vec1: dict[str, float], vec2: dict[str, float]) -> float:
    if not vec1 or not vec2:
        return 0.0
    dot = sum(vec1[token] * vec2.get(token, 0.0) for token in vec1)
    norm1 = sum(value * value for value in vec1.values()) ** 0.5
    norm2 = sum(value * value for value in vec2.values()) ** 0.5
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return dot / (norm1 * norm2)


def summarize_text(text: str, max_sentences: int = 0, ratio: float = 0.25) -> str:
    sentences = split_sentences(text)
    if not sentences:
        return ""

    if max_sentences > 0 and len(sentences) <= max_sentences:
        return "\n".join(sentences)

    target_chars = max(100, int(len(text) * ratio))
    if target_chars > len(text):
        target_chars = len(text)

    vectors = [build_sentence_vector(sentence_tokens(sentence)) for sentence in sentences]
    n = len(sentences)
    similarity_matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            sim = sentence_similarity(vectors[i], vectors[j])
            similarity_matrix[i][j] = sim
            similarity_matrix[j][i] = sim

    pagerank = [1.0] * n
    d = 0.85
    for _ in range(30):
        new_scores = [0.0] * n
        for i in range(n):
            for j in range(n):
                if similarity_matrix[j][i] > 0:
                    denom = sum(similarity_matrix[j])
                    if denom > 0:
                        new_scores[i] += pagerank[j] * (similarity_matrix[j][i] / denom)
        for i in range(n):
            pagerank[i] = (1 - d) + d * new_scores[i]

    ranked = sorted(((score, idx) for idx, score in enumerate(pagerank)), reverse=True)
    selected_idx = []
    total_chars = 0
    for _, idx in ranked:
        if idx in selected_idx:
            continue
        selected_idx.append(idx)
        total_chars += len(sentences[idx])
        if total_chars >= target_chars:
            break
        if max_sentences > 0 and len(selected_idx) >= max_sentences:
            break

    if not selected_idx:
        selected_idx = [ranked[0][1]]

    selected = sorted(selected_idx)
    return "\n".join(sentences[idx] for idx in selected)
