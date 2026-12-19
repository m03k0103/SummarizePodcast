# -*- coding: utf-8 -*-
"""
Source/llm_clients.py - LLM API クライアント（Gemini / OpenAI / Ollama）および要約プロバイダルーティング
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request

from media_utils import remove_boilerplate


def call_gemini_api(prompt: str, api_key: str, model: str = "gemini-3.8-flash") -> str:
    model_path = model if model.startswith("models/") else f"models/{model}"
    url = f"https://generativelanguage.googleapis.com/v1beta/{model_path}:generateContent"
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "safetySettings": [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_CIVIC_INTEGRITY", "threshold": "BLOCK_NONE"},
        ],
    }).encode("utf-8")

    max_retries = 3
    backoff = 3
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    text_chunks = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text") and not p.get("thought")]
                    if not text_chunks:
                        text_chunks = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]
                    res = "".join(text_chunks).strip()
                    if res:
                        return res
                return ""
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503) and attempt < max_retries - 1:
                print(
                    f"Rate limit / busy status ({exc.code}) for {model_path}. Retrying in {backoff} seconds... (attempt {attempt + 1}/{max_retries})",
                    file=sys.stderr,
                )
                time.sleep(backoff)
                backoff *= 2
            else:
                print(f"Gemini API call failed ({model_path}): {exc}", file=sys.stderr)
                break
        except Exception as exc:
            print(f"Gemini API call failed ({model_path}): {exc}", file=sys.stderr)
            break
    return ""


def call_openai_api(prompt: str, api_key: str, model: str = "gpt-4o-mini", base_url: str = "https://api.openai.com/v1") -> str:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant that summarizes podcasts accurately and clearly."},
            {"role": "user", "content": prompt},
        ],
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=payload, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices", [])
            if choices:
                return choices[0].get("message", {}).get("content", "").strip()
    except Exception as exc:
        print(f"OpenAI API call failed: {exc}", file=sys.stderr)
    return ""


def call_ollama_api(prompt: str, model: str = "llama3", base_url: str = "http://localhost:11434") -> str:
    url = f"{base_url.rstrip('/')}/api/generate"
    payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("response", "").strip()
    except Exception as exc:
        print(f"Ollama API call failed: {exc}", file=sys.stderr)
    return ""


def summarize_with_llm(
    text: str,
    target_language: str,
    provider: str = "auto",
    gemini_key: str | None = None,
    openai_key: str | None = None,
    model: str | None = None,
    openai_base_url: str | None = None,
    ollama_base_url: str | None = None,
) -> str | None:
    cleaned = remove_boilerplate(text)
    if not cleaned.strip():
        return ""

    if provider.lower() == "textrank":
        return None

    gemini_key = gemini_key or os.environ.get("GEMINI_API_KEY")
    openai_key = openai_key or os.environ.get("OPENAI_API_KEY")

    if not gemini_key and sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as reg_key:
                val, _ = winreg.QueryValueEx(reg_key, "GEMINI_API_KEY")
                if val:
                    gemini_key = val
        except Exception:
            pass

    active_provider = provider.lower()
    if active_provider == "auto":
        if gemini_key:
            active_provider = "gemini"
        elif openai_key:
            active_provider = "openai"
        else:
            print("Notice: GEMINI_API_KEY / OPENAI_API_KEY not found. Falling back to TextRank summarizer.", file=sys.stderr)
            return None

    if target_language.lower().startswith("ja"):
        prompt = (
            "以下のポッドキャストの文字起こしテキストを読み、重要なポイントをわかりやすく要約してください。\n\n"
            "# 要約フォーマットの指定:\n"
            "## 概要\n"
            "(全体のトピックと主旨を2〜3文で簡潔にまとめる)\n\n"
            "## 主要ポイント\n"
            "- (トピックや重要発言・議論内容を3〜5つの箇条書きでまとめる)\n\n"
            "## 結論・まとめ\n"
            "(エピソードの結論やリスナーへの示唆を1〜2文でまとめる)\n\n"
            "--- 文字起こしテキスト ---\n"
            f"{cleaned}"
        )
    else:
        prompt = (
            "Please read the following podcast transcript and generate a clear, structured summary in English.\n\n"
            "# Required Format:\n"
            "## Overview\n"
            "(Summarize the main topic and purpose in 2-3 concise sentences)\n\n"
            "## Key Takeaways\n"
            "- (List 3-5 bullet points covering the key ideas, arguments, or discussions)\n\n"
            "## Conclusion\n"
            "(Summarize the conclusion or takeaway in 1-2 sentences)\n\n"
            "--- Transcript ---\n"
            f"{cleaned}"
        )

    if active_provider == "gemini":
        if not gemini_key:
            print("Gemini API key is required. Set GEMINI_API_KEY env var or pass --gemini-api-key.", file=sys.stderr)
            return None
        target_model = model or "gemini-3.8-flash"
        print(f"Summarizing using Gemini API ({target_model})...")
        res = call_gemini_api(prompt, gemini_key, model=target_model)
        if res:
            return res
        for fallback_model in ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]:
            if fallback_model == target_model:
                continue
            time.sleep(1)
            print(f"Retrying with {fallback_model}...")
            res = call_gemini_api(prompt, gemini_key, model=fallback_model)
            if res:
                return res

    elif active_provider == "openai":
        if not openai_key:
            print("OpenAI API key is required. Set OPENAI_API_KEY env var or pass --openai-api-key.", file=sys.stderr)
            return None
        target_model = model or "gpt-4o-mini"
        base_url = openai_base_url or "https://api.openai.com/v1"
        print(f"Summarizing using OpenAI API ({target_model})...")
        res = call_openai_api(prompt, openai_key, model=target_model, base_url=base_url)
        if res:
            return res

    elif active_provider == "ollama":
        target_model = model or "llama3"
        base_url = ollama_base_url or "http://localhost:11434"
        print(f"Summarizing using Ollama ({target_model})...")
        res = call_ollama_api(prompt, model=target_model, base_url=base_url)
        if res:
            return res

    return None
