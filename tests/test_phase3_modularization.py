# -*- coding: utf-8 -*-
"""
tests/test_phase3_modularization.py - Phase 3 (Drop 28) コア分割・レガシー削除・テスト統合の検証
"""

import ast
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "Source"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

import download_and_summarize_podcast as dsp
import llm_clients
import media_utils
import summarizer


class TestPhase3Modularization(unittest.TestCase):
    def test_phase3_modules_exist_and_no_streamlit_dependency(self):
        """media_utils / llm_clients / summarizer が存在し、streamlit に依存しないこと"""
        for filename in ("media_utils.py", "llm_clients.py", "summarizer.py"):
            path = SOURCE_DIR / filename
            with self.subTest(module=filename):
                self.assertTrue(path.exists(), f"{path} が存在しません")
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertNotEqual(alias.name.split(".")[0], "streamlit")
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        self.assertNotEqual(node.module.split(".")[0], "streamlit")

    def test_backward_compatible_reexports(self):
        """download_and_summarize_podcast ファサードが分割先と同一の関数を再エクスポートしていること"""
        pairs = [
            ("normalize_text", media_utils.normalize_text),
            ("remove_boilerplate", media_utils.remove_boilerplate),
            ("find_ffmpeg", media_utils.find_ffmpeg),
            ("fetch_episodes_from_podcast_url", media_utils.fetch_episodes_from_podcast_url),
            ("call_gemini_api", llm_clients.call_gemini_api),
            ("summarize_with_llm", llm_clients.summarize_with_llm),
            ("generate_japanese_summary", summarizer.generate_japanese_summary),
            ("generate_english_summary", summarizer.generate_english_summary),
            ("summarize_text", summarizer.summarize_text),
        ]
        for attr_name, expected_obj in pairs:
            with self.subTest(symbol=attr_name):
                self.assertIs(getattr(dsp, attr_name), expected_obj)

    def test_legacy_scripts_and_root_test_removed(self):
        """重複レガシー 3 スクリプトおよびルート直下 test_gemini_api.py が削除され、tests/ に統合済みであること"""
        removed_paths = [
            SOURCE_DIR / "download_pocketcasts_mp3.py",
            SOURCE_DIR / "transcribe_mp3.py",
            SOURCE_DIR / "transcribe_with_faster_whisper.py",
            PROJECT_ROOT / "test_gemini_api.py",
        ]
        for path in removed_paths:
            with self.subTest(removed=str(path)):
                self.assertFalse(path.exists(), f"{path} が残存しています")

        self.assertTrue((PROJECT_ROOT / "tests" / "test_gemini_api.py").exists())


if __name__ == "__main__":
    unittest.main()
