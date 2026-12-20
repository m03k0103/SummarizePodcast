# -*- coding: utf-8 -*-
"""
tests/test_gemini_models.py - Gemini モデル優先順位・フォールバック・50分制限ガードの単体テスト
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "Source"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

import gemini_asr
import llm_clients
import output_store


class TestGeminiModelsPriority(unittest.TestCase):
    def test_asr_fallback_order_under_50_minutes(self):
        """50分未満の音声では gemini-transcribe-1 先頭・3.5-transcribe 4位の6段階順序になること"""
        order = gemini_asr.GEMINI_ASR_FALLBACK_ORDER
        build_fn = gemini_asr.build_asr_candidate_models
        expected = [
            "gemini-transcribe-1",
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-3.5-transcribe",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
        ]
        self.assertEqual(order, expected)
        self.assertEqual(build_fn("gemini-transcribe-1", duration_sec=1500.0), expected)
        self.assertNotIn("gemini-3.5-flash", expected)

    def test_asr_fallback_order_50_minutes_or_more(self):
        """50分(3000秒)以上または長さ不明の音声では gemini-3.5-transcribe のみ除外され、gemini-transcribe-1 は維持されること"""
        build_fn = gemini_asr.build_asr_candidate_models
        expected_long = [
            "gemini-transcribe-1",
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
        ]
        self.assertEqual(build_fn("gemini-transcribe-1", duration_sec=3000.0), expected_long)
        self.assertEqual(build_fn("gemini-transcribe-1", duration_sec=5400.0), expected_long)
        self.assertEqual(build_fn("gemini-transcribe-1", duration_sec=None), expected_long)
        # ユーザーが長尺で 3.5-transcribe を指定しても先頭・フォールバックからスキップされる
        self.assertEqual(build_fn("gemini-3.5-transcribe", duration_sec=3600.0), expected_long)

    def test_deprecated_3_5_flash_excluded_everywhere(self):
        """非推奨の gemini-3.5-flash がコード内のモデル一覧・フォールバックから除外されていること"""
        for path in (
            PROJECT_ROOT / "app.py",
            SOURCE_DIR / "gemini_asr.py",
            SOURCE_DIR / "llm_clients.py",
            SOURCE_DIR / "download_and_summarize_podcast.py",
        ):
            with self.subTest(file=path.name):
                self.assertNotIn('"gemini-3.5-flash"', path.read_text(encoding="utf-8"))

    def test_summarize_with_llm_fallback_order(self):
        """要約用 LLM フォールバックが 3.8-flash -> 3.6-flash -> 3.5-flash-lite -> 3.1-flash-lite であること"""
        called_models = []

        def fake_call(prompt, api_key, model="gemini-3.8-flash"):
            called_models.append(model)
            return ""  # 全失敗させてフォールバック順を全トレース

        with patch.object(llm_clients, "call_gemini_api", side_effect=fake_call), \
             patch("time.sleep", return_value=None):
            llm_clients.summarize_with_llm(
                text="Sample podcast transcript.",
                target_language="ja",
                provider="gemini",
                gemini_key="dummy-key",
            )

        self.assertEqual(
            called_models,
            [
                "gemini-3.8-flash",
                "gemini-3.6-flash",
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
            ],
        )

    def test_chunk_minutes_by_model(self):
        """モデルおよび出演者構成(一人語り/対談)ごとの分割分数決定を検証"""
        get_min = gemini_asr.get_chunk_minutes_for_model

        # 一人語り (is_monologue=True)
        self.assertIsNone(get_min("gemini-transcribe-1", True))
        self.assertIsNone(get_min("models/gemini-transcribe-1", True))
        self.assertEqual(get_min("gemini-3.5-transcribe", True), 45)
        self.assertEqual(get_min("models/gemini-3.5-transcribe", True), 45)
        self.assertEqual(get_min("gemini-3.6-flash", True), 25)
        self.assertEqual(get_min("gemini-3.8-flash", True), 25)
        self.assertEqual(get_min("gemini-3.5-flash-lite", True), 25)
        self.assertEqual(get_min("gemini-3.1-flash-lite", True), 25)
        self.assertEqual(get_min("unknown-future-model", True), 25)

        # 複数人対談 (is_monologue=False) -> gemini-transcribe-1 は 14分、その他は 15分
        self.assertEqual(get_min("gemini-transcribe-1", False), 14)
        self.assertEqual(get_min("models/gemini-transcribe-1", False), 14)
        for model in (
            "gemini-3.5-transcribe",
            "gemini-3.6-flash",
            "gemini-3.8-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
        ):
            self.assertEqual(get_min(model, False), 15)

    def test_needs_fallback_resplit(self):
        """フォールバック先モデルの上限超過時にサブ分割が必要と判定されるか検証"""
        needs_resplit = gemini_asr.needs_fallback_resplit

        # gemini-transcribe-1: 一人語りは分割なし、対談は 14分（+3分マージン=17分超で再分割）
        self.assertFalse(needs_resplit("gemini-transcribe-1", 5400.0, True))
        self.assertTrue(needs_resplit("gemini-transcribe-1", 1080.0, False))
        self.assertFalse(needs_resplit("gemini-transcribe-1", 960.0, False))

        # 一人語り 45分 (2700秒): 3.6/3.8 は再分割必要, 3.5-transcribe は不要
        self.assertTrue(needs_resplit("gemini-3.6-flash", 2700.0, True))
        self.assertTrue(needs_resplit("gemini-3.8-flash", 2700.0, True))
        self.assertFalse(needs_resplit("gemini-3.5-transcribe", 2700.0, True))

        # 一人語り 25分 (1500秒) および 末尾吸収マージン込み 27分 (1620秒): 再分割不要
        self.assertFalse(needs_resplit("gemini-3.6-flash", 1500.0, True))
        self.assertFalse(needs_resplit("gemini-3.6-flash", 1620.0, True))

        # 一人語り 35分 (2100秒): 3.6 は再分割必要, 3.5-transcribe は不要
        self.assertTrue(needs_resplit("gemini-3.6-flash", 2100.0, True))
        self.assertFalse(needs_resplit("gemini-3.5-transcribe", 2100.0, True))

        # 長さ不明 (None / 0.0): False
        self.assertFalse(needs_resplit("gemini-3.6-flash", None, True))
        self.assertFalse(needs_resplit("gemini-3.6-flash", 0.0, True))

    def test_format_duration_zero_handling(self):
        """format_duration(0) が一覧では '不明'、開始時刻(allow_zero=True)では '0分00秒' となるか検証"""
        fmt = output_store.format_duration
        self.assertEqual(fmt(0), "不明")
        self.assertEqual(fmt(0, allow_zero=True), "0分00秒")
        self.assertEqual(fmt(None, allow_zero=True), "不明")
        self.assertEqual(fmt(1500, allow_zero=True), "25分00秒")

    def test_retry_backoff_delays(self):
        """503/429 リトライ待機秒数が指数バックオフ (4, 8) に設定されているか検証"""
        self.assertEqual(gemini_asr.RETRY_BACKOFF_DELAYS, (4, 8))


if __name__ == "__main__":
    unittest.main()
