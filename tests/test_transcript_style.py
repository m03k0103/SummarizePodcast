# -*- coding: utf-8 -*-
"""
tests/test_transcript_style.py - 全モデル共通の文字起こしスタイル統一処理の単体テスト
"""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "Source"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from audio_chunker import (
    build_chunk_prompt,
    format_whisper_segments,
    normalize_transcript_style,
)


class TestTranscriptStyle(unittest.TestCase):
    def test_dialogue_empty_lines_and_symbols_normalized(self):
        """空行なし・全角括弧/コロン・太字装飾・コードフェンス・前置き文が標準対談スタイルへ統一されること"""
        raw = (
            "以下が文字起こしです：\n"
            "```text\n"
            "[0:04] [話者2（深井）]：はい\n"
            "**[00:14]** 話者1 (けんすう): うん\n"
            "```\n"
        )
        expected = "[00:04] [話者2 (深井)]: はい\n\n[00:14] [話者1 (けんすう)]: うん"
        self.assertEqual(normalize_transcript_style(raw, is_monologue=False), expected)

    def test_reversed_speaker_and_timestamp_normalized(self):
        """話者ラベル＋タイムスタンプの逆順表現が [MM:SS] [話者X (名前)]: へ補正されること"""
        raw = "[話者1 (深井)]: [1:05] テスト\n[話者2 (けんすう)] [1:10] 了解です"
        expected = "[01:05] [話者1 (深井)]: テスト\n\n[01:10] [話者2 (けんすう)]: 了解です"
        self.assertEqual(normalize_transcript_style(raw, is_monologue=False), expected)

    def test_monologue_style_removes_speaker_and_adds_blank_lines(self):
        """一人語りモードでは 1桁分ゼロ埋め・空行挿入・混入話者ラベル除去が行われること"""
        raw = "[0:00] [話者1]: こんにちは\n[0:22] 今日のテーマです"
        expected = "[00:00] こんにちは\n\n[00:22] 今日のテーマです"
        self.assertEqual(normalize_transcript_style(raw, is_monologue=True), expected)

    def test_plain_text_without_timestamps_preserves_text_with_blank_lines(self):
        """タイムスタンプ無し生テキスト出力時はタイムスタンプを捏造せず各行間を \\n\\n で統一すること"""
        raw = "怪談数のまぼろし会議。\nはい、よろしくお願いします。"
        expected = "怪談数のまぼろし会議。\n\nはい、よろしくお願いします。"
        self.assertEqual(normalize_transcript_style(raw, is_monologue=False), expected)

    def test_format_whisper_segments(self):
        """Whisper segments が [MM:SS] テキストの空行区切りフォーマットに変換されること"""
        segments = [
            {"start": 0.0, "text": " テスト1 "},
            {"start": 3.5, "text": "   "},
            {"start": 3665.2, "text": "テスト2"},
        ]
        expected = "[00:00] テスト1\n\n[01:01:05] テスト2"
        self.assertEqual(format_whisper_segments(segments), expected)

    def test_prompt_includes_blank_line_instruction(self):
        """一人語り・対談両方のプロンプトに空行挿入およびコードブロック禁止の指示が含まれること"""
        for mono in (False, True):
            with self.subTest(is_monologue=mono):
                prompt = build_chunk_prompt("テスト番組", chunk_index=1, total_chunks=1, is_monologue=mono)
                self.assertIn("必ず 1 行の空行", prompt)
                self.assertIn("コードブロック", prompt)


if __name__ == "__main__":
    unittest.main()
