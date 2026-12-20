# -*- coding: utf-8 -*-
"""
tests/test_transcript_style.py - 全モデル共通の文字起こしスタイル統一処理の単体テスト
"""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "Source"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from audio_chunker import (
    build_chunk_prompt,
    format_transcribe_annotations,
    format_whisper_segments,
    normalize_transcript_style,
)
import gemini_asr
import pipeline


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

    def test_format_transcribe_annotations_monologue_utf8_and_paragraphs(self):
        """UTF-8 バイトオフセット切り出し、無音ギャップ/句点経過/1時間超フォーマットを検証"""
        s1 = "こんにちは。"
        s2 = "次の話題です。"
        s3 = "さらに続きます。"
        full = s1 + s2 + s3
        b1 = len(s1.encode("utf-8"))
        b2 = b1 + len(s2.encode("utf-8"))
        b3 = b2 + len(s3.encode("utf-8"))
        annotations = [
            {"start_index": 0, "end_index": b1, "start_offset": "0.000s", "end_offset": "10.000s"},
            # 2秒以上の無音ギャップで段落分割
            {"start_index": b1, "end_index": b2, "start_offset": "13.000s", "end_offset": "50.000s"},
            # 1時間超のタイムスタンプ表記
            {"start_index": b2, "end_index": b3, "start_offset": "3665.500s", "end_offset": "3670.000s"},
        ]
        result = format_transcribe_annotations(full, annotations, is_monologue=True)
        self.assertEqual(result, "[00:00] こんにちは。\n\n[00:13] 次の話題です。\n\n[01:01:05] さらに続きます。")

    def test_format_transcribe_annotations_dialogue_speakers(self):
        """対談モードでは speaker 切り替わりで [MM:SS] [話者X]: 形式 + \\n\\n になること"""
        s1 = "おはよう。"
        s2 = "はい、おはよう。"
        full = s1 + s2
        b1 = len(s1.encode("utf-8"))
        b2 = b1 + len(s2.encode("utf-8"))
        annotations = [
            {"start_index": 0, "end_index": b1, "start_offset": "0.0s", "end_offset": "2.0s", "speaker": "spk:0"},
            {"start_index": b1, "end_index": b2, "start_offset": "2.5s", "end_offset": "5.0s", "speaker": "spk:1"},
        ]
        result = format_transcribe_annotations(full, annotations, is_monologue=False)
        self.assertEqual(result, "[00:00] [話者1]: おはよう。\n\n[00:02] [話者2]: はい、おはよう。")

    def test_monologue_inline_timestamps_and_named_labels_normalized(self):
        """1行連結の [MM:SS] や名前付きラベルが一人語り標準形式へ分割・統一されること"""
        raw = "[0:00] 冒頭です。[00:25] [けんすう]: 次の話です"
        expected = "[00:00] 冒頭です。\n\n[00:25] 次の話です"
        self.assertEqual(normalize_transcript_style(raw, is_monologue=True), expected)

    def test_interactions_api_request_and_response_extraction(self):
        """Interactions API リクエスト構築と outputs/steps 両形式の抽出を検証"""
        req_mono = gemini_asr._build_interactions_request_body("https://example/f", is_monologue=True)
        mode_mono = req_mono["generation_config"]["transcription_config"]["mode"]
        self.assertEqual(mode_mono["type"], "verbatim")
        self.assertEqual(mode_mono["timestamp_granularities"], ["word"])
        self.assertNotIn("diarization_mode", mode_mono)

        req_dial = gemini_asr._build_interactions_request_body("https://example/f", is_monologue=False)
        self.assertEqual(req_dial["generation_config"]["transcription_config"]["mode"]["diarization_mode"], "speaker")

        resp_outputs = {
            "outputs": [
                {"text": "テスト", "annotations": [{"start_index": 0, "end_index": 9, "start_offset": "0s", "end_offset": "1s"}]}
            ]
        }
        t1, a1 = gemini_asr._extract_interactions_transcript_and_annotations(resp_outputs)
        self.assertEqual(t1, "テスト")
        self.assertEqual(len(a1), 1)

        resp_steps = {
            "steps": [
                {"content": [{"text": "ステップ", "annotations": [{"start_index": 0, "end_index": 12, "start_offset": "0s"}]}]}
            ]
        }
        t2, a2 = gemini_asr._extract_interactions_transcript_and_annotations(resp_steps)
        self.assertEqual(t2, "ステップ")
        self.assertEqual(len(a2), 1)

    def test_haas_transcribe_outputs_timestamps_and_blank_lines(self):
        """Haas 文字起こしが各セグメント冒頭 [MM:SS] + \\n\\n 形式で返ること"""
        class FakeModel:
            def __init__(self):
                self._calls = 0

            def transcribe(self, waves):
                self._calls += 1
                return [f"パート{self._calls}"]

        fake_haas_mod = types.SimpleNamespace(
            load_audio=lambda p: [0.0] * (16000 * 40),
            segments=lambda w: [[0.0] * (16000 * 25), [0.0] * (16000 * 15)],
        )

        with tempfile.TemporaryDirectory() as td:
            audio = Path(td) / "a.mp3"
            audio.write_bytes(b"mp3")
            with patch.dict(sys.modules, {"haas": fake_haas_mod}), \
                 patch.object(pipeline, "ensure_haas_model", return_value=Path(td) / "m.safetensors"), \
                 patch.object(pipeline, "find_ffmpeg", return_value="ffmpeg"), \
                 patch("subprocess.run", return_value=None):
                out = pipeline.transcribe_with_haas(audio, model_loader=lambda p: FakeModel())

        self.assertEqual(out, "[00:00] パート1\n\n[00:25] パート2")


if __name__ == "__main__":
    unittest.main()
