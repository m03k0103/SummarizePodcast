# -*- coding: utf-8 -*-
"""
tests/test_phase2_architecture.py - Phase 2 (Drop 27) モジュール分離・CLI共通化の検証テスト
"""

import ast
import builtins
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "Source"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

import pipeline


class TestPhase2Architecture(unittest.TestCase):
    def test_core_modules_have_no_streamlit_dependency(self):
        """抽出した 4 コアモジュールが streamlit を import していないこと"""
        for filename in ("output_store.py", "state_store.py", "gemini_asr.py", "pipeline.py"):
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

    def test_cli_has_no_duplicate_helpers(self):
        """download_and_summarize.py から重複関数が削除され、Source 共通モジュールを参照していること"""
        cli_path = PROJECT_ROOT / "download_and_summarize.py"
        tree = ast.parse(cli_path.read_text(encoding="utf-8"), filename=str(cli_path))
        defined_funcs = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        for dup_name in (
            "get_podcast_output_dir",
            "format_date_ymd",
            "sanitize_filename",
            "fetch_podcast_feed_info",
            "get_last_processed_guid",
            "save_last_processed_guid",
        ):
            self.assertNotIn(dup_name, defined_funcs, f"重複関数 {dup_name} が CLI に残存しています")

        imported_modules = {
            node.module for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module
        }
        self.assertIn("pipeline", imported_modules)
        self.assertIn("state_store", imported_modules)

    def test_pipeline_runs_without_streamlit(self):
        """execute_episode_pipeline が Streamlit なしでモック実行・出力・GUID保存まで完結すること"""
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "Output" / "テスト番組"
            out_dir.mkdir(parents=True)
            fake_audio = out_dir / "20261220_テスト回.mp3"
            fake_audio.write_bytes(b"fake-audio-data")
            saved_calls: list[tuple[str, str]] = []

            def fake_whisper_loader(model_name: str):
                return {"model": model_name}

            def fake_transcribe(model, audio_path: Path, lang: str):
                return "テスト発言", [{"start": 0.0, "text": "テスト発言"}]

            def fake_ja_summary(text: str, source_lang: str, llm_provider: str = "auto"):
                return "## 概要\n\nテスト要約"

            with patch.object(pipeline, "get_podcast_output_dir", return_value=out_dir), \
                 patch.object(pipeline, "find_output_file", return_value=None), \
                 patch.object(pipeline, "download_episode_audio", return_value=(fake_audio, True)), \
                 patch.object(pipeline, "find_ffmpeg", return_value=None), \
                 patch.object(pipeline, "transcribe_audio", side_effect=fake_transcribe), \
                 patch.object(pipeline, "generate_japanese_summary", side_effect=fake_ja_summary), \
                 patch.object(pipeline, "save_processed_guid", side_effect=lambda k, g: saved_calls.append((k, g))):
                transcript, ja_sum, en_sum = pipeline.execute_episode_pipeline(
                    ep_title="テスト回",
                    ep_guid="guid-test-123",
                    ep_media_url="https://example.com/audio.mp3",
                    model_size="tiny",
                    llm_prov="textrank",
                    podcast_key="pod-test",
                    asr_engine="whisper",
                    podcast_name="テスト番組",
                    ep_published="2026-12-20T00:00:00Z",
                    podcast_language="ja",
                    whisper_model_loader=fake_whisper_loader,
                    reporter=pipeline.ConsoleReporter(),
                )

            self.assertIn("[00:00] テスト発言", transcript)
            self.assertIn("テスト要約", ja_sum)
            self.assertEqual(en_sum, "")
            self.assertTrue((out_dir / "20261220_テスト回.txt").exists())
            self.assertTrue((out_dir / "20261220_テスト回.summary.ja.md").exists())
            self.assertFalse((out_dir / "20261220_テスト回.summary.en.md").exists())
            self.assertEqual(saved_calls, [("pod-test", "guid-test-123")])

    def test_no_undefined_symbols_across_all_modules(self):
        """app.py, download_and_summarize.py, Source/*.py に未定義シンボル参照がないことを AST 検査"""
        builtin_names = set(dir(builtins)) | {
            "__file__", "__name__", "__doc__", "__package__", "__spec__", "__all__"
        }

        def _collect_targets(target: ast.AST, defined: set[str]) -> None:
            if isinstance(target, ast.Name):
                defined.add(target.id)
            elif isinstance(target, (ast.Tuple, ast.List)):
                for elt in target.elts:
                    _collect_targets(elt, defined)
            elif isinstance(target, ast.Starred):
                _collect_targets(target.value, defined)

        targets = [
            PROJECT_ROOT / "app.py",
            PROJECT_ROOT / "download_and_summarize.py",
            *sorted(SOURCE_DIR.glob("*.py")),
        ]
        for path in targets:
            with self.subTest(file=path.name):
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                defined = set(builtin_names)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        defined.add(node.name)
                        if hasattr(node, "args"):
                            for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                                defined.add(arg.arg)
                            if node.args.vararg:
                                defined.add(node.args.vararg.arg)
                            if node.args.kwarg:
                                defined.add(node.args.kwarg.arg)
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            defined.add(alias.asname or alias.name.split(".")[0])
                    elif isinstance(node, ast.ImportFrom):
                        for alias in node.names:
                            if alias.name != "*":
                                defined.add(alias.asname or alias.name)
                    elif isinstance(node, ast.Assign):
                        for t in node.targets:
                            _collect_targets(t, defined)
                    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                        _collect_targets(node.target, defined)
                    elif isinstance(node, (ast.For, ast.AsyncFor)):
                        _collect_targets(node.target, defined)
                    elif isinstance(node, (ast.With, ast.AsyncWith)):
                        for item in node.items:
                            if item.optional_vars:
                                _collect_targets(item.optional_vars, defined)
                    elif isinstance(node, ast.ExceptHandler) and node.name:
                        defined.add(node.name)
                    elif isinstance(node, ast.comprehension):
                        _collect_targets(node.target, defined)
                    elif isinstance(node, ast.Lambda):
                        for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                            defined.add(arg.arg)
                        if node.args.vararg:
                            defined.add(node.args.vararg.arg)
                        if node.args.kwarg:
                            defined.add(node.args.kwarg.arg)
                    elif isinstance(node, ast.NamedExpr):
                        _collect_targets(node.target, defined)

                undefined = sorted({
                    (node.lineno, node.id)
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Name)
                    and isinstance(node.ctx, ast.Load)
                    and node.id not in defined
                })
                self.assertEqual(undefined, [], f"{path.name} に未定義シンボル参照があります: {undefined}")


if __name__ == "__main__":
    unittest.main()
