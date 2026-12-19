# -*- coding: utf-8 -*-
"""
tests/test_phase1_refactor.py - Phase 1 (Drop 26) パフォーマンス最適化・GUID複数保持の回帰テスト
"""

import ast
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "Source"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from pipeline import compute_file_sha256
from state_store import (
    is_guid_recorded,
    load_processed_guids,
    save_processed_guid,
)

APP_PATH = PROJECT_ROOT / "app.py"


def _is_st_checkbox_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "st"
        and node.func.attr == "checkbox"
    )


def _get_literal_key_arg(call_node: ast.Call) -> str | None:
    for kw in call_node.keywords:
        if kw.arg == "key" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            return kw.value.value
    return None


class TestPhase1Refactor(unittest.TestCase):
    def test_compute_file_sha256_streaming(self):
        """チャンク分割 SHA-256 算出が標準 hashlib.sha256 の一括計算と一致すること"""
        payload = (b"podcast-audio-chunk-0123456789abcdef" * 500) + b"tail"
        expected = hashlib.sha256(payload).hexdigest()

        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = Path(tmpdir) / "sample.bin"
            file_path.write_bytes(payload)
            self.assertEqual(compute_file_sha256(file_path), expected)
            self.assertEqual(compute_file_sha256(file_path, chunk_size=128), expected)

    def test_processed_guids_legacy_string_migration(self):
        """旧単一文字列形式の processed_guids.json を標準構造へ正規化し判定できること"""
        with tempfile.TemporaryDirectory() as tmpdir:
            pg_file = Path(tmpdir) / "processed_guids.json"
            legacy_file = Path(tmpdir) / "last_processed_guid.txt"
            pg_file.write_text(
                json.dumps({"pod-a": "guid-old-1", "legacy": "guid-legacy-1"}, ensure_ascii=False),
                encoding="utf-8",
            )
            legacy_file.write_text("guid-legacy-txt", encoding="utf-8")

            records = load_processed_guids(processed_guids_file=pg_file, legacy_guid_file=legacy_file)

            self.assertEqual(records["pod-a"], {"last_guid": "guid-old-1", "processed_guids": ["guid-old-1"]})
            self.assertEqual(records["legacy"]["last_guid"], "guid-legacy-1")
            self.assertEqual(records["legacy"]["processed_guids"], ["guid-legacy-1", "guid-legacy-txt"])
            self.assertTrue(is_guid_recorded(records, "pod-a", "guid-old-1"))
            self.assertTrue(is_guid_recorded(records, "pod-a", "guid-legacy-1"))
            self.assertTrue(is_guid_recorded(records, "pod-a", "guid-legacy-txt"))
            self.assertFalse(is_guid_recorded(records, "pod-a", "guid-unknown"))
            self.assertFalse(is_guid_recorded(records, "pod-a", ""))

    def test_processed_guids_multi_save_preserves_history_and_deduplicates(self):
        """最新回 -> 過去回 -> 最新回の連続保存で全 GUID が重複なく保持されること"""
        with tempfile.TemporaryDirectory() as tmpdir:
            pg_file = Path(tmpdir) / "processed_guids.json"
            legacy_file = Path(tmpdir) / "last_processed_guid.txt"
            pg_file.write_text(json.dumps({"pod-1": "guid-latest"}, ensure_ascii=False), encoding="utf-8")

            save_processed_guid("pod-1", "guid-past", processed_guids_file=pg_file, legacy_guid_file=legacy_file)
            save_processed_guid("pod-1", "guid-latest", processed_guids_file=pg_file, legacy_guid_file=legacy_file)
            save_processed_guid("pod-1", "guid-past", processed_guids_file=pg_file, legacy_guid_file=legacy_file)

            # 一時ファイルが残っていないこと & JSON が有効であること
            self.assertEqual(list(Path(tmpdir).glob("*.tmp")), [])
            raw_saved = json.loads(pg_file.read_text(encoding="utf-8"))
            self.assertEqual(raw_saved["pod-1"]["processed_guids"], ["guid-latest", "guid-past"])
            self.assertEqual(raw_saved["pod-1"]["last_guid"], "guid-past")
            self.assertEqual(legacy_file.read_text(encoding="utf-8"), "guid-past")

            records = load_processed_guids(processed_guids_file=pg_file, legacy_guid_file=legacy_file)
            self.assertTrue(is_guid_recorded(records, "pod-1", "guid-latest"))
            self.assertTrue(is_guid_recorded(records, "pod-1", "guid-past"))
            self.assertFalse(is_guid_recorded(records, "pod-1", "guid-other"))

    def test_whisper_model_cache_decorator(self):
        """get_cached_whisper_model が @st.cache_resource を持ち、app.py 内の execute_episode_pipeline へ渡されていること"""
        tree = ast.parse(APP_PATH.read_text(encoding="utf-8"), filename=str(APP_PATH))
        funcs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}

        self.assertIn("get_cached_whisper_model", funcs)
        cache_func = funcs["get_cached_whisper_model"]
        has_cache_resource = any(
            isinstance(dec, ast.Call)
            and isinstance(dec.func, ast.Attribute)
            and isinstance(dec.func.value, ast.Name)
            and dec.func.value.id == "st"
            and dec.func.attr == "cache_resource"
            for dec in cache_func.decorator_list
        )
        self.assertTrue(has_cache_resource, "get_cached_whisper_model に @st.cache_resource がありません")

        pipeline_calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "execute_episode_pipeline"
        ]
        self.assertGreaterEqual(len(pipeline_calls), 1, "app.py に execute_episode_pipeline 呼び出しがありません")
        for call in pipeline_calls:
            loader_kw = next((kw for kw in call.keywords if kw.arg == "whisper_model_loader"), None)
            self.assertIsNotNone(loader_kw, f"line {call.lineno}: whisper_model_loader 引数が渡されていません")
            self.assertIsInstance(loader_kw.value, ast.Name)
            self.assertEqual(loader_kw.value.id, "get_cached_whisper_model")

    def test_mp3_download_buttons_are_ondemand(self):
        """res_dl_mp3 / arc_dl_mp3 が st.checkbox 条件内でのみ描画され、無条件 open(..., 'rb') が無いこと"""
        tree = ast.parse(APP_PATH.read_text(encoding="utf-8"), filename=str(APP_PATH))
        found_keys: dict[str, bool] = {"res_dl_mp3": False, "arc_dl_mp3": False}

        for node in ast.walk(tree):
            if isinstance(node, ast.If) and _is_st_checkbox_call(node.test):
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "download_button"
                    ):
                        key_val = _get_literal_key_arg(sub)
                        if key_val in found_keys:
                            found_keys[key_val] = True

        for key_val, is_guarded in found_keys.items():
            self.assertTrue(is_guarded, f"{key_val} が st.checkbox 条件ブロック内に配置されていません")

        # res_tab4 / arc_tab4 ブロックに無条件の open(..., "rb") が残っていないこと
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.With)
                and any(
                    isinstance(item.context_expr, ast.Name) and item.context_expr.id in ("res_tab4", "arc_tab4")
                    for item in node.items
                )
            ):
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Name)
                        and sub.func.id == "open"
                        and len(sub.args) >= 2
                        and isinstance(sub.args[1], ast.Constant)
                        and sub.args[1].value == "rb"
                    ):
                        self.fail(f"line {sub.lineno}: MP3 タブ内に無条件の open(..., 'rb') が残っています")


if __name__ == "__main__":
    unittest.main()
