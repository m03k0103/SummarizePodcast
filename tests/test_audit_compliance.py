# -*- coding: utf-8 -*-
"""
tests/test_audit_compliance.py - 監査対応 (soundfile排除・依存固定・.gitignore強化) の回帰テスト
"""

import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "Source"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

import haas


class TestAuditCompliance(unittest.TestCase):
    def test_haas_no_soundfile_and_loads_wav(self):
        """Source/haas.py が soundfile に依存せず、16kHz/44.1kHz WAV を float32 Tensor として読み込めること"""
        haas_src = (SOURCE_DIR / "haas.py").read_text(encoding="utf-8")
        self.assertNotIn("import soundfile", haas_src)
        self.assertNotIn("from soundfile", haas_src)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)

            # 16kHz モノラル 16-bit PCM WAV
            mono_path = tmp / "mono_16k.wav"
            samples_16k = (np.sin(np.linspace(0, 2 * np.pi * 440, 16000)) * 16384).astype(np.int16)
            wavfile.write(str(mono_path), 16000, samples_16k)

            w_mono = haas.load_audio(mono_path)
            self.assertEqual(w_mono.dtype, torch.float32)
            self.assertEqual(w_mono.ndim, 1)
            self.assertEqual(w_mono.shape[0], 16000)
            self.assertLessEqual(float(w_mono.abs().max()), 1.0)
            self.assertGreater(float(w_mono.abs().max()), 0.4)

            # 44.1kHz ステレオ 16-bit PCM WAV (16kHz へのリサンプリング確認)
            stereo_path = tmp / "stereo_44k.wav"
            mono_44k = (np.sin(np.linspace(0, 2 * np.pi * 440, 44100)) * 16384).astype(np.int16)
            stereo_44k = np.column_stack([mono_44k, mono_44k])
            wavfile.write(str(stereo_path), 44100, stereo_44k)

            w_stereo = haas.load_audio(stereo_path)
            self.assertEqual(w_stereo.dtype, torch.float32)
            self.assertEqual(w_stereo.ndim, 1)
            self.assertAlmostEqual(w_stereo.shape[0], 16000, delta=5)
            self.assertLessEqual(float(w_stereo.abs().max()), 1.0)

    def test_requirements_pinned_and_cleaned(self):
        """requirements.txt から未使用/LGPL依存が除外され全直接依存が == 固定、かつ lock ファイルが存在すること"""
        req_lines = [
            line.strip()
            for line in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        req_names = [re.split(r"[=<>!~]", line, maxsplit=1)[0].strip().lower() for line in req_lines]

        for forbidden in ("google-generativeai", "requests", "soundfile"):
            self.assertNotIn(forbidden, req_names, f"requirements.txt に除外対象 '{forbidden}' が残っています")

        for line in req_lines:
            self.assertIn("==", line, f"requirements.txt の依存 '{line}' がバージョン固定されていません")

        lock_path = PROJECT_ROOT / "requirements-lock.txt"
        self.assertTrue(lock_path.exists(), "requirements-lock.txt が存在しません")
        lock_lines = [
            line.strip()
            for line in lock_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        lock_map = {
            re.sub(r"[-_.]+", "-", line.split("==", 1)[0]).lower(): line
            for line in lock_lines
            if "==" in line
        }
        self.assertEqual(len(lock_map), len(lock_lines), "requirements-lock.txt に == 固定されていない行があります")
        self.assertNotIn("soundfile", lock_map)
        self.assertNotIn("google-generativeai", lock_map)
        for pkg in (
            "openai-whisper",
            "streamlit",
            "pandas",
            "numpy",
            "torch",
            "sentencepiece",
            "scipy",
            "safetensors",
        ):
            self.assertIn(pkg, lock_map, f"requirements-lock.txt に直接依存 '{pkg}' が含まれていません")

    def test_gitignore_excludes_env_and_allows_example(self):
        """.gitignore が .env / .env.* を除外し !.env.example のみ許可していること"""
        gi_lines = [
            line.strip()
            for line in (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        ]
        self.assertIn(".env", gi_lines)
        self.assertIn(".env.*", gi_lines)
        self.assertIn("!.env.example", gi_lines)

        env_example = PROJECT_ROOT / ".env.example"
        self.assertTrue(env_example.exists(), ".env.example が存在しません")
        for line in env_example.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                _, val = stripped.split("=", 1)
                self.assertEqual(val.strip(), "", f".env.example に実値が含まれています: {line}")

    def test_gitignore_excludes_runtime_state_and_podcast_list(self):
        """.gitignore が実行時状態ファイルおよび saved_podcasts.json / Output/ を除外していること"""
        gi_lines = [
            line.strip()
            for line in (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        ]
        for entry in (
            ".server_pid",
            ".server_port",
            "processed_guids.json",
            "last_processed_guid.txt",
            "saved_podcasts.json",
            "Output/",
        ):
            self.assertIn(entry, gi_lines, f".gitignore に '{entry}' が含まれていません")

    def test_saved_podcasts_path_under_output_and_legacy_migration(self):
        """PODCAST_LIST_FILE が Output/saved_podcasts.json であり、旧配置からの自動移行が動作すること"""
        import json
        from unittest.mock import patch

        if str(PROJECT_ROOT / "Source") not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT / "Source"))
        import output_store
        import state_store

        self.assertEqual(state_store.PODCAST_LIST_FILE, output_store.OUTPUT_DIR / "saved_podcasts.json")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            new_path = tmp_root / "Output" / "saved_podcasts.json"
            legacy_path = tmp_root / "saved_podcasts.json"
            legacy_path.write_text(
                json.dumps([{"name": "テスト番組", "url": "https://example.com/pod"}], ensure_ascii=False),
                encoding="utf-8",
            )
            with patch.object(state_store, "PODCAST_LIST_FILE", new_path), \
                 patch.object(state_store, "LEGACY_PODCAST_LIST_FILE", legacy_path):
                loaded = state_store.load_saved_podcasts()

            self.assertTrue(new_path.exists())
            self.assertEqual(loaded[0]["name"], "テスト番組")
            self.assertEqual(loaded[0]["language"], "ja")
            self.assertFalse(loaded[0]["default_is_monologue"])


if __name__ == "__main__":
    unittest.main()
