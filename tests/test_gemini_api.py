# -*- coding: utf-8 -*-
"""
tests/test_gemini_api.py - call_gemini_api の API キー HTTP ヘッダー認証回帰テスト
"""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "Source"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from llm_clients import call_gemini_api


class TestGeminiApiSecurity(unittest.TestCase):
    @patch("urllib.request.urlopen")
    def test_call_gemini_api_uses_secure_header(self, mock_urlopen):
        mock_response = MagicMock()
        mock_response.read.return_value = json.dumps({
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": "Test summary"}],
                    }
                }
            ]
        }).encode("utf-8")
        mock_response.__enter__.return_value = mock_response
        mock_urlopen.return_value = mock_response

        prompt = "Summarize this"
        api_key = "test_api_key_123"

        result = call_gemini_api(prompt, api_key)

        self.assertEqual(result, "Test summary")
        mock_urlopen.assert_called_once()

        request_arg = mock_urlopen.call_args[0][0]
        self.assertEqual(
            request_arg.full_url,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent",
        )
        self.assertNotIn("key=", request_arg.full_url)
        self.assertNotIn(api_key, request_arg.full_url)
        self.assertEqual(request_arg.headers.get("X-goog-api-key"), api_key)
        self.assertEqual(request_arg.headers.get("Content-type"), "application/json")


if __name__ == "__main__":
    unittest.main()
