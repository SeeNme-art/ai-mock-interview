from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app.services.document_text import DocumentError, IncompletePDF
from app.services.ocr import PDFRecognizer, _merge


class OCRTests(unittest.TestCase):
    def test_incomplete_or_oversized_output_is_never_previewed(self):
        page = {"index": 0, "finish_reason": "stop", "text": "valid"}
        for bad in (None, [], {"page_count": 1, "pages": []},
                    {"page_count": 2, "pages": [page, page]},
                    *({"page_count": 1, "pages": [{**page, **changes}]} for changes in (
                        {"index": True}, {"index": 1}, {"finish_reason": "length"},
                        {"text": "---"}, {"text": "X" * 16001}, {"text": None}))):
            with self.assertRaises(DocumentError):
                _merge(bad, [(1, ""), (2, "")] if isinstance(bad, dict) and bad.get("page_count") == 2 else [(1, "")])

    @patch("app.services.ocr._request", side_effect=OSError("PRIVATE_DETAIL"))
    def test_timeout_and_concurrent_replay_share_one_reservation(self, request):
        with TemporaryDirectory() as folder:
            service = PDFRecognizer(Path(folder), "fake", 1)

            def attempt(key):
                with self.assertRaises(DocumentError) as error:
                    service.recognize(key, b"pdf", IncompletePDF([(1, "")]))
                self.assertNotIn("PRIVATE_DETAIL", str(error.exception))
                return error.exception.code

            with ThreadPoolExecutor(max_workers=2) as executor:
                self.assertCountEqual(executor.map(attempt, ["one", "one"]), ["OCR_UNAVAILABLE", "OCR_DUPLICATE"])
            self.assertEqual(attempt("two"), "OCR_LIMIT")
            request.assert_called_once()
