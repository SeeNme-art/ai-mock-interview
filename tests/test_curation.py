import json
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_offline import SEED, _pdf
from app.kb.curation import Review, audit, leads, promote, retire, screen
from app.kb.seed import read_seed
from app.services.document_text import DocumentError


class CurationTests(unittest.TestCase):
    def setUp(self):
        self.bank = read_seed(SEED)
        self.today = date(2026, 12, 14)
        source = self.bank.sources[0].model_copy(update={"id": "test-source", "source_version": "demo",
                                                        "checked_at": self.today})
        draft = self.bank.questions[0].model_copy(update={
            "id": "test-question", "stable_faiss_id": 999981, "source_refs": [source.id],
            "content": "两个工具同时返回时，如何根据请求编号对应输出？",
            "status": "draft", "checked_at": self.today})
        self.review = Review(draft=draft, sources=[source], reviewer="fixture", rationale="synthetic",
                             source_checked=True, rubric_checked=True, privacy_checked=True)

    def test_bank_60_balanced_and_reviewed_with_optional_extension(self):
        from collections import Counter
        from app.kb.seed import SeedBank

        active = [q for q in self.bank.questions if q.status == "verified"]
        self.assertEqual(Counter((q.dimension, q.difficulty) for q in active),
                         {(d, level): 10 for d in ("agent", "rag", "backend") for level in ("basic", "applied")})
        self.assertEqual(len({q.objective for q in active}), 60)
        extra = read_seed(SEED.with_name("knowledge_extension.json"))
        combined = SeedBank(questions=active + extra.questions, sources=self.bank.sources + extra.sources)
        for q in combined.questions:
            with self.subTest(question=q.id):
                self.assertEqual(audit(q, combined, self.today), [])

    def test_pdf_drafts_keep_location_and_ignore_private_pages(self):
        result = leads(_pdf([["1. What is Recall@K?", "What is Recall@K?"]]), self.bank)
        self.assertEqual(len(result["items"]), 2)
        self.assertEqual(result["items"][0], dict(page=1, status="draft", flags=[], content="What is Recall@K?"))
        self.assertIn("duplicate_in_pdf", result["items"][1]["flags"])
        blocked = leads(_pdf([["test@example.test", "What is X?"]]), self.bank)
        self.assertEqual(blocked["blocked_pages"], [1])
        self.assertNotIn("What", json.dumps(blocked))
        with self.assertRaises(DocumentError):
            leads(b"invalid", self.bank)

    def test_audit_and_fail_closed(self):
        self.assertIn("version_or_absolute_claim", screen("最新版本是否一定成功？", self.bank))
        self.assertIn("duplicate:" + self.bank.questions[0].id,
                      screen(self.bank.questions[0].content, self.bank))
        self.assertFalse(any("sensitive" in audit(q, self.bank, self.today)
                             for q in self.bank.questions if "Recall@K" in q.model_dump_json()))
        with self.assertRaises(ValueError):
            promote(self.bank, self.review, self.today + timedelta(days=181))
        self.review.draft.common_errors = self.review.draft.answer_points
        with self.assertRaisesRegex(ValueError, "conflicting_rubric"):
            promote(self.bank, self.review, self.today)

    def test_optional_extension_is_audited_and_can_be_imported_alongside_baseline(self):
        from tempfile import TemporaryDirectory
        from app.kb.store import import_seed, list_questions

        extension = read_seed(SEED.with_name("knowledge_extension.json"))
        self.assertEqual({q.dimension for q in extension.questions}, {"agent", "rag", "backend"})
        for q in extension.questions:
            self.assertEqual(audit(q, extension, self.today), [])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bank.db"
            import_seed(path, self.bank)
            before = list_questions(path)
            import_seed(path, extension)
            import_seed(path, self.bank)
            combined = list_questions(path)
            self.assertEqual(len(combined), len(before) + 3)
            self.assertEqual([row for row in combined if row["id"] in {q["id"] for q in before}], before)

    def test_explicit_review_and_retirement_preserve_original(self):
        approved = promote(self.bank, self.review, self.today)
        self.assertEqual(approved.questions[-1].status, "verified")
        retired = retire(approved, "test-question")
        self.assertEqual(retired.questions[-1].status, "retired")
        self.assertEqual(retired.questions[-1].revision, approved.questions[-1].revision + 1)
        self.assertEqual(len(self.bank.questions), len(retired.questions) - 1)
        self.review.privacy_checked = False
        with self.assertRaises(ValueError):
            promote(self.bank, self.review, self.today)
