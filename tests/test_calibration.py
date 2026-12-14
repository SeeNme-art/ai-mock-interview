import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_live import _fixture, _model_result, SEED, read_seed, validate_labels
from app.services.model_steps import InterviewModel


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = SEED.parents[1] / "evals/calibration.json"
        cls.cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
        cls.bank = {q.id: q for q in read_seed(SEED).questions if q.status == "verified"}

    def test_five_matched_levels_per_topic_with_no_label_in_request(self):
        validate_labels({"core": self.cases, "materials": [], "retrieval": []}, self.bank)
        for task in ("project", "knowledge"):
            group = [case for case in self.cases if case["task_type"] == task]
            self.assertEqual(len({case["question"] for case in group}), 1)
            self.assertEqual([case["level"] for case in group],
                             ["concise", "partial", "misconception", "irrelevant", "unknown"])
            self.assertEqual([case["expected"]["probe"] for case in group],
                             [[False], [True], [True], [False], [False]])
        for case in self.cases:
            gateway = Mock()
            gateway.invoke_json.return_value = {"should_probe": False, "reason": "测试"}
            result = _model_result(case, self.bank, InterviewModel(gateway, max_output_tokens=1200), "s", "o")
            self.assertFalse(result["score"]["valid"])
            self.assertIsNone(result["score"]["output"])
            for call in gateway.invoke_json.call_args_list:
                self.assertNotIn(case["expected"]["review_rule"], call.kwargs["user_prompt"])
                self.assertNotIn("score_ranges", call.kwargs["user_prompt"])

    def test_unlocatable_probe_retries_once_without_echoing_bad_quote(self):
        ctx, _ = _fixture(self.cases[1], self.bank)
        gateway = Mock()
        bad = {"should_probe": True, "reason": "补充", "purpose": "clarify",
               "probe_question": "另一方如何选择下一步？",
               "evidence_refs": [{"exchange_id": "e0", "quote": "PRIVATE-MARK"}]}
        good = {**bad, "evidence_refs": [{"exchange_id": "e0", "quote": "工作流"}]}
        gateway.invoke_json.side_effect = [bad, good]
        self.assertEqual(InterviewModel(gateway, max_output_tokens=1200).propose("s", "o", ctx), good)
        calls = gateway.invoke_json.call_args_list
        self.assertEqual([c.kwargs["attempt_no"] for c in calls], [1, 2])
        self.assertNotIn("PRIVATE-MARK", calls[1].kwargs["system_prompt"])
