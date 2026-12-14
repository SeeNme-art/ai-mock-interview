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

    def test_project_structure_repairs_preserve_evidence_and_reject_conflicts(self):
        from app.services.evaluation import complete_model_assessment, validate_evaluation_response
        from app.services.scoring import AssessmentOutputError

        case = next(c for c in self.cases if c["task_type"] == "project")
        _, ctx = _fixture(case, self.bank)
        item = {"value": 2, "reason": "部分覆盖", "evidence_absence_reason": " ",
                "evidence": [{"exchange_id": "e0", "quote": case["answer"]}]}
        dims = dict.fromkeys(case["expected"]["score_ranges"], item)
        dims["uncertainties"] = [{"type": "verification", "message": "需复核"}]
        fixed = complete_model_assessment(ctx, {"dimensions": dims})
        self.assertEqual(fixed["uncertainties"], dims["uncertainties"])
        validate_evaluation_response(ctx, fixed)
        self.assertEqual(item["evidence_absence_reason"], " ")
        for value in ({"dimensions": dims, "uncertainties": []},
                      {"dimensions": {**dims, "uncertainties": "invalid"}},
                      {"dimensions": {**dims, "validation_evidence": {**item, "evidence": []}}}):
            with self.assertRaises(AssessmentOutputError):
                complete_model_assessment(ctx, value)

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

    def test_probe_does_not_supply_unseen_answer_clauses(self):
        from dataclasses import replace
        from app.services.probing import _validate_proposal

        ctx, _ = _fixture(self.cases[1], self.bank)
        ctx = replace(ctx, reference_points=("包含无关或重复上下文，应比较证据覆盖和成本",))
        proposal = {"should_probe": True, "reason": "补充", "purpose": "clarify",
                    "probe_question": "请结合无关或重复上下文解释？",
                    "evidence_refs": [{"exchange_id": "e0", "quote": "工作流"}]}
        with self.assertRaises(ValueError):
            _validate_proposal(proposal, ctx)
        with self.assertRaises(ValueError):
            _validate_proposal({**proposal, "probe_question": "你在 e0 回答中指什么？"}, ctx)
        known = replace(ctx, asked_questions=("如何判断无关或重复上下文？",))
        _validate_proposal(proposal, known)

    def test_compare_live_rejects_changed_labels_and_reports_each_regression(self):
        from compare_live import compare

        passed = {"valid": True, "acceptable": True}
        missed = {"valid": True, "acceptable": False}
        a = {"id": "a", "probe": passed, "score": missed}
        b = {"id": "b", "probe": missed, "score": passed}
        fp = dict.fromkeys(("live", "labels", "price", "limits", "gate_version", "seed_sha256", "gates_sha256"), 1)
        before = {"split": "debug", "cases": [a, b], "stop": None, "fingerprint": fp}
        after = {**before, "cases": [dict(b, score=missed), dict(a, score=passed)]}
        diff = compare(before, after)["changes"]["score_acceptable"]
        self.assertEqual(diff["regressed"], ["b"])
        self.assertEqual(diff["improved"], ["a"])
        for changed in ({"cases": [a, a]}, {"stop": "budget"}, {"fingerprint": {**fp, "labels": 2}}):
            with self.assertRaises(ValueError):
                compare(before, {**after, **changed})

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
        self.assertNotIn("reference_points", calls[0].kwargs["user_prompt"])
        self.assertNotIn("PRIVATE-MARK", calls[1].kwargs["system_prompt"])
