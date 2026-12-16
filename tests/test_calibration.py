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
            gateway.invoke_json.return_value = {"answer_state": "complete", "should_probe": False, "reason": "测试"}
            result = _model_result(case, self.bank, InterviewModel(gateway, max_output_tokens=1200), "s", "o")
            self.assertFalse(result["score"]["valid"])
            self.assertIsNone(result["score"]["output"])
            for call in gateway.invoke_json.call_args_list:
                self.assertNotIn(case["expected"]["review_rule"], call.kwargs["user_prompt"])
                self.assertNotIn("score_ranges", call.kwargs["user_prompt"])

    def test_probe_does_not_supply_unseen_answer_clauses(self):
        from dataclasses import replace
        from app.services.probing import ProbeOutputError, _validate_proposal

        ctx, _ = _fixture(self.cases[1], self.bank)
        ctx = replace(ctx, reference_points=("包含无关或重复上下文，应比较证据覆盖和成本",))
        proposal = {"should_probe": True, "reason": "补充", "purpose": "clarify",
                    "probe_question": "请结合无关或重复上下文解释？",
                    "evidence_refs": [{"exchange_id": "e0", "quote": "工作流"}]}
        with self.assertRaises(ValueError):
            _validate_proposal(proposal, ctx)
        with self.assertRaises(ValueError):
            _validate_proposal({**proposal, "probe_question": "你在 e0 回答中指什么？"}, ctx)
        other_turn = replace(ctx, asked_questions=("如何判断无关或重复上下文？", *ctx.asked_questions))
        with self.assertRaises(ProbeOutputError) as error:
            _validate_proposal(proposal, other_turn)
        self.assertEqual(error.exception.diagnostic["reason"], "ANSWER_LEAK")
        current = replace(ctx.exchanges[0], question="如何判断无关或重复上下文？")
        _validate_proposal(proposal, replace(other_turn, exchanges=(current,)))

    def test_project_probe_keeps_current_history_but_excludes_private_context_even_on_retry(self):
        from dataclasses import replace
        from evaluate_live import STRATEGY_SET, frozen_cases

        case = next(c for c in frozen_cases(STRATEGY_SET) if c["id"] == "S19")
        ctx, _ = _fixture(case, self.bank)
        ctx = replace(ctx, objective="PRIVATE_OBJECTIVE", reference_points=("PRIVATE_REFERENCE",),
                      project_field="PRIVATE_UNKNOWN_FIELD", asked_questions=("PRIVATE_PRIOR", *ctx.asked_questions))
        gateway = Mock()
        gateway.invoke_json.side_effect = [{}, {"answer_state": "complete", "should_probe": False, "reason": "测试"}]
        InterviewModel(gateway, max_output_tokens=1200).propose("s", "o", ctx)
        first, retry = gateway.invoke_json.call_args_list
        self.assertEqual(first.kwargs["user_prompt"], retry.kwargs["user_prompt"])
        payload = json.loads(first.kwargs["user_prompt"])
        self.assertEqual(set(payload), {"task_type", "scope", "exchanges"})
        self.assertEqual(payload["task_type"], "project")
        self.assertIn("主问题明确询问", payload["scope"])
        self.assertEqual(payload["exchanges"], [
            {"id": "e0", "round_no": 0, **case["prior_exchanges"][0]},
            {"id": "e1", "round_no": 1, "question": case["question"], "answer": case["answer"]},
        ])
        for call in (first, retry):
            request = call.kwargs["system_prompt"] + call.kwargs["user_prompt"]
            self.assertNotIn("PRIVATE_", request)
            self.assertNotIn("asked_questions", request)
            self.assertNotIn(case["material"], request)

    def test_probe_scope_is_independent_of_eval_labels(self):
        from evaluate_live import STRATEGY_SET, frozen_cases

        case = next(c for c in frozen_cases(STRATEGY_SET) if c["id"] == "S08")
        changed = {**case, "expected": {**case["expected"], "probe": [True],
                                       "score_ranges": {"validation_evidence": [0, 0]}}}
        gateway = Mock()
        gateway.invoke_json.return_value = {"answer_state": "complete", "should_probe": False, "reason": "测试"}
        model = InterviewModel(gateway, max_output_tokens=1200)
        for sample in (case, changed):
            ctx, _ = _fixture(sample, self.bank)
            model.propose("s", "o", ctx)
        first, second = gateway.invoke_json.call_args_list
        self.assertEqual(first, second)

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

    def test_cloud_state_must_support_follow_up(self):
        from app.db.business import SessionError

        ctx, _ = _fixture(self.cases[1], self.bank)
        gateway = Mock()
        model = InterviewModel(gateway, max_output_tokens=1200, retries=0)
        question = {"should_probe": True, "purpose": "clarify", "reason": "补充",
                    "probe_question": "另一方如何选择下一步？",
                    "evidence_refs": [{"exchange_id": "e0", "quote": "工作流"}]}
        for state in ("complete", "off_topic", "exhausted", "unknown", None):
            gateway.invoke_json.return_value = {**question, "answer_state": state}
            with self.assertRaises(SessionError) as error:
                model.propose("s", "o", ctx)
            self.assertEqual(error.exception.code, "OUTPUT_INVALID")
        gateway.invoke_json.return_value = {"answer_state": "off_topic", "should_probe": False, "reason": "无关"}
        self.assertFalse(model.propose("s", "o", ctx)["should_probe"])

    def test_probe_rejections_are_classified_without_echoing_provider_data(self):
        from app.core.telemetry import safe_error
        from app.db.business import SessionError

        case = self.cases[1]
        ref = {"exchange_id": "e0", "quote": case["answer"]}
        valid = {"answer_state": "partial", "should_probe": True, "purpose": "clarify",
                 "reason": "PRIVATE_REASON", "probe_question": "如何选择下一步？", "evidence_refs": [ref]}
        checks = [
            ({"should_probe": "true"}, "schema", "INVALID_FIELD", "should_probe"),
            ({"answer_state": None}, "schema", "MISSING_FIELD", "answer_state"),
            ({"answer_state": "complete"}, "schema", "STATE_CONFLICT", "answer_state"),
            ({"purpose": None}, "schema", "MISSING_FIELD", "purpose"),
            ({"probe_question": None}, "schema", "MISSING_FIELD", "probe_question"),
            ({"evidence_refs": []}, "schema", "MISSING_FIELD", "evidence_refs"),
            ({"should_probe": False}, "schema", "UNEXPECTED_FIELD", "purpose"),
            ({"PRIVATE_KEY": "x"}, "schema", "UNEXPECTED_FIELD", "unknown"),
            ({"evidence_refs": [{**ref, "PRIVATE_KEY": "x"}]}, "schema", "UNEXPECTED_FIELD", "evidence_refs.unknown"),
            ({"evidence_refs": [{"exchange_id": "e0"}]}, "schema", "MISSING_FIELD", "evidence_refs.quote"),
            ({"evidence_refs": [{**ref, "quote": "PRIVATE_QUOTE"}]}, "business", "EVIDENCE_NOT_FOUND", "evidence_refs.quote"),
            ({"evidence_refs": [{**ref, "exchange_id": "private"}]}, "business", "UNKNOWN_EXCHANGE", "evidence_refs.exchange_id"),
            ({"probe_question": "？？"}, "business", "INVALID_QUESTION", "probe_question"),
            ({"probe_question": case["question"]}, "business", "REPEATED_QUESTION", "probe_question"),
            ({"probe_question": "请解释 e0 的依据？"}, "business", "INTERNAL_ID", "probe_question"),
            (SessionError("OUTPUT_INVALID", "PRIVATE_JSON"), "gateway", "INVALID_RESPONSE", "response"),
        ]
        for change, stage, reason, field in checks:
            with self.subTest(reason=reason, field=field):
                gateway = Mock()
                output = {**valid, **change} if isinstance(change, dict) else change
                gateway.invoke_json.side_effect = [output, {}]
                model = InterviewModel(gateway, max_output_tokens=1200, retries=0)
                probe = _model_result(case, self.bank, model, "s", "o")["probe"]
                self.assertEqual(probe["diagnostic"], {"stage": stage, "reason": reason, "field": field})
                self.assertEqual((probe["error"], probe["reason"]), ("OUTPUT_INVALID", "invalid_proposal"))
                self.assertFalse(probe["valid"] or probe["acceptable"])
                self.assertNotIn("PRIVATE", str(probe))
                self.assertEqual(safe_error("PROBE_" + reason), "PROBE_" + reason)

    def test_probe_requires_current_evidence_and_does_not_diagnose_provider_outage_as_validation(self):
        from evaluate_live import STRATEGY_SET, frozen_cases
        from app.db.business import SessionError

        case = next(c for c in frozen_cases(STRATEGY_SET) if c["id"] == "S19")
        old = {"exchange_id": "e0", "quote": case["prior_exchanges"][0]["answer"]}
        proposal = {"answer_state": "partial", "should_probe": True, "purpose": "clarify",
                    "reason": "补充", "probe_question": "如何检查修复结果？", "evidence_refs": [old]}
        gateway = Mock()
        gateway.invoke_json.side_effect = [proposal, {}, SessionError("MODEL_UNAVAILABLE", "PRIVATE"), {}]
        model = InterviewModel(gateway, max_output_tokens=1200, retries=0)
        first = _model_result(case, self.bank, model, "s", "o")["probe"]
        self.assertEqual(first["diagnostic"]["reason"], "MISSING_LATEST")
        second = _model_result(case, self.bank, model, "s", "o")["probe"]
        self.assertEqual((second["reason"], second["diagnostic"]), ("provider_unavailable", {}))

    def test_rewording_and_preamble_do_not_create_a_new_follow_up(self):
        from app.services.probing import _repeated_question

        old = ("你人工核对了哪些数据来确认没丢任务？",)
        self.assertTrue(_repeated_question("你说“只做过一次人工检查”，你人工核对了哪些数据来确认没丢任务？", old))
        self.assertTrue(_repeated_question("你人工核对了哪些具体数据来确认没丢任务？", old))
        self.assertFalse(_repeated_question("你人工发现丢失后，怎样避免再次丢失任务？", old))
        self.assertFalse(_repeated_question("你会怎么验证重试上限设为 5 时的结果？",
                                            ("你会怎么验证重试上限设为 2 时的结果？",)))

    def test_new_cases_are_frozen_balanced_and_labels_are_private(self):
        from evaluate_live import STRATEGY_SET, frozen_cases
        from collections import Counter

        cases = frozen_cases(STRATEGY_SET)
        validate_labels({"core": cases, "materials": [], "retrieval": []}, self.bank)
        old = {c["answer"] for c in frozen_cases()}
        self.assertEqual(Counter(c["split"] for c in cases), {"debug": 10, "holdout": 10})
        self.assertFalse(old.intersection(c["answer"] for c in cases))
        self.assertEqual(sum(bool(c["prior_exchanges"]) for c in cases), 6)
        for case in cases:
            ctx, _ = _fixture(case, self.bank)
            self.assertEqual(ctx.objective, ctx.exchanges[0].question)
            gateway = Mock()
            gateway.invoke_json.return_value = {"answer_state": "complete", "should_probe": False, "reason": "测试"}
            _model_result(case, self.bank, InterviewModel(gateway, max_output_tokens=1200, retries=0), "s", "o")
            for call in gateway.invoke_json.call_args_list:
                prompt = call.kwargs["user_prompt"]
                self.assertNotIn(case["expected"]["review_rule"], prompt)
                self.assertNotIn("score_ranges", prompt)
                self.assertNotIn('"level"', prompt)

    def test_validation_review_covers_frozen_project_cases_without_changing_ranges(self):
        from evaluate_live import DATASET, STRATEGY_SET, frozen_cases

        review = json.loads((DATASET.parent / "validation_evidence_review.json").read_bytes())
        source = json.loads((DATASET.parent / "strategy.json").read_bytes())
        self.assertEqual(review["source"], source["version"])
        projects = {c["id"]: c for c in frozen_cases(STRATEGY_SET) if c["task_type"] == "project"}
        self.assertEqual(review["cases"].keys(), projects.keys())
        self.assertEqual({r["anchor"] for r in review["cases"].values()}, set(range(5)))
        for case_id, entry in review["cases"].items():
            with self.subTest(case=case_id):
                low, high = projects[case_id]["expected"]["score_ranges"]["validation_evidence"]
                self.assertIn(entry["anchor"], range(low, high + 1))
                self.assertTrue(entry["reason"].strip())

    def test_evidence_boundaries_preserve_scores_and_keep_labels_out_of_requests(self):
        from evaluate_live import STRATEGY_SET, frozen_cases

        cases = {c["id"]: c for c in frozen_cases(STRATEGY_SET)}
        # Synthetic outputs exercise the evaluator, not the model's semantic judgment.
        for case_id, value, accepted in (("S13", 1, True), ("S13", 2, False),
                                          ("S19", 2, True), ("S19", 0, False)):
            with self.subTest(case=case_id, value=value):
                case = cases[case_id]
                gateway = Mock()
                gateway.invoke_json.side_effect = [
                    {"answer_state": "exhausted", "should_probe": False, "reason": "模拟收尾"},
                    {"dimensions": {
                        "implementation_ownership": {"value": 2, "reason": "说明本人动作", "evidence": [
                            {"exchange_id": "e0", "quote": case["prior_exchanges"][0]["answer"]}]},
                        "validation_evidence": {"value": value, "reason": "模拟证据评价", "evidence": [
                            {"exchange_id": "e1", "quote": case["answer"]}]},
                    }},
                ]
                model = InterviewModel(gateway, max_output_tokens=1200, retries=0)
                score = _model_result(case, self.bank, model, "s", "o")["score"]
                self.assertTrue(score["valid"])
                self.assertEqual(score["acceptable"], accepted)
                self.assertEqual(score["output"]["dimensions"]["validation_evidence"]["value"], value)
                probe, evaluation = gateway.invoke_json.call_args_list
                prompt = evaluation.kwargs["system_prompt"]
                self.assertIn("1分：只说检查过", prompt)
                self.assertIn("2分：有具体检查对象", prompt)
                self.assertIn("失败条件与现象", prompt)
                self.assertNotIn("validation_evidence", probe.kwargs["system_prompt"])
                self.assertNotIn(case_id, prompt + evaluation.kwargs["user_prompt"])

    def test_repeated_answer_does_not_support_second_probe(self):
        from dataclasses import replace
        from app.services.probing import _validate_proposal

        ctx, _ = _fixture(self.cases[1], self.bank)
        current = replace(ctx.exchanges[0], id="e1", round_no=1, question="另一方如何选工具？")
        ctx = replace(ctx, exchanges=(*ctx.exchanges, current))
        proposal = {"answer_state": "partial", "should_probe": True, "purpose": "deepen",
                    "reason": "继续", "probe_question": "还可以说一下具体限制吗？",
                    "evidence_refs": [{"exchange_id": "e1", "quote": current.answer}]}
        with self.assertRaisesRegex(ValueError, "没有新线索"):
            _validate_proposal(proposal, ctx)

    def test_zero_still_requires_grounding_and_task_anchors_are_separate(self):
        from app.services.evaluation import complete_model_assessment, validate_evaluation_response
        from app.services.scoring import AssessmentOutputError

        for task in ("project", "knowledge"):
            case = next(c for c in self.cases if c["task_type"] == task and c["level"] == "irrelevant")
            _, ctx = _fixture(case, self.bank)
            gateway = Mock()
            item = {"value": 0, "reason": "没有回应问题", "evidence": []}
            output = {"dimensions": dict.fromkeys(case["expected"]["score_ranges"], item)}
            gateway.invoke_json.return_value = output
            model = InterviewModel(gateway, max_output_tokens=1200, retries=0)
            with self.assertRaises(AssessmentOutputError):
                model.evaluate("s", "o", ctx)
            prompt = gateway.invoke_json.call_args.kwargs["system_prompt"]
            self.assertEqual("implementation_ownership" in prompt, task == "project")
            item["evidence"] = [{"exchange_id": "e0", "quote": case["answer"]}]
            score = validate_evaluation_response(ctx, complete_model_assessment(ctx, output))
            self.assertTrue(all(v == 0 for _, v in score.dimension_values))

    def test_unlocatable_probe_retries_once_without_echoing_bad_quote(self):
        ctx, _ = _fixture(self.cases[1], self.bank)
        gateway = Mock()
        bad = {"answer_state": "partial", "should_probe": True, "reason": "补充", "purpose": "clarify",
               "probe_question": "另一方如何选择下一步？",
               "evidence_refs": [{"exchange_id": "e0", "quote": "PRIVATE-MARK"}]}
        good = {**bad, "evidence_refs": [{"exchange_id": "e0", "quote": "工作流"}]}
        gateway.invoke_json.side_effect = [bad, good]
        self.assertEqual(InterviewModel(gateway, max_output_tokens=1200).propose("s", "o", ctx), good)
        calls = gateway.invoke_json.call_args_list
        self.assertEqual([c.kwargs["attempt_no"] for c in calls], [1, 2])
        self.assertNotIn("reference_points", calls[0].kwargs["user_prompt"])
        self.assertNotIn("PRIVATE-MARK", calls[1].kwargs["system_prompt"])
