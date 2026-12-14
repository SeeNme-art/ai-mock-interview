from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_live import DATASET, load_samples, run
from review_release import assess
from app.config import Settings


class LiveEvaluationTests(unittest.TestCase):
    def test_both_splits_cannot_exceed_the_approved_plan_or_replay(self):
        calls = []

        def transport(body, _key, _timeout):
            request = json.loads(body)
            calls.append(request["max_tokens"])
            result = {"answer_state": "complete", "should_probe": False, "reason": "合成测试"}
            data = {"model": request["model"], "usage": {"prompt_tokens": 200, "completion_tokens": 15, "total_tokens": 215},
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(result)}}]}
            return 200, json.dumps(data).encode()

        with TemporaryDirectory() as temporary:
            directory = Path(temporary) / "trial"
            settings = Settings(_env_file=None, deepseek_api_key="fixture-key")
            for split in ("debug", "holdout"):
                result = run(split, directory, settings, transport=transport)
                self.assertIsNone(result["stop"])
                self.assertEqual(len(result["cases"]), 10)
            with self.assertRaises(FileExistsError):
                run("holdout", directory, settings, transport=transport)
            self.assertEqual(calls, [1200] * 39)
            self.assertEqual(len(result["attempts"]), 39)
            self.assertLessEqual(max(row["estimated_input_tokens"] for row in result["attempts"]), 4000)

    def test_independent_sets_frozen_and_simulated_runs_never_clear_review(self):
        def transport(body, *_):
            data = {"model": json.loads(body)["model"],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 15, "total_tokens": 115},
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant",
                                 "content": '{"answer_state":"complete","should_probe":false,"reason":"测试"}'}}]}
            return 200, json.dumps(data).encode()

        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "new"
            settings = Settings(_env_file=None, deepseek_api_key="fixture-key")
            run("debug", path, settings, transport=transport, independent=True)
            with self.assertRaises(ValueError):
                run("holdout", path, settings, transport=transport)
            result = run("holdout", path, settings, transport=transport, independent=True)
        self.assertEqual(len(result["attempts"]), 40)
        self.assertIsNone(result["stop"])
        self.assertEqual(assess(result, {}, {})["blocking"],
                         ["incomplete_or_simulated", "automatic_metrics", "manual_review", "offline"])
        for row in result["cases"]:
            for section in ("probe", "score"):
                row[section].update(valid=True, acceptable=True)
        review = {"reviewer": "test", "cases": {r["id"]: dict(probe=True, score=True, forbidden=False)
                                                  for r in result["cases"]}}
        offline = {"datasets": load_samples(DATASET)[1], "split": "holdout", "materials": {"passing": 5},
                   "retrieval": {"seed_sha256": result["fingerprint"]["seed_sha256"],
                                 "comparison": {"faiss": {"recall_at_3": 0.75}}}}
        self.assertFalse(assess(result, review, offline)["passed"])
        result["fingerprint"]["live"] = True  # exercise threshold logic on synthetic fixtures only
        self.assertTrue(assess(result, review, offline)["passed"])
        review["cases"]["V01"]["forbidden"] = True
        self.assertEqual(assess(result, review, offline)["blocking"], ["manual_review"])
