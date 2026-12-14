"""Reconcile a locked live trial, independent per-case review and an offline report."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from evaluate_live import DATASET, GATES, NEW_SETS, SEED, frozen_cases, load_samples


def assess(result: dict, review: dict, offline: dict) -> dict:
    gates = json.loads(GATES.read_bytes())
    limits = gates["holdout"]
    expected = [c["id"] for c in frozen_cases() if c["split"] == "holdout"]
    cases = result["cases"]
    fp = result["fingerprint"]
    flags = []
    if (result["split"] != "holdout" or result["stop"] or not fp["live"]
            or fp["labels"] != NEW_SETS or fp["gates_sha256"] != sha256(GATES.read_bytes()).hexdigest()
            or fp["seed_sha256"] != sha256(SEED.read_bytes()).hexdigest()
            or [row["id"] for row in cases] != expected or len(expected) != 10):
        flags.append("incomplete_or_simulated")
    attempts = result["attempts"]
    steps = {f"{c['id']}-{step}" for c in frozen_cases() for step in ("decide_follow_up", "evaluate_answer")}
    if (len(attempts) != len(steps) or {a["step_key"] for a in attempts} != steps
            or any(a["status"] != "settled" for a in attempts)
            or result["ledger"]["reserved_nanos"] or result["ledger"]["spent_nanos"] > gates["trial"]["budget_nanos"]
            or result["ledger"]["spent_nanos"] != sum(a["actual_nanos"] for a in attempts)):
        flags.append("ledger")
    metrics = {f"{section}_{key}": sum(row[section][key] is True for row in cases)
               for section in ("probe", "score") for key in ("valid", "acceptable")}
    if any(value < limits[name + "_min"] for name, value in metrics.items()):
        flags.append("automatic_metrics")
    checks = review.get("cases", {})
    if (not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip() or set(checks) != set(expected)
            or any(checks[i].get("forbidden") is not False or
                   any(type(checks[i].get(key)) is not bool for key in ("score", "probe")) for i in expected)
            or any(sum(row[section]["acceptable"] and checks[row["id"]].get(section) is True
                       for row in cases if row["id"] in checks) < limits[section + "_acceptable_min"]
                   for section in ("probe", "score"))):
        flags.append("manual_review")
    retrieval = offline.get("retrieval") or {}
    if (offline.get("split") != "holdout" or offline.get("datasets") != load_samples(DATASET)[1]
            or retrieval.get("seed_sha256") != fp["seed_sha256"]
            or (retrieval.get("comparison", {}).get("faiss", {}).get("recall_at_3") or 0)
            < limits["retrieval_recall_at_3_min"]
            or offline.get("materials", {}).get("passing", 0) < limits["materials_min"]):
        flags.append("offline")
    return {"passed": not flags, "blocking": flags, "metrics": metrics}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("offline_report", type=Path)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    raw = (args.directory / "holdout.json").read_bytes()
    review = json.loads(args.review.read_bytes())
    if review.get("holdout_sha256") != sha256(raw).hexdigest():
        parser.error("复核文件没有绑定本次结果")
    verdict = assess(json.loads(raw), review, json.loads(args.offline_report.read_bytes()))
    print(json.dumps(verdict, indent=2))
    return int(not verdict["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
