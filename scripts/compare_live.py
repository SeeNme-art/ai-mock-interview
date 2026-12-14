"""Compare two completed evaluate_live runs offline without exporting answer text."""
import argparse
import json
from pathlib import Path


def compare(before: dict, after: dict) -> dict:
    def index(run):
        rows = {row["id"]: row for row in run["cases"]}
        if run["stop"] is not None or not rows or len(rows) != len(run["cases"]):
            raise ValueError("需要完整且无重复的试测结果")
        return rows

    old, new = index(before), index(after)
    if before["split"] != after["split"] or old.keys() != new.keys():
        raise ValueError("分组或样例编号不同")
    for key in ("live", "labels", "price", "limits", "gate_version", "seed_sha256", "gates_sha256"):
        if before["fingerprint"][key] != after["fingerprint"][key]:
            raise ValueError(f"试测条件不同 {key}")
    changes = {}
    for section in ("probe", "score"):
        for metric in ("valid", "acceptable"):
            def passed(rows):
                return {key for key, item in rows.items() if item[section][metric] is True}

            left, right = passed(old), passed(new)
            changes[f"{section}_{metric}"] = {
                "before": len(left), "after": len(right), "improved": sorted(right - left),
                "regressed": sorted(left - right), "still_failed": sorted(old.keys() - (left | right)),
            }
    return {"split": after["split"], "count": len(new), "changes": changes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.before.read_text(encoding="utf-8")),
                             json.loads(args.after.read_text(encoding="utf-8"))), indent=2))
