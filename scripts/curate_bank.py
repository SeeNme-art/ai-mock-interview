"""Screen questions offline. Explicitly reviewed changes go to a new seed file only."""
import argparse
from datetime import date
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from app.kb.curation import Review, audit, leads, promote, retire
from app.kb.seed import read_seed
from app.services.document_text import MAX_DOCUMENT_BYTES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, default=ROOT / "data/seeds/knowledge_questions.json")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("audit")
    for action in ("extract", "promote", "retire"):
        sub = actions.add_parser(action)
        sub.add_argument("input", type=str if action == "retire" else Path)
        sub.add_argument("output", type=Path)
    args = parser.parse_args()
    today = date.today()
    try:
        bank = read_seed(args.seed)
        if args.action == "audit":
            print(json.dumps({q.id: audit(q, bank, today) for q in bank.questions if q.status == "verified"},
                             ensure_ascii=False, indent=2))
            return 0
        if args.action == "extract":
            with args.input.open("rb") as stream:
                result = leads(stream.read(MAX_DOCUMENT_BYTES + 1), bank)
        elif args.action == "promote":
            record = Review.model_validate_json(args.input.read_bytes())
            result = promote(bank, record, today).model_dump(mode="json")
        else:
            result = retire(bank, args.input).model_dump(mode="json")
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    except (OSError, ValueError) as error:
        print(f"操作未完成，检查文件、来源与审核字段（{getattr(error, 'code', type(error).__name__)}）", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
