"""List unknown calls or reconcile one using independently verified usage."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from app.services.budget import Usage, read_budget, settle_call


def reconcile(path, session, call=None, tokens=None):
    unknown = {item["id"]: item for item in read_budget(path, session)["attempts"]
               if item["status"] == "usage_unknown"}
    if call is not None:
        if call not in unknown or tokens is None:
            raise ValueError("需要本场未确认调用及已核对的用量")
        settle_call(path, session, call, Usage(*tokens))
        del unknown[call]
    return [{key: item[key] for key in ("id", "started_at", "role", "reserved_nanos")} for item in unknown.values()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("session")
    parser.add_argument("--call")
    parser.add_argument("--verified-tokens", nargs=3, type=int, metavar=("INPUT", "OUTPUT", "CACHED"))
    args = parser.parse_args()
    if bool(args.call) != bool(args.verified_tokens):
        parser.error("结算需同时指定调用和已核对的输入、输出、缓存 token 数")
    print(json.dumps(reconcile(args.db, args.session, args.call, args.verified_tokens), indent=2))
