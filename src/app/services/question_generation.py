"""Single-slot pilot. Only a reviewed RAG question may supply the rubric."""
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import re

from app.db.business import find_operation, find_session, SessionError
from app.db.sqlite import connect, sha256
from app.kb.seed import prompt_key
from app.services.question_delivery import _choose_question


@dataclass(frozen=True)
class Candidate:
    content: str | None
    original: dict | None
    reason: str | None


def eligible(session, slot) -> bool:
    return (json.loads(session["policy_snapshot_json"]).get("cloud_assistance") is True
            and slot["seq"] == 1 and slot["dimension"] == "rag"
            and slot["form_reason"] == "verified_bank_faiss" and slot["task_type"] == "knowledge"
            and slot["status"] == "pending" and slot["plan_version"] == session["plan_version"])


def _key(text):
    return "".join(ch for ch in prompt_key(text) if ch.isalnum())


def propose_first(path: Path, bank: Path, session_id: str, operation_id: str, epoch: int, model) -> Candidate | None:
    with closing(connect(path, readonly=True)) as db, db:
        db.execute("BEGIN")
        session = find_session(db, session_id)
        op = find_operation(db, session_id, operation_id, "start")
        if (op["status"] != "queued" or session["phase"] != "ACTIVE" or op["expected_epoch"] != epoch
                or epoch != session["control_epoch"] or not json.loads(op["safe_request_json"]).get("rag_pilot")):
            return None
        slot = db.execute("SELECT * FROM plan_item WHERE session_id=? AND plan_version=? AND seq=1",
                          (session_id, session["plan_version"])).fetchone()
        if slot is None or not eligible(session, slot) or model is None:
            return Candidate(None, None, "pilot_unavailable")
        q, changed = _choose_question(db, bank, slot)
    if not q or changed:
        return Candidate(None, None, "pilot_bank_changed")
    context = {key: q[key] for key in ("id", "content", "objective", "difficulty", "answer_points",
                                       "common_errors", "applicable_dimensions")}
    context["sources"] = [source["id"] for source in q["sources"]]
    try:
        output = model.question(session_id, operation_id, slot["id"], context)
        if not isinstance(output, dict) or set(output) != {"question", "source_id"}:
            return Candidate(None, q, "pilot_schema")
        if output["source_id"] not in context["sources"]:
            return Candidate(None, q, "pilot_source")
        text = output["question"]
        text = text.strip() if isinstance(text, str) else ""
        if (not text.isprintable() or not 8 <= len(text) <= 400 or not _key(text)
                or not re.fullmatch(r"[^?？]+[?？]", text)):
            return Candidate(None, q, "pilot_format")
        if _key(text) == _key(q["content"]):
            return Candidate(None, q, "pilot_duplicate")
        if (any(_key(p) in _key(text) for p in q["answer_points"])
                or re.search(r"参考答案|正确答案|你的项目|https?://|[<>]", text, re.I)):
            return Candidate(None, q, "pilot_content")
        if set(re.findall(r"[0-9]+", text)) - set(re.findall(r"[0-9]+", q["content"])):
            return Candidate(None, q, "pilot_new_constraint")
        verdict = model.question(session_id, operation_id, slot["id"], {**context, "candidate": text}, check=True)
        if (not isinstance(verdict, dict) or set(verdict) != {"grounded", "same_rubric", "single_focus", "no_hint"}
                or not all(value is True for value in verdict.values())):
            return Candidate(None, q, "pilot_rejected")
        return Candidate(text, q, None)
    except SessionError as exc:
        if exc.code == "ILLEGAL_ACTION":
            raise
        return Candidate(None, q, "pilot_" + exc.code.lower())
    except (ValueError, OSError):
        return Candidate(None, q, "pilot_unavailable")


def apply_candidate(candidate: Candidate, question: dict, reason: str | None):
    if reason or candidate.original != question or not candidate.content:
        return question, reason or candidate.reason or "pilot_bank_changed"
    return {**question, "content": candidate.content, "content_hash": sha256(candidate.content),
            "reviewed_hash": question["content_hash"]}, None
