"""Validate an offline follow-up proposal and commit a single decision."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from difflib import SequenceMatcher
import json
import re
from pathlib import Path
import sqlite3
from typing import Callable
from unicodedata import normalize
from uuid import uuid4

from pydantic import ValidationError

from app.db.business import SessionError, check_business_schema, find_operation, find_session
from app.db.sqlite import canonical_json, connect
from app.schemas.probing import ProbeProposal
from app.schemas.scoring import EvidenceRef, TaskType
from app.services.answers import ExchangeRecord, read_exchanges
from app.services.scoring import AssessmentOutputError, locate_evidence

STEP = "decide_follow_up"
MAX_PROBES = 2


class ProbeOutputError(SessionError):
    """Keep the public error code stable. Only persist fixed diagnostic labels."""

    def __init__(self, stage: str, reason: str, field: str, message: str = "追问内容未通过校验"):
        super().__init__("OUTPUT_INVALID", message)
        self.diagnostic = {"stage": stage, "reason": reason, "field": field}


def _schema_failure(exc: ValidationError) -> ProbeOutputError:
    # Pydantic locations can contain arbitrary model-supplied keys, even with hide_input_in_errors.
    error = exc.errors(include_input=False, include_url=False)[0]
    reason = {"missing": "MISSING_FIELD", "probe_missing": "MISSING_FIELD",
              "extra_forbidden": "UNEXPECTED_FIELD", "probe_unexpected": "UNEXPECTED_FIELD",
              "state_conflict": "STATE_CONFLICT"}.get(error["type"], "INVALID_FIELD")
    loc = error["loc"]
    field = loc[0] if loc else error.get("ctx", {}).get("field", "proposal")
    if field not in ProbeProposal.model_fields:
        field = "unknown" if loc else "proposal"
    elif field == "evidence_refs" and len(loc) == 3:
        field += "." + (loc[2] if loc[2] in EvidenceRef.model_fields else "unknown")
    return ProbeOutputError("schema", reason, field)


def probe_diagnostic(exc: SessionError) -> dict[str, str]:
    if isinstance(exc, ProbeOutputError):
        return exc.diagnostic
    # A gateway rejection can precede JSON validation. Do not guess the failing field.
    return {"stage": "gateway", "reason": "INVALID_RESPONSE", "field": "response"}


@dataclass(frozen=True)
class ProbeContext:
    turn_id: str
    objective: str = field(repr=False)
    exchanges: tuple[ExchangeRecord, ...]
    asked_questions: tuple[str, ...] = field(repr=False)
    reference_points: tuple[str, ...] = field(repr=False)
    task_type: TaskType
    project_field: str | None = None


DemoProposer = Callable[[ProbeContext], object]


def _compare_text(value: str) -> str:
    return "".join(char for char in normalize("NFKC", value).casefold() if char.isalnum())


def _question_core(question: str) -> str:
    # A quoted preamble is not a new question. Keep quotes inside the actual question.
    body = re.sub(r'^(?:你|按你|根据你)[^？?。]{0,24}?[“「"]([^”」"]+)[”」"][，,：:\s]*', "", question)
    return _compare_text(body or question)


def _repeated_question(question: str, asked: tuple[str, ...]) -> bool:
    key = _compare_text(question)
    core = _question_core(question)
    for old in asked:
        previous = _question_core(old)
        if key == _compare_text(old) or (core and core == previous):
            return True
        # Restrict fuzzy matching to long, almost identical prompts. A change in
        # an identifier or numeric boundary may be the entire point of a probe.
        if min(len(core), len(previous)) >= 14 and re.findall(r"[a-z0-9]+", core) == re.findall(r"[a-z0-9]+", previous):
            if SequenceMatcher(None, core, previous, autojunk=False).ratio() >= 0.88:
                return True
    return False


def _validate_proposal(value: object, context: ProbeContext) -> ProbeProposal:
    try:
        proposal = ProbeProposal.model_validate(value)
    except ValidationError as exc:
        raise _schema_failure(exc) from None
    answers = {exchange.id: exchange.answer for exchange in context.exchanges if exchange.answer is not None}
    evidence = []
    for ref in proposal.evidence_refs:
        if ref.exchange_id not in answers:
            raise ProbeOutputError("business", "UNKNOWN_EXCHANGE", "evidence_refs.exchange_id")
        try:
            evidence.append(locate_evidence(ref, answers))
        except AssessmentOutputError:
            raise ProbeOutputError("business", "EVIDENCE_NOT_FOUND", "evidence_refs.quote") from None
    if proposal.should_probe:
        if not any(ref.exchange_id == context.exchanges[-1].id for ref in evidence):
            raise ProbeOutputError("business", "MISSING_LATEST", "evidence_refs.exchange_id")
        latest = context.exchanges[-1]
        if latest.round_no and any(_compare_text(latest.answer) == _compare_text(old.answer)
                                   for old in context.exchanges[:-1] if old.answer):
            raise ProbeOutputError("business", "REPEATED_ANSWER", "should_probe", "重复提交的回答没有新线索")
        question = proposal.probe_question
        key = _compare_text(question)
        if not key or not question.isprintable():
            raise ProbeOutputError("business", "INVALID_QUESTION", "probe_question")
        if _repeated_question(question, context.asked_questions):
            raise ProbeOutputError("business", "REPEATED_QUESTION", "probe_question")
        if any(re.search(r"(?<![a-zA-Z0-9_])" + re.escape(item.id) + r"(?![a-zA-Z0-9_])", question)
               for item in context.exchanges):
            raise ProbeOutputError("business", "INTERNAL_ID", "probe_question")
        # Other turns are only for deduplication. They cannot make a hidden answer clause public here.
        visible = [_compare_text(text) for e in context.exchanges for text in (e.question, e.answer) if text]
        for point in map(_compare_text, context.reference_points):
            if point and point in key:
                raise ProbeOutputError("business", "ANSWER_LEAK", "probe_question")
            # Block copied clauses, while allowing the interviewer to quote the candidate.
            for i in range(len(point) - 6):
                phrase = point[i:i + 7]
                if phrase in key and not any(phrase in known for known in visible):
                    raise ProbeOutputError("business", "ANSWER_LEAK", "probe_question")
    return proposal.model_copy(update={"evidence_refs": evidence})


def _load_work(db: sqlite3.Connection, session_id: str, operation_id: str, epoch: int) -> tuple[ProbeContext | None, dict | None]:
    check_business_schema(db)
    session = find_session(db, session_id)
    operation = find_operation(db, session_id, operation_id, "answer")
    saved = db.execute("SELECT result_json FROM operation_step WHERE operation_id=? AND step_key=?",
                       (operation_id, STEP)).fetchone()
    if saved is not None:
        return None, json.loads(saved["result_json"])["refs"]
    if (session["phase"] != "ACTIVE" or operation["status"] != "queued"
            or session["control_epoch"] != epoch or operation["expected_epoch"] != epoch):
        raise SessionError("ILLEGAL_ACTION", "回答处理操作已失效，请读取当前进度")
    request = json.loads(operation["safe_request_json"])
    turn = db.execute("SELECT * FROM turn WHERE id=? AND session_id=? AND state='processing'",
                      (request["turn_id"], session_id)).fetchone()
    if turn is None:
        raise SessionError("ILLEGAL_ACTION", "没有与该操作匹配的待处理题目")
    exchanges = read_exchanges(db, turn["id"])
    if (not exchanges or exchanges[-1].id != request["exchange_id"] or any(item.answer is None for item in exchanges)
            or [item.round_no for item in exchanges] != list(range(turn["probe_count"] + 1))):
        raise SessionError("ILLEGAL_ACTION", "问答轮次与已保存操作不一致")
    asked = tuple(row[0] for row in db.execute("""SELECT e.question_text FROM exchange e JOIN turn t ON t.id=e.turn_id
                                                 WHERE t.session_id=? ORDER BY t.id,e.round_no""", (session_id,)))
    question = json.loads(turn["question_snapshot_json"])
    rubric = json.loads(turn["rubric_snapshot_json"])
    reference = tuple(rubric.get("answer_points", ())) + tuple(rubric.get("acceptable_alternatives", ()))
    return ProbeContext(turn["id"], question["objective"], exchanges, asked, reference,
                        task_type=turn["task_type"], project_field=question.get("project_field")), None


def _decide(context: ProbeContext, proposer: DemoProposer | None, *,
            diagnostic: dict[str, str] | None = None) -> tuple[ProbeProposal | None, str, str | None]:
    if context.exchanges[-1].round_no >= MAX_PROBES:
        return None, "round_limit", None
    if proposer is None:
        raise SessionError("CONFIGURATION_ERROR", "本批需显式提供本地追问样例才能处理未达上限的轮次")
    try:
        proposal = _validate_proposal(proposer(context), context)
    except SessionError as exc:
        if exc.code in {"BUDGET_EXHAUSTED", "TURN_BUDGET_EXHAUSTED"}:
            return None, "probe_budget_exhausted", exc.code
        if exc.code in {"MODEL_UNAVAILABLE", "MODEL_REQUEST_REJECTED", "CALL_ALREADY_RECORDED",
                        "CLOUD_BUDGET_MISMATCH", "BUDGET_NOT_CONFIGURED", "INPUT_TOO_LARGE", "USAGE_OVER_PLAN"}:
            return None, "provider_unavailable", exc.code
        if exc.code == "OUTPUT_INVALID":
            if diagnostic is not None:
                diagnostic.update(probe_diagnostic(exc))
            return None, "invalid_proposal", exc.code
        raise
    except OSError:
        return None, "provider_unavailable", "MODEL_UNAVAILABLE"
    except ValueError:
        if diagnostic is not None:
            diagnostic.update(stage="proposer", reason="INVALID_PROPOSAL", field="proposal")
        return None, "invalid_proposal", "OUTPUT_INVALID"
    return proposal, "probe" if proposal.should_probe else "no_probe", None


def process_answer(path: Path, session_id: str, operation_id: str, epoch: int, proposer: DemoProposer | None, *,
                   model_version: str = "local-demo-v1") -> dict:
    with closing(connect(path, readonly=True)) as db, db:
        db.execute("BEGIN")
        context, saved = _load_work(db, session_id, operation_id, epoch)
    if saved is not None:
        return {key: saved[key] for key in ("turn_id", "exchange_id")}
    diagnostic = {}
    proposal, reason_code, error_code = _decide(context, proposer, diagnostic=diagnostic)

    with closing(connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        current, saved = _load_work(db, session_id, operation_id, epoch)
        if saved is not None:
            return {key: saved[key] for key in ("turn_id", "exchange_id")}
        if current != context:
            raise SessionError("ILLEGAL_ACTION", "问答已更新，请读取当前进度")
        decision = "score_pending"
        exchange_id = context.exchanges[-1].id
        result = {}
        if proposal is not None:
            detail = {"reason": proposal.reason, "evidence_refs": [ref.model_dump() for ref in proposal.evidence_refs]}
            if proposal.should_probe:
                exchange_id = uuid4().hex
                round_no = context.exchanges[-1].round_no + 1
                db.execute("INSERT INTO exchange(id,turn_id,round_no,question_text,purpose,reason_json) VALUES (?,?,?,?,?,?)",
                           (exchange_id, context.turn_id, round_no, proposal.probe_question, proposal.purpose, canonical_json(detail)))
                db.execute("UPDATE turn SET state='awaiting_answer',probe_count=? WHERE id=?", (round_no, context.turn_id))
                decision = "awaiting_answer"
            else:
                result["detail"] = detail
        refs = {"turn_id": context.turn_id, "exchange_id": exchange_id,
                "decision": decision, "decision_reason": reason_code}
        result["refs"] = refs
        now = datetime.now(UTC).isoformat()
        version = {"proposer": None if reason_code == "round_limit" else model_version}
        if diagnostic:
            version["validation_failure"] = diagnostic
        db.execute("INSERT INTO operation_step VALUES (?,?,'succeeded',?,1,?)",
                   (operation_id, STEP, canonical_json(result), canonical_json(version)))
        db.execute("UPDATE operation SET status='succeeded',result_refs_json=?,error_code=?,updated_at=? WHERE id=?",
                   (canonical_json(refs), error_code, now, operation_id))
        db.execute("UPDATE interview_session SET revision=revision+1 WHERE id=?", (session_id,))
        return {"turn_id": context.turn_id, "exchange_id": exchange_id}
