"""Manual re-evaluation of failed cloud assessments only."""
from contextlib import closing
from datetime import UTC, datetime
import json
from pathlib import Path
from uuid import uuid4

from app.db.business import (OWNER_ID, SessionError, check_business_schema, ensure_session_idle, find_operation,
                             find_replay, find_session, validate_request_key)
from app.db.sqlite import canonical_json, connect, sha256
from app.services.answers import read_exchanges
from app.services.evaluation import evaluation_context, score_context, store_evaluation
from app.services.reports import _saved_revision, append_revision

RETRY = "retry_evaluation"


def _target(db, session, turn_id):
    if (session["phase"] != "FINISHED" or not json.loads(session["policy_snapshot_json"]).get("cloud_assistance")
            or _saved_revision(db, session["id"]) is None):
        raise SessionError("ILLEGAL_ACTION", "仅已结束且生成报告的云端场次可以补评")
    turn = db.execute("""SELECT t.*,e.id AS eval_id FROM turn t JOIN evaluation e ON e.turn_id=t.id
                         WHERE t.id=? AND t.session_id=? AND e.status='failed'""", (turn_id, session["id"])).fetchone()
    if turn is None:
        raise SessionError("ILLEGAL_ACTION", "只能补评本场评分失败的题目")
    return turn["eval_id"], evaluation_context(turn, read_exchanges(db, turn_id))


def accept_retry(path: Path, session_id: str, turn_id: str, expected_revision: int, key: str) -> str:
    validate_request_key(key)
    request = canonical_json(dict(session_id=session_id, turn_id=turn_id, expected_revision=expected_revision))
    with closing(connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        version = check_business_schema(db)
        session = find_session(db, session_id)
        if version < 8:
            raise SessionError("ILLEGAL_ACTION", "原会话没有实验云端账本")
        replay = find_replay(db, RETRY, key, sha256(request))
        if replay:
            return replay["id"]
        if expected_revision != session["revision"]:
            raise SessionError("STALE_REVISION", "请刷新后再补评", current_revision=session["revision"])
        ensure_session_idle(db, session)
        evaluation_id, _ = _target(db, session, turn_id)
        previous = db.execute("""SELECT id FROM operation WHERE session_id=?
                                 AND json_extract(result_refs_json,'$.evaluation_id')=?
                                 ORDER BY expected_epoch DESC LIMIT 1""", (session_id, evaluation_id)).fetchone()
        refs = canonical_json(dict(turn_id=turn_id, evaluation_id=evaluation_id,
                                   retry_of_operation_id=previous["id"] if previous else None))
        operation, now = uuid4().hex, datetime.now(UTC).isoformat()
        db.execute("""INSERT INTO operation (id,session_id,owner_id,kind,idempotency_key,request_hash,
                      expected_epoch,status,safe_request_json,created_at,updated_at)
                      VALUES (?,?,?,?,?,?,?,'queued',?,?,?)""",
                   (operation, session_id, OWNER_ID, RETRY, key, sha256(request),
                    session["control_epoch"] + 1, refs, now, now))
        db.execute("UPDATE interview_session SET revision=revision+1,control_epoch=control_epoch+1 WHERE id=?", (session_id,))
        return operation


def _load(db, session_id, operation_id, epoch):
    session = find_session(db, session_id)
    op = find_operation(db, session_id, operation_id, RETRY)
    if op["expected_epoch"] != epoch or epoch != session["control_epoch"] or op["status"] != "queued":
        raise SessionError("ILLEGAL_ACTION", "该补评操作已经失效")
    refs = json.loads(op["safe_request_json"])
    evaluation_id, context = _target(db, session, refs["turn_id"])
    if evaluation_id != refs["evaluation_id"]:
        raise SessionError("ILLEGAL_ACTION", "待补评记录已变化")
    return session, evaluation_id, context


def process_retry(path, session_id, operation_id, epoch, evaluator, *, model_version):
    with closing(connect(path, readonly=True)) as db, db:
        db.execute("BEGIN")
        _, evaluation_id, context = _load(db, session_id, operation_id, epoch)
    if evaluator is None:
        raise SessionError("CONFIGURATION_ERROR", "未配置补评模型")
    diagnostic = {}
    score, error = score_context(context, evaluator, diagnostic=diagnostic)
    with closing(connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        session, current_id, current = _load(db, session_id, operation_id, epoch)
        if current != context or evaluation_id != current_id:
            raise SessionError("ILLEGAL_ACTION", "补评依据已经变化")
        now = datetime.now(UTC).isoformat()
        refs = {"evaluation_id": evaluation_id, "turn_id": context.turn_id}
        version = canonical_json({"evaluator": model_version, "validation_failure": diagnostic})
        if score is not None:
            db.execute("UPDATE evaluation SET status='pending',error_code=NULL WHERE id=? AND status='failed'",
                       (evaluation_id,))
            _, version = store_evaluation(db, context, evaluation_id, score, None, now, evaluator_version=model_version)
            number = _saved_revision(db, session_id)["revision_no"] + 1
            refs["report_id"] = append_revision(db, session, number)["id"]
        status = "succeeded" if score is not None else "failed"
        saved = canonical_json(refs)
        db.execute("INSERT INTO operation_step VALUES (?,?,?,?,1,?)", (operation_id, RETRY, status, saved, version))
        db.execute("UPDATE operation SET status=?,error_code=?,result_refs_json=?,updated_at=? WHERE id=?",
                   (status, error, saved, now, operation_id))
        db.execute("UPDATE interview_session SET revision=revision+1 WHERE id=?", (session_id,))
        return {"evaluation_id": evaluation_id, "turn_id": context.turn_id}
