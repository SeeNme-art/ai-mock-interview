"""Restart recovery. The business ledger is authoritative, even after a graph crash."""
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
import sqlite3

from app.db.business import OWNER_ID, SessionError, check_business_schema, find_session
from app.db.sqlite import connect


def scan_interrupted(path: Path) -> int:
    if not path.is_file():
        return 0
    now = datetime.now(UTC).isoformat()
    with closing(connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        version = check_business_schema(db)
        if version < 2:
            return 0
        if version >= 6:
            db.execute("""UPDATE call_attempt SET status='usage_unknown',ended_at=?
                          WHERE status='reserved' AND session_id IN (
                            SELECT id FROM interview_session WHERE owner_id=? AND delete_state='none')""",
                       (now, OWNER_ID))
        rows = db.execute("""SELECT o.id,o.session_id FROM operation o JOIN interview_session s ON s.id=o.session_id
                             WHERE o.owner_id=? AND s.owner_id=? AND s.delete_state='none'
                             AND o.status IN ('queued','running') AND o.expected_epoch=s.control_epoch""",
                          (OWNER_ID, OWNER_ID)).fetchall()
        for row in rows:
            db.execute("UPDATE operation SET status='recovery_required',updated_at=? WHERE id=?", (now, row["id"]))
            db.execute("UPDATE interview_session SET revision=revision+1 WHERE id=?", (row["session_id"],))
        return len(rows)


@contextmanager
def workspace_lifetime(path: Path):
    # Two workbenches can share DATA_DIR. Keep a shared read lock until the last instance exits.
    with closing(sqlite3.connect(path.with_suffix(".lifetime.db"), timeout=0.25)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                raise
        else:
            scan_interrupted(path)
            lock.commit()
        lock.execute("BEGIN")
        lock.execute("SELECT count(*) FROM sqlite_master").fetchone()
        yield


def authorize_resume(path: Path, session_id: str, operation_id: str, revision: int) -> None:
    with closing(connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        session = find_session(db, session_id)
        if session["revision"] != revision:
            raise SessionError("STALE_REVISION", "进度已更新，请刷新后继续", current_revision=session["revision"])
        changed = db.execute("""UPDATE operation SET status='queued',expected_epoch=expected_epoch+1,updated_at=?,
                                safe_request_json=json_set(safe_request_json,'$.recovered',1)
                                WHERE id=? AND session_id=? AND owner_id=? AND status='recovery_required'
                                AND expected_epoch=?""",
                             (datetime.now(UTC).isoformat(), operation_id, session_id, OWNER_ID, session["control_epoch"]))
        if not changed.rowcount:
            raise SessionError("ILLEGAL_ACTION", "等待恢复的操作已变化")
        db.execute("UPDATE interview_session SET control_epoch=control_epoch+1,revision=revision+1 WHERE id=?", (session_id,))
