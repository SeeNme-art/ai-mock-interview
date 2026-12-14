"""Keep LangGraph execution references separate from business facts."""
from contextlib import closing
from pathlib import Path
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from app.db.sqlite import sha256


class ReferenceSaver(SqliteSaver):
    def put_writes(self, config, writes, task_id, task_path=""):
        # LangGraph can persist repr(exception), including rejected input.
        safe = [(key, "operation_failed" if key == "__error__" else value) for key, value in writes]
        return super().put_writes(config, safe, task_id, task_path)


def _open(path: Path):
    return sqlite3.connect(path.with_suffix(".checkpoints.db"), check_same_thread=False)


def _setup(db):
    saver = ReferenceSaver(db)
    saver.setup()
    db.execute("CREATE TABLE IF NOT EXISTS deleted_thread (digest TEXT PRIMARY KEY)")
    for table in ("checkpoints", "writes"):
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS block_deleted_{table} BEFORE INSERT ON {table}
                       WHEN EXISTS (SELECT 1 FROM deleted_thread WHERE digest=substr(NEW.thread_id,1,64))
                       BEGIN SELECT RAISE(IGNORE); END""")
    return saver


def purge_checkpoints(path: Path, session_id: str) -> None:
    digest = sha256(session_id)
    with closing(_open(path)) as db, db:
        _setup(db)
        db.execute("BEGIN IMMEDIATE")
        db.execute("INSERT OR IGNORE INTO deleted_thread VALUES (?)", (digest,))
        for table in ("writes", "checkpoints"):
            db.execute(f"DELETE FROM {table} WHERE substr(thread_id,1,64)=?", (digest,))


def invoke_graph(builder, path: Path, initial: dict):
    # Only reference fields enter InterviewState. A new control epoch fences stale workers.
    key = f"{sha256(initial['session_id'])}:{initial['control_epoch']}:{initial['operation_id']}"
    config = {"configurable": {"thread_id": key}}
    with closing(_open(path)) as db:
        saver = _setup(db)
        graph = builder.compile(checkpointer=saver)
        saved = graph.get_state(config)
        can_continue = saved.next and all(saved.values.get(name) == value for name, value in initial.items())
        return graph.invoke(None if can_continue else initial, config=config)
