"""Expire local diagnostics and registered migration backups, never interview history."""
import asyncio
from contextlib import closing
from datetime import UTC, datetime, timedelta
import logging
from pathlib import Path
import re
import sqlite3

from app.core.logging_setup import log_event
from app.db.business import check_business_schema
from app.db.sqlite import connect


def expire_observation(path: Path, cutoff: datetime) -> None:
    if not path.is_file():
        return
    ms = int(cutoff.timestamp() * 1000)
    with closing(connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""DELETE FROM span WHERE trace_id IN (SELECT id FROM trace WHERE started_ms<?)
                      OR (started_ms<? AND NOT EXISTS (SELECT 1 FROM trace WHERE id=span.trace_id))""", (ms, ms))
        db.execute("DELETE FROM trace WHERE started_ms<?", (ms,))


def expire_backups(path: Path, cutoff: datetime) -> None:
    if not path.is_file():
        return
    with closing(connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if check_business_schema(db) < 2:
            return
        rows = db.execute("SELECT file_name FROM migration_backup WHERE julianday(created_at)<julianday(?)",
                          (cutoff.isoformat(),)).fetchall()
        for (name,) in rows:
            if not re.fullmatch(re.escape(path.stem) + r"\.before-\d{3}-[a-f0-9]{32}\.db", name):
                continue
            file = path.parent / name
            if file.is_symlink() or file.resolve().parent != path.parent.resolve():
                continue
            if file.exists():
                if not file.is_file():
                    continue
                with closing(connect(file, readonly=True)) as backup:
                    check_business_schema(backup)
                file.unlink()
            db.execute("DELETE FROM migration_backup WHERE file_name=?", (name,))


def expire_logs(directory: Path, cutoff: datetime) -> None:
    for file in directory.glob("app.jsonl.*"):
        if (re.fullmatch(r"app\.jsonl\.[1-5]", file.name) and not file.is_symlink()
                and file.is_file() and file.stat().st_mtime < cutoff.timestamp()):
            file.unlink()


def sweep(settings, path: Path) -> None:
    cutoff = datetime.now(UTC) - timedelta(days=settings.retention_days)
    for action, target in ((expire_observation, settings.observe_db), (expire_backups, path),
                           (expire_logs, settings.log_dir)):
        try:
            action(target, cutoff)
        except (OSError, ValueError, sqlite3.Error):
            log_event("retention.failed", level=logging.WARNING, status="failed")


async def periodic_sweep(settings, path: Path) -> None:
    while True:
        await asyncio.sleep(3600)
        await asyncio.to_thread(sweep, settings, path)
