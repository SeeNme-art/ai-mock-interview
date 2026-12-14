from contextlib import closing
from datetime import UTC, datetime, timedelta
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_live import _setup, read_seed, SEED
from app.db.sqlite import connect
from app.observability.store import ObserveStore
from app.services.retention import expire_backups, expire_logs, expire_observation


class RetentionTests(unittest.TestCase):
    def test_only_expired_diagnostics_and_registered_backups_are_removed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cutoff = datetime.now(UTC) - timedelta(days=7)
            ms = int(cutoff.timestamp() * 1000)
            path = root / "trace.db"
            ObserveStore(path).close()
            with closing(connect(path)) as db, db:
                for name, start in (("old", ms - 1), ("new", ms)):
                    db.execute("INSERT INTO trace VALUES (?,?,?,?,?,?,?,?)", (name, "session", "test", "ok", start, 1, 0, None))
                    db.execute("INSERT INTO span VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                               (name, name, None, "test", "chain", start, 1, None, None, "ok", None))
                    db.execute("INSERT INTO span_usage VALUES (?,?,?)", (name, 12, 3))
            expire_observation(path, cutoff)
            with closing(connect(path, readonly=True)) as db:
                self.assertEqual([r[0] for r in db.execute("SELECT span_id FROM span_usage")], ["new"])
                for table in ("trace", "span"):
                    self.assertEqual([r[0] for r in db.execute(f"SELECT id FROM {table}")], ["new"])

            for name in ("app.jsonl.1", "app.jsonl", "my.jsonl.1"):
                (root / name).touch()
                os.utime(root / name, (1, 1))
            expire_logs(root, cutoff)
            self.assertFalse((root / "app.jsonl.1").exists())
            self.assertTrue((root / "app.jsonl").exists() and (root / "my.jsonl.1").exists())

            _setup(root / "trial", 120_000_000, read_seed(SEED))
            path = root / "trial/meter.db"
            with closing(connect(path)) as db, db:
                backups = [f"meter.before-008-{n:032x}.db" for n in range(2)]
                for name in backups:
                    with closing(connect(path.parent / name)) as backup:
                        db.backup(backup)
                db.executemany("INSERT INTO migration_backup VALUES (?,7,?)",
                               [(name, datetime.now(UTC).isoformat()) for name in backups])
                db.execute("UPDATE migration_backup SET created_at='2001-01-01' WHERE file_name=?", (backups[0],))
                db.execute("INSERT INTO migration_backup VALUES ('../my.jsonl.1', 1, '2001-01-01')")
            expire_backups(path, cutoff)
            self.assertTrue((root / "my.jsonl.1").is_file() and path.is_file())
            self.assertFalse((path.parent / backups[0]).exists())
            self.assertTrue((path.parent / backups[1]).exists())
