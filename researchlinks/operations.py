"""Operational primitives that avoid storing customer research text."""
from collections import Counter
import sqlite3
from pathlib import Path
from threading import Lock
import time


class QuotaExceeded(RuntimeError):
    def __init__(self,retry_after: int):
        super().__init__("Tenant request quota exceeded")
        self.retry_after=max(1,retry_after)


class QuotaStore:
    """Atomic fixed-window counters. No request content is stored."""
    def __init__(self,path: Path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS quota_counters(
                owner_id TEXT NOT NULL,
                bucket TEXT NOT NULL,
                window_start INTEGER NOT NULL,
                count INTEGER NOT NULL,
                PRIMARY KEY(owner_id,bucket,window_start)
            )""")

    def _connect(self):
        db=sqlite3.connect(self.path,timeout=10,isolation_level=None)
        db.execute("PRAGMA busy_timeout=10000");db.execute("PRAGMA journal_mode=WAL")
        return db

    def consume(self,owner_id: str,bucket: str,*,limit: int,window_seconds: int = 86400,
                now: int | None = None) -> dict:
        if not owner_id or not bucket or not 1 <= limit <= 10_000_000:
            raise ValueError("Invalid quota configuration")
        if not 60 <= window_seconds <= 31*86400:raise ValueError("Invalid quota window")
        now=int(time.time()) if now is None else int(now)
        start=now-(now%window_seconds)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT count FROM quota_counters WHERE owner_id=? AND bucket=? AND window_start=?",
                           (owner_id,bucket,start)).fetchone()
            used=row[0] if row else 0
            if used >= limit:
                db.execute("ROLLBACK");raise QuotaExceeded(start+window_seconds-now)
            if row:
                db.execute("UPDATE quota_counters SET count=count+1 WHERE owner_id=? AND bucket=? AND window_start=?",
                           (owner_id,bucket,start))
            else:
                db.execute("INSERT INTO quota_counters VALUES(?,?,?,1)",(owner_id,bucket,start))
            db.execute("COMMIT")
        return {"limit":limit,"remaining":limit-used-1,"reset_at":start+window_seconds}

    def purge(self,*,windows_ending_before: int,window_seconds: int = 86400) -> int:
        with self._connect() as db:
            result=db.execute("DELETE FROM quota_counters WHERE window_start + ? < ?",
                              (window_seconds,windows_ending_before))
        return result.rowcount


class RequestMetrics:
    """Process-local low-cardinality counters and latency totals."""
    def __init__(self):self.lock=Lock();self.counts=Counter();self.duration_ms=Counter()

    @staticmethod
    def route(path: str) -> str:
        if path.startswith("/v1/discoveries/"):return "/v1/discoveries/{id}"
        if path.startswith("/v1/documents/"):return "/v1/documents/{id}"
        if path.startswith("/v1/passages/"):return "/v1/passages/{id}"
        return path if path in {"/v1/discover","/v1/discoveries","/v1/research/discover","/v1/math/discover","/v1/lean/discover","/v1/evidence/explain","/v1/models"} else "other"

    def observe(self,method: str,path: str,status: int,duration_ms: int):
        key=(method,self.route(path),f"{status//100}xx")
        with self.lock:self.counts[key]+=1;self.duration_ms[key]+=duration_ms

    def snapshot(self):
        with self.lock:
            return [{"method":k[0],"route":k[1],"status_class":k[2],"requests":v,
                     "duration_ms":self.duration_ms[k]} for k,v in sorted(self.counts.items())]
