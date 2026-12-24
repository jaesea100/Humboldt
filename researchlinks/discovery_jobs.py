"""Durable SQLite queue for asynchronous discovery work."""
import json
from pathlib import Path
import sqlite3
from threading import Event, Thread
import time
import uuid


STATUSES={"queued","running","succeeded","failed"}


class LeaseLost(RuntimeError):
    pass


class JobStore:
    def __init__(self,path: Path,*,max_attempts: int = 3):
        self.path=Path(path)
        if not 1 <= max_attempts <= 10:raise ValueError("max_attempts must be 1-10")
        self.max_attempts=max_attempts
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self._initialize()

    def _connect(self):
        db=sqlite3.connect(self.path,timeout=10,isolation_level=None)
        db.row_factory=sqlite3.Row
        db.execute("PRAGMA busy_timeout=10000")
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def _initialize(self):
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS discovery_jobs(
                id TEXT PRIMARY KEY,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('queued','running','succeeded','failed')),
                request_json TEXT NOT NULL,
                response_json TEXT,
                error_code TEXT,
                attempts INTEGER NOT NULL DEFAULT 0,
                lease_until INTEGER,
                worker_id TEXT
            )""")
            columns={row[1] for row in db.execute("PRAGMA table_info(discovery_jobs)")}
            if "owner_id" not in columns:
                db.execute("ALTER TABLE discovery_jobs ADD COLUMN owner_id TEXT NOT NULL DEFAULT 'legacy'")
            db.execute("CREATE INDEX IF NOT EXISTS discovery_jobs_claim ON discovery_jobs(status,lease_until,created_at)")
            db.execute("CREATE INDEX IF NOT EXISTS discovery_jobs_owner ON discovery_jobs(owner_id,created_at)")

    def enqueue(self,request: dict,*,owner_id: str = "local") -> dict:
        if not owner_id or len(owner_id)>128:raise ValueError("Invalid owner")
        now=int(time.time());job_id=str(uuid.uuid4())
        encoded=json.dumps(request,separators=(",",":"),ensure_ascii=False,sort_keys=True)
        with self._connect() as db:
            db.execute("INSERT INTO discovery_jobs(id,created_at,updated_at,status,request_json,owner_id) VALUES(?,?,?,?,?,?)",
                       (job_id,now,now,"queued",encoded,owner_id))
        return self.get(job_id)

    def get(self,job_id: str,*,owner_id: str | None = None) -> dict | None:
        try:uuid.UUID(job_id)
        except (ValueError,TypeError):return None
        query="SELECT * FROM discovery_jobs WHERE id=?"
        values=[job_id]
        if owner_id is not None:query+=" AND owner_id=?";values.append(owner_id)
        with self._connect() as db:row=db.execute(query,values).fetchone()
        return self._decode(row) if row else None

    def claim(self,worker_id: str,*,lease_seconds: int = 300) -> dict | None:
        if not worker_id or not 10 <= lease_seconds <= 3600:raise ValueError("Invalid worker or lease")
        now=int(time.time())
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""UPDATE discovery_jobs SET status='failed',updated_at=?,
                error_code='LeaseExpired',lease_until=NULL,worker_id=NULL
                WHERE status='running' AND lease_until<=? AND attempts>=?""",
                (now,now,self.max_attempts))
            row=db.execute("""SELECT id FROM discovery_jobs
                WHERE attempts < ? AND (status='queued' OR (status='running' AND lease_until <= ?))
                ORDER BY created_at,id LIMIT 1""",(self.max_attempts,now)).fetchone()
            if not row:
                db.execute("COMMIT");return None
            db.execute("""UPDATE discovery_jobs SET status='running',updated_at=?,lease_until=?,
                worker_id=?,attempts=attempts+1,error_code=NULL WHERE id=?""",
                (now,now+lease_seconds,worker_id,row["id"]))
            db.execute("COMMIT")
        return self.get(row["id"])

    def renew(self,job_id: str,worker_id: str,*,lease_seconds: int = 300):
        if not 10 <= lease_seconds <= 3600:raise ValueError("Invalid lease")
        now=int(time.time())
        with self._connect() as db:
            result=db.execute("""UPDATE discovery_jobs SET lease_until=?,updated_at=?
                WHERE id=? AND status='running' AND worker_id=? AND lease_until>?""",
                (now+lease_seconds,now,job_id,worker_id,now))
            if result.rowcount != 1:raise LeaseLost("Job lease expired or changed owner")

    def succeed(self,job_id: str,worker_id: str,response: dict):
        encoded=json.dumps(response,separators=(",",":"),ensure_ascii=False,sort_keys=True)
        self._finish(job_id,worker_id,"succeeded",response_json=encoded)

    def fail(self,job_id: str,worker_id: str,error_code: str,*,retryable: bool):
        if not error_code or len(error_code)>100:raise ValueError("Invalid error code")
        job=self.get(job_id)
        if not job:raise KeyError(job_id)
        status="queued" if retryable and job["attempts"] < self.max_attempts else "failed"
        self._finish(job_id,worker_id,status,error_code=error_code)

    def _finish(self,job_id,worker_id,status,*,response_json=None,error_code=None):
        if status not in {"queued","succeeded","failed"}:raise ValueError(status)
        now=int(time.time())
        with self._connect() as db:
            result=db.execute("""UPDATE discovery_jobs SET status=?,updated_at=?,response_json=?,
                error_code=?,lease_until=NULL,worker_id=NULL
                WHERE id=? AND status='running' AND worker_id=? AND lease_until>?""",
                (status,now,response_json,error_code,job_id,worker_id,now))
            if result.rowcount != 1:raise LeaseLost("Job lease expired or changed owner")

    def purge(self,*,finished_before: int) -> int:
        with self._connect() as db:
            result=db.execute("DELETE FROM discovery_jobs WHERE status IN ('succeeded','failed') AND updated_at < ?",
                              (finished_before,))
        return result.rowcount

    @staticmethod
    def _decode(row):
        out=dict(row)
        out["request"]=json.loads(out.pop("request_json"))
        raw=out.pop("response_json")
        out["response"]=json.loads(raw) if raw else None
        return out


def run_once(store: JobStore,worker_id: str,handler,*,lease_seconds: int = 300) -> bool:
    job=store.claim(worker_id,lease_seconds=lease_seconds)
    if not job:return False
    stop=Event()
    def heartbeat():
        while not stop.wait(lease_seconds/3):
            try:store.renew(job["id"],worker_id,lease_seconds=lease_seconds)
            except LeaseLost:return
            except sqlite3.OperationalError:
                # A transient SQLite lock may clear before the existing lease expires.
                continue
    thread=Thread(target=heartbeat,daemon=True);thread.start()
    try:
        try:
            response=handler(job["request"])
        except Exception as exc:
            retryable=isinstance(exc,(TimeoutError,ConnectionError)) or type(exc).__name__ in {
                "APITimeoutError","APIConnectionError","RateLimitError","InternalServerError"
            }
            store.fail(job["id"],worker_id,type(exc).__name__,retryable=retryable)
        else:
            store.succeed(job["id"],worker_id,response)
    except LeaseLost:
        # Another worker can now own this job. Leave its state intact.
        pass
    finally:
        stop.set();thread.join()
    return True
