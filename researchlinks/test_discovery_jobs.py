from pathlib import Path
import sqlite3
import tempfile
import unittest

from discovery_jobs import JobStore, LeaseLost, run_once


class DiscoveryJobTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"jobs.sqlite3"
        self.store=JobStore(self.path,max_attempts=2)

    def test_job_survives_reopen_and_succeeds_under_lease_owner(self):
        created=self.store.enqueue({"problem":"hard problem"})
        claimed=self.store.claim("worker-one",lease_seconds=30)
        self.assertEqual((created["id"],claimed["status"],claimed["attempts"]),
                         (claimed["id"],"running",1))
        with self.assertRaises(RuntimeError):
            self.store.succeed(claimed["id"],"other-worker",{"ok":True})
        self.store.succeed(claimed["id"],"worker-one",{"ok":True})
        reopened=JobStore(self.path,max_attempts=2).get(created["id"])
        self.assertEqual(reopened["status"],"succeeded")
        self.assertEqual(reopened["response"],{"ok":True})
        self.assertIsNone(self.store.claim("worker-two"))

    def test_expired_lease_is_reclaimed_and_attempts_are_bounded(self):
        job=self.store.enqueue({"problem":"hard problem"})
        self.store.claim("dead-worker",lease_seconds=30)
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE discovery_jobs SET lease_until=0 WHERE id=?",(job["id"],))
        reclaimed=self.store.claim("new-worker",lease_seconds=30)
        self.assertEqual(reclaimed["attempts"],2)
        self.store.fail(job["id"],"new-worker","TimeoutError",retryable=True)
        self.assertEqual(self.store.get(job["id"])["status"],"failed")

    def test_abandoned_final_attempt_becomes_terminal_and_late_worker_cannot_finish(self):
        store=JobStore(self.path,max_attempts=1)
        job=store.enqueue({"problem":"hard problem"})
        store.claim("old-worker",lease_seconds=30)
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE discovery_jobs SET lease_until=0 WHERE id=?",(job["id"],))
        with self.assertRaises(LeaseLost):store.succeed(job["id"],"old-worker",{"ok":True})
        with self.assertRaises(LeaseLost):store.renew(job["id"],"old-worker")
        self.assertIsNone(store.claim("another-worker"))
        expired=store.get(job["id"])
        self.assertEqual(expired["status"],"failed")
        self.assertEqual(expired["error_code"],"LeaseExpired")

    def test_active_owner_can_renew_lease(self):
        job=self.store.enqueue({"problem":"hard problem"})
        claimed=self.store.claim("worker-one",lease_seconds=30)
        self.store.renew(job["id"],"worker-one",lease_seconds=90)
        self.assertGreater(self.store.get(job["id"])["lease_until"],claimed["lease_until"])
        with self.assertRaises(LeaseLost):self.store.renew(job["id"],"worker-two")

    def test_run_once_retries_transient_and_fails_permanent_errors(self):
        transient=self.store.enqueue({"kind":"transient"})
        self.assertTrue(run_once(self.store,"worker-a",lambda _:(_ for _ in ()).throw(TimeoutError())))
        self.assertEqual(self.store.get(transient["id"])["status"],"queued")
        self.assertTrue(run_once(self.store,"worker-a",lambda _:{"result":1}))
        self.assertEqual(self.store.get(transient["id"])["status"],"succeeded")
        permanent=self.store.enqueue({"kind":"bad"})
        self.assertTrue(run_once(self.store,"worker-a",lambda _:(_ for _ in ()).throw(ValueError())))
        self.assertEqual(self.store.get(permanent["id"])["status"],"failed")
        self.assertEqual(self.store.get(permanent["id"])["error_code"],"ValueError")

    def test_owner_filter_prevents_cross_tenant_reads(self):
        job=self.store.enqueue({"problem":"secret"},owner_id="lab-a")
        self.assertEqual(self.store.get(job["id"],owner_id="lab-a")["id"],job["id"])
        self.assertIsNone(self.store.get(job["id"],owner_id="lab-b"))


if __name__=="__main__":unittest.main()
