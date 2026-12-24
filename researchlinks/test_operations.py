from pathlib import Path
import tempfile
import unittest

from operations import QuotaExceeded, QuotaStore, RequestMetrics


class OperationsTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.store=QuotaStore(Path(self.tmp.name)/"quota.sqlite3")

    def test_quota_is_durable_isolated_and_resets(self):
        first=self.store.consume("lab-a","discovery",limit=2,window_seconds=60,now=120)
        second=QuotaStore(self.store.path).consume("lab-a","discovery",limit=2,window_seconds=60,now=121)
        self.assertEqual((first["remaining"],second["remaining"]),(1,0))
        with self.assertRaises(QuotaExceeded) as error:
            self.store.consume("lab-a","discovery",limit=2,window_seconds=60,now=122)
        self.assertEqual(error.exception.retry_after,58)
        self.assertEqual(self.store.consume("lab-b","discovery",limit=2,window_seconds=60,now=122)["remaining"],1)
        self.assertEqual(self.store.consume("lab-a","discovery",limit=2,window_seconds=60,now=180)["remaining"],1)

    def test_metrics_normalize_job_ids(self):
        metrics=RequestMetrics()
        metrics.observe("GET","/v1/discoveries/a",200,12)
        metrics.observe("GET","/v1/discoveries/b",404,3)
        rows=metrics.snapshot()
        self.assertEqual({row["route"] for row in rows},{"/v1/discoveries/{id}"})
        self.assertEqual(sum(row["requests"] for row in rows),2)


if __name__=="__main__":unittest.main()
