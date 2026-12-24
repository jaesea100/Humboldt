import unittest
import numpy as np
from snapshot_validation import validate_snapshot
class SnapshotValidationTest(unittest.TestCase):
    def test_accepts_valid(self):
        self.assertEqual(validate_snapshot(['a', 'b'], np.eye(2), np.eye(2)), ['a', 'b'])
    def test_rejects_bad_inputs(self):
        v = np.eye(2)
        for ids, a, c in [([], v, v), (['a', 'a'], v, v), (['a', 'b'], v[:1], v), (['a', 'b'], v, np.ones((2, 3))), (['a', 'b'], np.zeros((2, 2)), v), (['a', 'b'], np.array([[1, 0], [float('nan'), 1]]), v)]:
            with self.subTest(ids=ids, shape=a.shape):
                with self.assertRaises(ValueError):
                    validate_snapshot(ids, a, c)
if __name__ == '__main__':
    unittest.main()
