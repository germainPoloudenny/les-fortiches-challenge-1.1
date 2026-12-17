import unittest
from unittest.mock import patch
import numpy as np
from src.diffraction.validation.holdout import groups, partition, nested, hits, assess_one, REPEATS
from src.diffraction.indexing.indexing import basis


class TestValidation(unittest.TestCase):
    def test_pairs(self):
        points = np.array([[25, 1], [-25, 0], [0, 30], [2, -31], [43, 45]])
        labels = groups(points)
        for i in range(20):
            held = partition(labels, np.random.default_rng(i))
            self.assertEqual(held[0], held[1])
            self.assertEqual(held[2], held[3])
            self.assertTrue(0 < held.sum() < len(points))

    def test_holdout(self):
        points = np.column_stack([np.arange(20, 120, 5), np.zeros(20)])
        with patch("src.diffraction.validation.holdout.train", return_value=None) as fit:
            records, score = assess_one((0, "case", points, np.zeros(2), None))
        self.assertEqual(fit.call_count, REPEATS)
        for call, record in zip(fit.call_args_list, records):
            held = list(map(int, record["test_ids"].split()))
            np.testing.assert_array_equal(call.args[0], np.delete(points, held, axis=0))
        self.assertEqual(score["score"], 0.0)

    def test_rotation(self):
        xy = np.array([(np.array([0, 1, 0]) @ basis)[:2], [0.0, 0.0]])
        result = hits(xy, np.eye(3)[None], 1.0)
        np.testing.assert_array_equal(result, [[True, False]])

    def test_nested(self):
        a, b = set(), set()
        for label, left, right in nested(np.arange(316), 100):
            self.assertFalse(set(left) & set(right))
            self.assertEqual(len(left), len(right))
            if label != "random150":
                self.assertTrue(a <= set(left) and b <= set(right))
                a, b = set(left), set(right)
                self.assertEqual(len(a | b), int(label))
            else:
                self.assertTrue(set(left) <= a and set(right) <= b)
                self.assertEqual(len(left), 75)
