"""Small independent checks on the two experiments. No results are overwritten."""
import unittest
from unittest.mock import patch

import numpy as np

import competition as c
import study as s


class Checks(unittest.TestCase):
    def test_histogram(self):
        for bins in s.BINS:
            w = np.log(200.)
            for values, expected in (([0.]*500+[1.]*500, True),
                                     ([0.]*950+[1.]*50, False),
                                     ([.5]*1000, False),
                                     ([.25]*500+[.75]*500, True)):
                u = np.array(values)
                depth, passes = s.peaks(u, w, bins)
                self.assertEqual(depth, s.sw.distribution(u, bins=bins)[0])
                self.assertEqual(passes, expected)

    def test_log_reflection(self):
        lo, hi = s.p.LOW, s.p.HIGH
        data = np.array([lo/2, lo, .008, hi, hi*2, hi*(hi/lo)**2])
        np.testing.assert_allclose(s.reflect(data, lo, hi), [lo*2, lo, .008, hi, hi/2, hi])

    def test_neutral_label(self):
        """The paper's update and our fixed-size step agree including descent."""
        for size in (c.SMALL, s.p.START, c.LARGE):
            a = np.full(s.N, s.sw.OPT)
            tag = np.arange(s.N) < c.INTRODUCED
            other, label = a.copy(), tag.copy()
            rng, same = np.random.default_rng(905), np.random.default_rng(905)
            with patch.object(s.sw, "MUT", size):
                for j in range(400):
                    expected = s.sw.update(a, c.LIGHT[j], rng, True, labels=tag)
                    result = c.step(other, label, j, size, size, "clip", same)
                    self.assertIsNotNone(expected)
                    self.assertEqual(expected, result)
                np.testing.assert_array_equal(other, a)
                np.testing.assert_array_equal(label, tag)

    def test_first_miss(self):
        a = np.ones(s.N)
        tag = np.arange(s.N) < c.INTRODUCED
        before = tag.copy()
        self.assertIsNone(c.step(a, tag, 0, c.SMALL, c.LARGE, "clip", np.random.default_rng(7)))
        np.testing.assert_array_equal(a, np.ones(s.N))
        np.testing.assert_array_equal(tag, before)


if __name__ == "__main__":
    unittest.main()
