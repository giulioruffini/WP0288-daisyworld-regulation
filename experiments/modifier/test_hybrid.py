"""Checks on the sampled forcing and the original mixed histories."""
import unittest
import numpy as np
import hybrid as h


class ForcingChecks(unittest.TestCase):
    def test_scales(self):
        self.assertEqual(h.JOINT, 600)
        self.assertEqual(h.p.RISE % h.JOINT, 0)
        self.assertEqual(h.p.STEPS % h.JOINT, 0)
        for key in h.WAVES:
            L, row = h.light(key)
            self.assertEqual(L[0], h.p.L0)
            last = L[-h.JOINT:]
            np.testing.assert_allclose(last, L[-2*h.JOINT:-h.JOINT], rtol=0, atol=1e-12)
            self.assertAlmostEqual(last.mean(), h.p.L0)
            if key.startswith("both") or key.endswith("rms"):
                self.assertAlmostEqual(row["light_rms"], .25)
                self.assertAlmostEqual(np.std(last), .315)

    def test_distinct_phase(self):
        # A time shift that preserves the slow phase is an integer multiple
        # of its period. The three possible shifts must all miss the other rows.
        waves = [h.light(f"both_{deg}")[0][-h.JOINT:] for deg in h.PHASES]
        for j, first in enumerate(waves):
            for second in waves[j+1:]:
                for shift in range(0, h.JOINT, h.SLOW):
                    self.assertFalse(np.allclose(first, np.roll(second, shift)))
        # Example of a redundant phase intentionally excluded from the design.
        t = np.arange(h.JOINT)
        shifted = h.p.L0 + h.COMPONENT * (np.sin(2*np.pi*t/h.FAST + 2*np.pi/3)
                                          + np.sin(2*np.pi*t/h.SLOW))
        np.testing.assert_allclose(shifted, np.roll(waves[0], h.SLOW), rtol=0, atol=1e-12)

    def test_labels(self):
        jobs = list(h.jobs())
        self.assertEqual(len(set(jobs)), len(jobs))
        self.assertEqual(len(jobs), len(h.RULES) * (len(h.WAVES) + len(h.SIZES)) * len(h.p.SEEDS))
        self.assertEqual(len([s for s in jobs if s[-1] is not None and s[0] != "both_0"]), 0)


if __name__ == "__main__":
    unittest.main()
