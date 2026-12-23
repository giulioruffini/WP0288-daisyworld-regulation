"""Checks on noise and irradiance that do not use a simulated population."""
import math
import unittest

import numpy as np

from exposure_inputs import D, N, STEPS, Mutations, checked_tail, initial_shades, sine


class ExposureInputTests(unittest.TestCase):
    def test_founder_rounding_and_following_draws(self):
        mu = 1 - 295.5**4 * 5.67e-8 / (917 * 1.26)
        model = np.random.default_rng(12)
        plain = np.random.default_rng(12)
        shades = initial_shades(model, mu, N)
        np.testing.assert_array_max_ulp(shades, plain.normal(mu, .02, N), maxulp=2)
        self.assertEqual(shades[32], 0.6149076210575327)
        np.testing.assert_array_equal(model.random(8), plain.random(8))

    def test_reject_incorrect_draw(self):
        z = -3.9850669695586554
        rounded = np.array([math.nextafter(z, 0.)])
        self.assertEqual(checked_tail(rounded, [(0, z)])[0], z)
        for value in (z + 5*math.ulp(z), -z, math.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                checked_tail(np.array([value]), [(0, z)])

    def test_unchanged_rng_schedule(self):
        seed = 12009
        ref = np.random.default_rng(seed)
        raw = np.random.default_rng(seed)
        for rng in (raw, ref):
            rng.standard_normal(N + STEPS)
        live = Mutations(raw, seed)
        for _ in range(12):
            np.testing.assert_array_equal(live.choice(N,D,replace=False), ref.choice(N,D,replace=False))
            np.testing.assert_array_equal(live.random(D), ref.random(D))
            np.testing.assert_array_max_ulp(live.normal(0., .008, D), ref.normal(0., .008, D), maxulp=8)
        np.testing.assert_array_equal(live.random(8), ref.random(8))

    def test_unexpected_schedule(self):
        rng = Mutations(np.random.default_rng(12001), 12001)
        with self.assertRaises(ValueError):
            rng.standard_normal(D-1)
        with self.assertRaises(ValueError):
            rng.normal(1., .008, D)

    def test_wave_is_read_only(self):
        wave = sine()
        self.assertEqual(wave.shape, (1380,))
        with self.assertRaises(ValueError):
            wave[15] = 0.
        np.testing.assert_allclose(wave, np.sin(2*np.pi*np.arange(1380)/30), atol=2e-15, rtol=0.)


if __name__ == "__main__":
    unittest.main()
