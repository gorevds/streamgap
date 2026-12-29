"""Cross-check finite bounds without using the scheduler implementation."""
import unittest
from fractions import Fraction

from streamgap.bounds import _GAMMA_UPPER, gap_bounds


class GapBoundsTest(unittest.TestCase):
    def test_paper_examples(self):
        self.assertEqual(
            gap_bounds(1024, 2048, 4096, 1024),
            {"rank": 2094082, "capacity": 2107392, "slack": 955495,
             "two_positions": 839083, "envelope_first": 924998,
             "envelope_second": 624949, "bridge_high": 883484,
             "bridge_middle": 815156, "bridge_low": 750277},
        )
        self.assertEqual(
            gap_bounds(384, 1152, 1536, 384),
            {"rank": 440834, "capacity": 669312, "slack": 268615, "slope": 234619},
        )
        self.assertEqual(min(gap_bounds(576, 576, 13824, 13824).values()), 20943)

    def test_regime_boundaries(self):
        for memory in range(13, 26):
            actual = gap_bounds(1, 12, memory, 1)
            self.assertEqual(min(actual.values()), 1)
            self.assertEqual("slope" in actual, memory <= 18)
            self.assertEqual("two_positions" in actual, memory >= 24)
            self.assertEqual("area" in actual, memory > 24)
        self.assertEqual(gap_bounds(1, 2, 3, 1)["rank"], 1)
        self.assertIn("slope", gap_bounds(18, 25, 37, 18))
        self.assertNotIn("slope", gap_bounds(18, 25, 38, 18))

    def test_slope_endpoint(self):
        self.assertEqual(gap_bounds(3, 26, 39, 3)["slope"], 709)
        self.assertEqual(gap_bounds(767, 1024, 1536, 768)["slope"], 337250)
        self.assertNotIn("slope", gap_bounds(3, 26, 40, 3))

    def test_rank_limits(self):
        self.assertEqual(gap_bounds(2, 3, 5, 2)["rank"], 3)
        self.assertEqual(gap_bounds(5, 3, 5, 5, deferred=True)["rank"], 9)
        with self.assertRaises(ValueError):
            gap_bounds(3, 3, 5, 3)
        with self.assertRaises(ValueError):
            gap_bounds(6, 3, 5, 6, deferred=True)
        for deferred in (False, True):
            with self.assertRaises(ValueError):
                gap_bounds(4, 3, 8, 3, deferred=deferred)

    def test_invalid_inputs(self):
        for i in range(4):
            for bad in (False, True, 1.0, "2", None, 0, -1):
                args = [1, 2, 3, 1]
                args[i] = bad
                error = ValueError if type(bad) is int else TypeError
                with self.subTest(args=args), self.assertRaises(error):
                    gap_bounds(*args)
        for cap in (1, 3, 4):
            with self.assertRaises(ValueError):
                gap_bounds(1, cap, 3, 1)
        with self.assertRaises(TypeError):
            gap_bounds(1, 2, 3, 1, deferred=1)

    def test_finite_dual(self):
        # Independent rational recurrence from the coefficient identity.
        mu = [Fraction()] * 401
        mu[400] = Fraction(1)
        tail = mu[400]
        for j in range(399, 1, -1):
            mu[j] = ((j + 1) * mu[j + 1] + tail) / (j - 1)
            tail += mu[j]
        scale = sum(mu) + 2 * mu[2]
        upper = 2 * mu[2] / scale
        lower = upper - 399 * mu[400] / (400 * scale)
        self.assertEqual(_GAMMA_UPPER, Fraction("0.596347362323194075"))
        self.assertLess(upper, _GAMMA_UPPER)
        self.assertGreater(lower, _GAMMA_UPPER - Fraction(1,10**18))
        result = gap_bounds(1, 10**16, 17543859649122808, 1)
        self.assertEqual(result["bridge_low"], 233156862161057364)

    def test_area_rounding(self):
        # A perfect square yields an integral total. An early floor can lose 1.
        self.assertEqual(gap_bounds(3, 2, 8, 8)["area"], 50)
        for h in (2, 7, 85, 10**400):
            for m in (2*h + 1, 3*h, 13*h + 1):
                for r in (1, m // 2):
                    for c in (r, r+1, 7*m):
                        result = gap_bounds(r, h, m, c)
                        self.assertTrue(all(type(v) is int and v > 0 for v in result.values()))
                        # Test x <= optimum < x+1 by comparing squared rationals.
                        a = h*m + r*h*(h+1)//2
                        j = 4*h*m
                        x = result["area"] - (2*h+1) - Fraction(2*m + r*h, c)
                        d = m-2*h
                        lo, hi = x*d-a-j, (x+1)*d-a-j
                        self.assertLessEqual(max(0, lo)**2, 4*a*j)
                        self.assertGreater(hi, 0)
                        self.assertGreater(hi**2, 4*a*j)

    def test_recorded_gaps(self):
        # Strict and deferred model runs in the v3.0 memory sweep.
        runs = [(384,1152,1536,384,197411,196532),
                (384,1152,2304,384,117423,116934),
                (576,576,13824,13824,7177,7157)]
        for r, h, m, c, strict_gap, deferred_gap in runs:
            for mode, gap in ((False, strict_gap), (True, deferred_gap)):
                bounds = gap_bounds(r, h, m, c, deferred=mode)
                self.assertGreaterEqual(min(bounds.values()), gap)


if __name__ == "__main__":
    unittest.main()
