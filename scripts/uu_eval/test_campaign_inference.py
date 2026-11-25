"""Registered attempt-1 inference: exact decisions, missing-arm ranges, fallback width."""
from fractions import Fraction as F
import math
import unittest

from campaign_inference import MIN_CRITICAL, bounds, fallback, hoeffding_half_width, pair_ranges

W, T, L = F(1), F(1, 2), F(0)
C = MIN_CRITICAL


def pair(wins, losses, ties=0, size=64):
    """B1-B0 slot differences: wins +1, losses -1, ties +1/2, rest concordant."""
    rows = [(L, W)]*wins+[(W, L)]*losses+[(L, T)]*ties
    return rows+[(W, W)]*(size-len(rows))


class Registered(unittest.TestCase):
    def test_hand_computed_bounds_and_strict_boundary(self):
        # Pair means 3/64 and 5/64: mean 1/16, sample var 1/2048, n=2.
        result = bounds({'a': pair(3, 0), 'b': pair(5, 0)}, C)
        expected = F(1, 16)-float(C)*math.sqrt(1/2048/2)
        self.assertAlmostEqual(result['lower'], expected, places=14)
        self.assertEqual(result['certify'], expected > 0)
        # Identical pair means: SE = 0, so L = U = mean exactly. L > 0 is strict.
        zero = bounds({'a': pair(0, 0), 'b': pair(0, 0)}, C)
        self.assertFalse(zero['certify']); self.assertTrue(zero['upperBelowNegative'])
        # A positive constant certifies; equal to 1/20 does not clear the report margin.
        at = bounds({k: pair(3, 0, ties=2) for k in 'ab'}, C)   # 4/64 = 1/16 > 1/20
        self.assertTrue(at['certify']); self.assertTrue(at['lowerAboveReport'])
        # Pair means 7/64 and 17/64 put L exactly on 0 (3.4*7 = 1.4*17): exact arithmetic refuses.
        edge = bounds({'a': pair(7, 0), 'b': pair(17, 0)}, C)
        self.assertFalse(edge['certify']); self.assertAlmostEqual(edge['lower'], 0, places=12)
        self.assertTrue(bounds({'a': pair(7, 0), 'b': pair(16, 0)}, C)['certify'])

    def test_missing_arm_keeps_partner_and_widens_both_sides(self):
        slots = pair(10, 0)
        missing_b1 = [(W, None)]+slots[1:]   # true partner B0 = 1
        missing_b0 = [(None, W)]+slots[1:]
        pess, opt, miss = pair_ranges(missing_b1, 64)
        self.assertEqual((pess, opt, miss), (F(8, 64), F(9, 64), [0, 1]))
        pess, opt, miss = pair_ranges(missing_b0, 64)
        self.assertEqual((pess, opt, miss), (F(9, 64), F(10, 64), [1, 0]))
        # Missingness can only lower L and raise U relative to any completion.
        full = {f'{i}': pair(10, 2) for i in range(6)}
        holed = dict(full); holed['0'] = [(None, None)]+full['0'][1:]
        a, b = bounds(full, C), bounds(holed, C)
        self.assertLessEqual(b['lower'], a['lower']); self.assertGreaterEqual(b['upper'], a['upper'])
        self.assertEqual((b['missingB0'], b['missingB1']), (1, 1))

    def test_decisions_are_permutation_invariant_and_inputs_refused(self):
        pairs = {f'{i:03d}': pair(i % 7, i % 3, ties=i % 2) for i in range(200)}
        self.assertEqual(bounds(pairs, C), bounds(dict(reversed(list(pairs.items()))), C))
        for bad in ({}, {'a': pair(1, 0)}, {'a': pair(1, 0), 'b': pair(1, 0)[:63]},
                    {'a': pair(1, 0), 'b': [(0.5, 1.0)]*64}, {'a': pair(1, 0), 'b': [(F(1, 3), W)]*64}):
            with self.assertRaises(ValueError):bounds(bad, C)
        with self.assertRaises(ValueError):bounds({'a': pair(1, 0), 'b': pair(1, 0)}, F(2))

    def test_fallback_hoeffding_width_matches_registration(self):
        self.assertAlmostEqual(hoeffding_half_width(32*256), 0.0300, places=4)
        panel = {f'{i:02d}': pair(40, 20, size=256) for i in range(32)}
        result = fallback(panel)
        self.assertAlmostEqual(result['lower'], 20/256-result['halfWidth'], places=14)
        self.assertTrue(result['lowerAboveZero'])
        with self.assertRaises(ValueError):fallback({f'{i}': pair(1, 0, size=256) for i in range(33)})


if __name__ == '__main__':
    unittest.main()
