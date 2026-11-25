"""Qualification simulator: same decisions as the registered kernel, the declared laws, honest MC bounds."""
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from campaign_inference import bounds
from campaign_power import (CATS, OPT, PESS, SCORE, censor_rates, cell_probabilities, cp_lower, cp_upper,
                            endpoint_counts, joint_law, load_screen, max_error_count, min_power_count,
                            qualify, simulate_setting, t_quantile, two_point)


class Kernel(unittest.TestCase):
    def test_integer_decisions_equal_scalar_kernel_with_ties_and_missing(self):
        rng = np.random.default_rng(7)
        for trial in range(25):
            law = rng.dirichlet(np.ones(16)*rng.uniform(.2, 3))
            cats = rng.multinomial(64, law, size=(1, 12))
            pess, opt = cats@PESS, cats@OPT
            grid = [48, 50, 60]
            vector = endpoint_counts(pess, opt, [2, 7, 12], grid, 64)
            for i, n in enumerate([2, 7, 12]):
                pairs = {f'{j:02d}': [(SCORE[a], SCORE[b]) for c, (a, b) in enumerate(CATS)
                                      for _ in range(int(cats[0, j, c]))] for j in range(n)}
                for g, k in enumerate(grid):
                    exact = bounds(pairs, Fraction(k, 20))
                    self.assertEqual(bool(vector['L0'][i, g]), exact['certify'])
                    self.assertEqual(bool(vector['L05'][i, g]), exact['lowerAboveReport'])
                    self.assertEqual(bool(vector['U05'][i, g]), exact['upperBelowNegative'])
                    self.assertEqual(bool(vector['U08'][i, g]), exact['upperBelowPlanning'])

    def test_t_quantile_and_clopper_pearson(self):
        self.assertAlmostEqual(t_quantile(.975, 191), 1.9724619897643145, places=7)
        self.assertAlmostEqual(t_quantile(.975, 255), 1.9693105698491928, places=7)
        self.assertAlmostEqual(cp_upper(0, 1344), 1-.05**(1/1344), places=9)
        self.assertAlmostEqual(cp_lower(1344, 1344), .05**(1/1344), places=9)
        k = max_error_count(15000)
        self.assertLessEqual(cp_upper(k, 15000), .025); self.assertGreater(cp_upper(k+1, 15000), .025)
        p = min_power_count(15000)
        self.assertGreaterEqual(cp_lower(p, 15000), .90); self.assertLess(cp_lower(p-1, 15000), .90)


class Model(unittest.TestCase):
    def test_effect_law_keeps_declared_mean_and_spread_inside_feasible_room(self):
        for mu in (0., .05, .08, .1):
            for spread in (.1, .25):
                for shape in ('sym', 'right', 'left'):
                    v, p = two_point(mu, spread, shape, .5)
                    self.assertAlmostEqual(float(v@p), mu, places=12)
                    self.assertAlmostEqual(float(np.sqrt(((v-mu)**2)@p)), spread, places=12)
                    self.assertTrue(np.all(np.abs(v) <= .5+1e-12))
        v, p = two_point(.1, .25, 'right', 1.)   # registered planning law, unclamped
        self.assertAlmostEqual(v[1], .1+.75); self.assertAlmostEqual(p[0], .9)

    def test_balanced_cells_fix_b0_at_half_and_estimand_equals_family_effect(self):
        m = np.asarray([-2., 0., 1.3]); d = np.asarray([.3, -.2, .05]); tie = .01
        p0, p1 = cell_probabilities(m, .2, d, tie)
        np.testing.assert_allclose(p0.mean(-1), .5, atol=1e-15)
        for rho in (0., .6, 1.):
            law = joint_law(p0, p1, rho, tie, [0]*3, [0]*3)
            score = np.asarray([float(SCORE[b] or 0)-float(SCORE[a] or 0) for a, b in CATS])
            np.testing.assert_allclose((law@score).mean(-1), d, atol=1e-12)
        with self.assertRaises(ValueError):
            cell_probabilities(m, .2, np.asarray([.6, 0, 0]), 0.)

    def test_censoring_modes_remove_declared_share_of_all_planned_games(self):
        rng = np.random.default_rng(3)
        m = rng.normal(0, .8, 4000); d = np.full(4000, .08); tie = .002
        p0, p1 = cell_probabilities(m, .1, d, tie)
        miss = np.asarray([(a == 'M')+(b == 'M') for a, b in CATS])
        for mode in ('random', 'arm', 'armWin', 'armLoss'):
            c0, c1 = censor_rates(mode, .02, .08, tie)
            law = joint_law(p0, p1, .4, tie, c0, c1)
            self.assertAlmostEqual(float((law@miss).mean()/2), .02, delta=.0015)
            b0_missing = np.asarray([a == 'M' for a, b in CATS])
            if mode != 'random':
                self.assertEqual(float((law@b0_missing).max()), 0.)


class Pipeline(unittest.TestCase):
    JOB = dict(model=dict(kind='production', seat=.1, tie=.002), pairCounts=[4, 6, 8], slotsPerPair=64,
               criticalGrid=[48, 52], trials=200, chunk=100)

    def test_setting_runs_with_scalar_cross_check_and_censoring_lowers_power(self):
        base = dict(effect=.3, spread=0., shape='sym', tau=.8, rho=.3, censor='none', rate=0., envelope='none')
        clean = simulate_setting((self.JOB, base, 11))
        holed = simulate_setting((self.JOB, base | dict(censor='armWin', rate=.05, envelope='cap'), 11))
        self.assertEqual(clean['scalarChecks'], 3)
        self.assertGreater(np.sum(clean['counts']['L0']), np.sum(holed['counts']['L0']))

    def test_fallback_and_reproduction_paths(self):
        fb = dict(self.JOB, slotsPerPair=256, pairCounts=[4, 8], fallback=True)
        setting = dict(effect=.0, spread=.25, shape='left', tau=.8, rho=0., censor='random', rate=.02, envelope='cap')
        out = simulate_setting((fb, setting, 3))['fallback']
        self.assertEqual([r['pairs'] for r in out], [4, 8])
        self.assertAlmostEqual(out[1]['halfWidth'], 2*np.sqrt(np.log(40)/(2*8*256)))
        # Hoeffding is conservative: with 200 trials the conditional truth is essentially never excluded.
        self.assertLessEqual(max(out[1]['lowerAboveTruth'], out[1]['upperBelowTruth']), 2)
        plan = dict(model=dict(kind='planning'), pairCounts=[192], slotsPerPair=64, criticalGrid=[48],
                   trials=1000, chunk=500, tCutoff=True)
        null = simulate_setting((plan, dict(effect=0., spread=.25, shape='left', tau=None, rho=None, censor='none',
                                           rate=0., envelope='none'), 9))
        # The t cutoff (~1.97) rejects at least as often as the registered 2.4.
        self.assertGreaterEqual(null['tCutoffL0'][0], null['counts']['L0'][0][0])

    def test_qualify_raises_cutoff_on_calibration_and_fails_short_power(self):
        def row(effect, envelope, counts):
            return dict(setting=dict(effect=effect, envelope=envelope), trials=15000,
                        counts={k: [[v, v//2]] for k, v in counts.items()})
        job = dict(criticalGrid=[48, 52], pairCounts=[192])
        k = max_error_count(15000)
        cal = dict(results=[row(0., 'none', dict(L0=k+50, L05=0, U05=0, U08=0))])
        val = dict(results=[row(0., 'none', dict(L0=0, L05=0, U05=0, U08=15000)),
                            row(.08, 'observed', dict(L0=15000, L05=0, U05=0, U08=0)),
                            row(.1, 'observed', dict(L0=15000, L05=0, U05=0, U08=0)),
                            row(.08, 'cap', dict(L0=100, L05=0, U05=0, U08=0))])
        out = qualify(cal, val, job)['table'][0]
        self.assertEqual(out['critical'], '13/5')
        self.assertEqual(out['gate'], 'FAIL')   # 15000//2 counts at the raised cutoff miss 0.90
        self.assertFalse(out['capPowerPass'])


class Exposed(unittest.TestCase):
    def test_screen_pairs_by_slot_scores_missing_and_skips_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            def game(run, slot, arm, model, winner, status='completed'):
                path = Path(tmp, 'runs', run, 'worker-0'); path.mkdir(parents=True, exist_ok=True)
                fam = {'p1': 'A', 'p2': 'B'}
                with (path/'games.jsonl').open('a') as f:
                    f.write(json.dumps(dict(slot=dict(slot=slot, arm=arm, home='p1', family='A', families=fam,
                                                      models={'p1': model, 'p2': 'G0'}),
                                            status=status, winner=winner, seed=[1, 2], censored=status != 'completed',
                                            errors=[]))+'\n')
            game('B0-00', 's1', 'B0', 'G0', 'p1'); game('X-00', 's1', 'B1', 'X', 'p2')
            game('B0-00', 's2', 'B0', 'G0', None, 'truncated'); game('X-00', 's2', 'B1', 'X', 'p1')
            game('smoke-B0', 's1', 'B0', 'G0', 'p2')
            b0, cand = load_screen(tmp)
            self.assertEqual(sorted(r['score'] for r in b0.values()), ['M', 'W'])
            self.assertEqual(sorted(r['score'] for r in cand['X'].values()), ['L', 'W'])


if __name__ == '__main__':
    unittest.main()
