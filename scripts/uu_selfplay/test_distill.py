"""Distillation split, immutable cache, objective, and checkpoint selection contracts."""
import copy
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from distill import choose_checkpoint, open_cache, read_target, save_target, select_rows, soft_loss


class DistillTests(unittest.TestCase):
    def inputs(self):
        families = [str(i) for i in range(8)]
        panel = dict(collection=[dict(family=f) for f in families], progress=[dict(family='screen')], excludedCertificationFamilies=['test'])
        rows = [dict(family=a, opponent_family=b, file=f'{a}-{b}.lz4', sha256=f'{a}-{b}', sourcePile=0, invalid_actions=0)
                for a in families for b in families]
        manifest = dict(complete=True, qualificationOnly=False, trajectories=len(rows), kept=rows)
        plan = dict(seed=7, data=dict(validationFamilies=2, trainPOVs=12, validationPOVs=4, sourcePiles=[0], invalidActions=0))
        return manifest, panel, plan

    def test_family_split_includes_opponents_and_is_stable(self):
        m, p, plan = self.inputs()
        result = select_rows(m, p, plan)
        groups = {split: {r[k] for r in result['rows'] if r['split'] == split for k in ('family', 'opponent_family')}
                  for split in ('train', 'validation')}
        self.assertFalse(groups['train'] & groups['validation'])
        m['kept'].reverse()
        self.assertEqual(result, select_rows(m, p, plan))
        self.assertEqual([r['id'] for r in result['rows']], list(range(16)))
        self.assertEqual(result['excluded']['cross_split_battle'], 24)

    def test_unknown_families_and_shortfalls_fail_closed(self):
        m, p, plan = self.inputs()
        m['kept'][0]['opponent_family'] = 'test'
        with self.assertRaisesRegex(ValueError, 'reserved'):
            select_rows(m, p, plan)
        m, p, plan = self.inputs()
        plan['data']['validationPOVs'] = 5
        with self.assertRaisesRegex(ValueError, 'Insufficient'):
            select_rows(m, p, plan)

    def test_all_checkpoints_required_ties_earliest(self):
        r = {128: dict(familyMeanKL=.2), 256: dict(familyMeanKL=.1), 384: dict(familyMeanKL=.1), 512: dict(familyMeanKL=.3)}
        self.assertEqual(choose_checkpoint(r, [128, 256, 384, 512]), 256)
        for bad in ({128: r[128]}, {**r, 512: dict(familyMeanKL=float('nan'))}):
            with self.assertRaises(ValueError):
                choose_checkpoint(bad, [128, 256, 384, 512])

    def test_cache_identity_is_mandatory(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'cache.sqlite'
            open_cache(path, 'a').close()
            with self.assertRaisesRegex(ValueError, 'identity'):
                open_cache(path, 'b')

    def test_cache_immutable_and_tampering_detected(self):
        import torch
        with tempfile.TemporaryDirectory() as d:
            db = open_cache(Path(d) / 'cache.sqlite', 'a')
            sample = {'target': torch.arange(13), 'family': 'fixture'}
            save_target(db, 1, sample)
            self.assertTrue(torch.equal(read_target(db, 1)['target'], sample['target']))
            with self.assertRaises(sqlite3.IntegrityError):
                save_target(db, 1, sample)
            db.execute("UPDATE targets SET payload=? WHERE id=1", (b'corrupt',))
            with self.assertRaisesRegex(ValueError, 'corrupt'):
                read_target(db, 1)
            db.close()

    def test_full_probability_loss_and_padding_gradient(self):
        import torch
        logits = torch.arange(26, dtype=torch.float32).reshape(1, 2, 13).requires_grad_()
        probs = logits.softmax(-1)
        q = torch.full((1, 2, 13), 1 / 13)
        valid = torch.tensor([[True, False]])
        kl, nll = soft_loss(probs, q, valid)
        expected = (q[0, 0] * (q[0, 0].log() - probs[0, 0].log())).sum()
        self.assertAlmostEqual(float(kl[0].detach()), float(expected.detach()), places=5)
        kl.mean().backward()
        self.assertTrue(torch.equal(logits.grad[0, 1], torch.zeros(13)))
        self.assertGreater(float(logits.grad[0, 0].abs().sum()), 0)
        # Illegal clipped mass is retained: all thirteen entries contribute.
        self.assertTrue(bool((logits.grad[0, 0] != 0).all()))
        with self.assertRaises(ValueError):
            soft_loss(probs, q * 2, valid)


class DistillGuardTests(unittest.TestCase):
    def test_priority_and_deadline_never_spawn(self):
        from unittest.mock import patch
        import time
        from distill_job import supervised
        for reasons, deadline in [(['priority_job'], time.time() + 10), ([], time.time() - 1)]:
            with tempfile.TemporaryDirectory() as d:
                out = Path(d)
                with patch('distill_job.resource_reasons', return_value=reasons), patch('distill_job.blockers', return_value=[]), patch('distill_job.subprocess.Popen') as spawn:
                    code = supervised(['unused'], out / 'receipt.json', deadline, {}, True, out)
                    self.assertEqual(code, 75)
                    spawn.assert_not_called()
                    self.assertEqual(json.loads((out / 'receipt.json').read_text())['status'], 'WAIT_RESOURCE')

    def test_foreign_gpu_never_signalled(self):
        from unittest.mock import patch
        import time
        from distill_job import supervised
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            with patch('distill_job.resource_reasons', return_value=[]), patch('distill_job.blockers', return_value=[{'kind': 'foreign_gpu'}]), patch('distill_job.stop_owned') as stop:
                self.assertEqual(supervised(['unused'], out / 'receipt.json', time.time() + 10, {}, True, out), 75)
                stop.assert_not_called()


if __name__ == '__main__':
    unittest.main()
