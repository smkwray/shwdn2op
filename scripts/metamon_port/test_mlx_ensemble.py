"""Light unit checks for the opt-in production network and its failure paths."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from common import ROOT
import mlx_ensemble as ensemble


class EnsembleTests(unittest.TestCase):
    def config(self, value):
        f = tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False)
        json.dump(value, f); f.close()
        self.addCleanup(Path(f.name).unlink)
        return ensemble.read_config(f.name)

    def members(self):
        return [dict(checkpoint=f'tmp/member-{i}.pt', weights=f'tmp/member-{i}.safetensors', sha256=sha)
                for i, sha in enumerate(ensemble.CHECKPOINTS)]

    def test_disabled_never_reads_members(self):
        self.assertIsNone(self.config({'enabled': False, 'members': 'invalid'}))

    def test_invalid_flag_and_members_fail(self):
        for value in ({}, {'enabled': 'false'}, {'enabled': True}, {'enabled': True, 'members': self.members()[::-1]}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.config(value)

    def test_option_removed_before_pinned_parser(self):
        argv = ['worker', '--ensemble-config', 'tmp/example.json', '--seed', '1']
        with patch('mlx_ensemble.read_config', return_value=None) as read:
            self.assertIsNone(ensemble.take_config(argv))
        self.assertEqual(argv, ['worker', '--seed', '1'])
        read.assert_called_once_with(ROOT / 'tmp/example.json')
        for argv in (['worker', '--ensemble-config'], ['--ensemble-config', 'a', '--ensemble-config', 'b']):
            with self.assertRaises(ValueError): ensemble.take_config(argv)

    def test_assets_confined(self):
        members = self.members(); members[0]['checkpoint'] = 'outside.pt'
        with self.assertRaisesRegex(ValueError, 'inside project tmp'):
            self.config({'enabled': True, 'members': members})
        parsed = self.config({'enabled': True, 'members': self.members()})
        self.assertEqual(parsed[0]['checkpoint'], ROOT / 'tmp/member-0.pt')

    def test_hash_failure_precedes_any_network(self):
        with patch('mlx_ensemble.digest', return_value='bad'), patch('mlx_kakuna.MLXKakuna') as network:
            with self.assertRaisesRegex(RuntimeError, 'SHA256'):
                ensemble.MLXEnsemble(self.members())
            network.assert_not_called()

    def test_mean_and_independent_histories(self):
        vectors = [np.arange(1, 14, dtype=np.float32), np.arange(13, 0, -1, dtype=np.float32)]
        vectors = [v / v.sum() for v in vectors]
        class Network:
            metadata = {}
            def __init__(self, weights, expected):
                self.index = ensemble.CHECKPOINTS.index(expected); self.seen = []
            def step(self, *inputs):
                self.seen.append(inputs); return vectors[self.index]
            def reset(self): self.seen.clear()
            def sync(self): pass
            def memory(self): return {'bytes': 7}
        with patch('mlx_ensemble.digest', side_effect=ensemble.CHECKPOINTS), patch('mlx_kakuna.MLXKakuna', Network):
            net = ensemble.MLXEnsemble(self.members())
        import torch
        from actor_ensemble import mixture
        for t in range(3):
            actual = net.step({'state': t}, 'committed', t)
            np.testing.assert_array_equal(actual, mixture([torch.from_numpy(v) for v in vectors]).numpy())
        self.assertIsNot(net.members[0].seen, net.members[1].seen)
        self.assertEqual(net.members[0].seen, net.members[1].seen)
        net.sync(); self.assertEqual(net.memory(), {'bytes': 7})
        vectors[0][0] = np.nan
        with self.assertRaisesRegex(RuntimeError, 'Invalid ensemble'):
            net.step({}, None, 3)
        net.reset(); self.assertEqual(net.members[0].seen, [])

    def test_off_keeps_original_methods(self):
        from mlx_worker import install, worker_module, SOURCE, WEIGHTS
        worker = worker_module()
        methods = {n: getattr(worker.KakunaPolicy, n) for n in ('propose', 'redraw', 'resolve_index', 'commit')}
        install(worker, SOURCE, WEIGHTS)
        for n, method in methods.items(): self.assertIs(method, getattr(worker.KakunaPolicy, n))

    def test_registered_tie_order_and_alias_mass(self):
        from displayed_pick import shown
        move = lambda n, tera=False: dict(kind='move', moveSlot=n, terastallize=tera)
        switch = dict(kind='switch', switchSlot=2)
        p = np.zeros(13, np.float32); p[[0, 1, 4, 8]] = .25
        # Deliberately scrambled decoder order: companion ID, not actor index,
        # breaks exact ties (normal move 1 precedes Tera move 1 and switches).
        mapping = [(switch, 4), (move(1, True), 8), (move(2), 1), (move(1), 0)]
        self.assertEqual(shown(p.tolist(), mapping)[0], move(1))
        alias = [(move(1), 0), (move(1), 1), (switch, 4)]
        picked, dist = shown(p.tolist(), alias)
        self.assertEqual(picked, move(1)); self.assertAlmostEqual(dist['move:1|tera=0'], 2/3)

    def test_lead_tie_order(self):
        from lead_model import preview_order
        self.assertEqual(preview_order(dict(status='ok', leadProbabilities=[0, .5, .5, 0, 0, 0])), [2,1,3,4,5,6])


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(ROOT / 'scripts/uu_selfplay'))
    unittest.main()
