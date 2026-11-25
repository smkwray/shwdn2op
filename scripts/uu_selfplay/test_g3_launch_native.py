"""The launch layout of a gated generation arm, through the production entry points on CPU.

One arm on the tiny synthetic fixture of test_generation_monitor, with a bound production monitor:
  warm-up   warmup_stop.py: the arm's generation_train run stopped after its epoch-0 checkpoint (exit 75);
  gate      weight_gate.py resumed from that state, its trainer arguments carrying a monitor-bound identity;
  train     generation_train resumed from that state into a different folder, as the launch plan does.
They prove:
  - the warm-up stop exits 75 with the epoch-0 state, policy and readiness on disk, identical to the qualified
    split-initial stop (the same run interrupted in-process after the epoch-0 checkpoint);
  - the gate runs with the production monitor installed and reports exactly what it reports for the same arm whose
    identity binds no monitor (the monitor does not reach the gate's numbers);
  - training resumed into a separate folder is byte-identical (batches, update rows without wall time, monitor rows,
    final policy and training state) to resuming in place, while the warm-up folder, the retained epoch-0 state, is
    left untouched; resuming in place would have deleted it (the trainer keeps its latest two states).
"""
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import torch

import generation_monitor as gm
import test_generation_monitor as tgm
import test_weight_gate as twg
import warmup_stop

WARMUP = twg.WARMUP  # one native epoch = the critic-only warm-up; the run is tgm.EPOCHS epochs long


def trainer(f, identity, out, monitor_out, save_dir, resume=None):
    """generation_train arguments of the arm; only outputs and --resume vary between steps."""
    native = tgm.native_arguments(f, 'unused')
    native[native.index('--save_dir') + 1] = str(save_dir)
    native[native.index('--steps_per_epoch') + 1] = str(WARMUP)
    own = ['--out', str(out), '--identity', str(f / identity), '--seed', '2718', '--critic-warmup-updates', str(WARMUP),
           '--actor-warmup-updates', str(WARMUP), '--data-manifest', str(f / 'data/manifest.json')]
    if identity != 'identity-off.json':own += ['--monitor-config', str(f / 'monitor.json'), '--monitor-out', str(monitor_out)]
    if resume:own += ['--resume', str(resume)]
    return own + ['--', *native]


def state_dir(save_dir, epoch):
    return Path(save_dir) / 'run/ckpts/training_states' / f'run_epoch_{epoch}'


def tensor_digest(value, h):
    if isinstance(value, torch.Tensor):
        t = value.detach().cpu().contiguous();h.update(f'{t.dtype}{tuple(t.shape)}'.encode());h.update(t.numpy().tobytes())
    elif isinstance(value, dict):
        for k in sorted(value):h.update(str(k).encode());tensor_digest(value[k], h)
    elif dataclasses.is_dataclass(value):
        for field in dataclasses.fields(value):h.update(field.name.encode());tensor_digest(getattr(value, field.name), h)
    else:h.update(repr(value).encode())


def helper(mode, fixture, *args):
    """Subprocess body: one native process per step, like production."""
    f = Path(fixture);torch.set_num_threads(1);tgm.synthetic_loader()
    if mode == 'warmup':
        run_dir, identity = Path(args[0]), args[1]
        warmup_stop.main([str(run_dir), *trainer(f, identity, run_dir / 'warmup-updates.jsonl', run_dir / 'warmup-monitor.jsonl',
                                                 run_dir / 'warmup')])
    elif mode == 'interrupt':  # the qualified split-initial stop, in-process
        run_dir = Path(args[0]);run_dir.mkdir()
        import generation_train
        original = generation_train.save_training_checkpoint
        def interrupted(e, save, identity, keep=2):
            original(e, save, identity, keep)
            if e.epoch == 0:os._exit(75)
        generation_train.save_training_checkpoint = interrupted
        sys.argv = ['generation_train', *trainer(f, 'identity-monitor.json', run_dir / 'warmup-updates.jsonl',
                                                 run_dir / 'warmup-monitor.jsonl', run_dir / 'warmup')]
        generation_train.main()
    elif mode == 'gate':
        run_dir, identity = Path(args[0]), args[1]
        import weight_gate
        sys.exit(weight_gate.main(['--amendment', str(f / 'gate.json'), '--amendment-sha256', gm.sha256(f / 'gate.json'),
                                   '--arm', 'clean', '--setting', 'selected', '--initializer', str(f / 'initial.pt'),
                                   '--initializer-sha256', gm.sha256(f / 'initial.pt'),
                                   '--exclude', str(f / 'holdback.json'), gm.sha256(f / 'holdback.json'),
                                   '--exclude', str(f / 'reserve.json'), gm.sha256(f / 'reserve.json'),
                                   '--out', str(run_dir / 'gate-result.json'), '--',
                                   *trainer(f, identity, run_dir / 'gate-updates.jsonl', run_dir / 'gate-monitor.jsonl',
                                            run_dir / 'gate', resume=state_dir(run_dir / 'warmup', 0))]))
    elif mode == 'train':  # args: warm-up folder, step name, save_dir, out, monitor-out
        warm, step, save_dir, out, monitor_out = (Path(a) for a in args)
        from metamon.rl.metamon_to_amago import MetamonAMAGOExperiment
        native, digests = MetamonAMAGOExperiment.train_step, []
        def recorded(e, batch, log_step):  # every microbatch the trainer steps on, before the step
            h = hashlib.sha256();tensor_digest(batch, h);digests.append(h.hexdigest())
            return native(e, batch, log_step)
        MetamonAMAGOExperiment.train_step = recorded
        import generation_train
        sys.argv = ['generation_train', *trainer(f, 'identity-monitor.json', out, monitor_out, save_dir, resume=state_dir(warm, 0))]
        generation_train.main()
        (f / f'{step}-batches.json').write_text(json.dumps(digests))


def tree(path):
    """Every file under path with its sha256 (relative names)."""
    return {p.relative_to(path).as_posix(): gm.sha256(p) for p in sorted(Path(path).rglob('*')) if p.is_file()}


def states(path):
    return {p.name: torch.load(p, map_location='cpu', weights_only=False) for p in sorted(Path(path).iterdir())
            if p.name.endswith(('.bin', '.pkl', '.pt'))}


class WarmupStopArguments(unittest.TestCase):
    def test_refuses_resume_and_an_existing_folder_before_any_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / 'run'
            with self.assertRaisesRegex(ValueError, 'not --resume'):warmup_stop.main([str(run_dir), '--resume', 'state'])
            self.assertFalse(run_dir.exists())
            run_dir.mkdir()
            with self.assertRaises(FileExistsError):warmup_stop.main([str(run_dir), '--out', 'x'])


@unittest.skipUnless(os.environ.get('UU_NATIVE_MONITOR_TESTS') == '1',
                     'Native CPU run: set UU_NATIVE_MONITOR_TESTS=1 in the metamon runtime (reported as skipped otherwise)')
class NativeLaunchLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='uu-g3-launch-native-');f = cls.fixture = Path(cls.tmp.name)
        root = f / 'data/pile-0/UUKakuna/metamon';pile = root / 'gen9uu';pile.mkdir(parents=True);(f / 'cache').mkdir()
        rows, names = [], []
        for i in range(24):
            battle, player = 100 + i // 2, ('p1', 'p2')[i % 2]
            name = pile / f'gen9uu-{battle}_1500_alpha{i % 2}_vs_beta{i % 2}_01-01-2026_WIN.json.lz4'
            name.write_text(json.dumps(dict(seed=i, turns=6 + i % 9)));names.append(name)
            rows.append(dict(block='b0', battle_tag=f'battle-{battle}', player=player, sha256=gm.sha256(name), file=name.name, sourcePile=0))
        (f / 'data/manifest.json').write_text(json.dumps(dict(kept=rows)))
        (f / 'tiny.gin').write_text(tgm.TINY_GIN.format(finetune=tgm.VENDOR / 'metamon/rl/configs/training/finetune.gin'))
        (f / 'mix.yaml').write_text(f'replay_weight: 0.0\nformats: [gen9uu]\ncustom_replays:\n  - dir: {root}\n    weight: 1.0\n')
        cls.launch('checkpoint', [str(tgm.HERE / 'test_generation_monitor.py'), '--native-helper', 'checkpoint', str(f), 'build'])
        build = json.loads(cls.last.stdout.strip().splitlines()[-1])
        holdback = twg.reserve(f / 'holdback.json', 1, 'holdback');twg.reserve(f / 'reserve.json', 2, 'reserve')
        twg.registration(f, dict(sample=dict(seed=20261109, battles=8), settings=dict(selected=twg.SELECTED),
                                 bounds=dict(selected=twg.LOOSE)), gm.sha256(f / 'initial.pt'), holdback, 2)
        def population(members, label):
            members = [dict(path=str(p), sha256=gm.sha256(p), battleId=p.name.split('_')[0]) for p in members]
            path = f / f'{label}-population.json';path.write_text(json.dumps(dict(schema=gm.POPULATION_SCHEMA, povs=members)))
            return dict(manifest=str(path), manifestSha256=gm.sha256(path), povs=len(members), battles=len(members) // 2, povsPerBattle=2)
        critics = dict(nStep1=dict(checkpoint=str(f / 'n1.pt'), checkpointSha256=gm.sha256(f / 'n1.pt'), nStep=1),
                       nStep32=dict(checkpoint=str(f / 'n32.pt'), checkpointSha256=gm.sha256(f / 'n32.pt'), nStep=32))
        final = tgm.EPOCHS * WARMUP
        (f / 'monitor.json').write_text(json.dumps(dict(
            schema=gm.CONFIG_SCHEMA, referenceCheckpoint=str(f / 'initial.pt'), referenceCheckpointSha256=gm.sha256(f / 'initial.pt'),
            deployedGammaIndex=-1, deployedGamma=build['gammas'][-1], scalarEveryUpdates=5,
            scalarExtraUpdates=[0, WARMUP, WARMUP + 1, 2 * WARMUP], fixedNLLUpdates=[0, WARMUP, 2 * WARMUP], finalUpdate=final,
            criticWarmupUpdates=WARMUP, nativeLogIntervalMicrobatches=build['logInterval'], intervalLevel=.95,
            populations=dict(train=population(names[:8], 'train'), reserve=population(names[18:24], 'reserve')),
            criticWeightDiagnostics=critics)))
        common = dict(purpose='launch-layout-test', rewardFunction='AggressiveShapedReward', actorWarmupUpdates=WARMUP,
                      baseSha256=gm.sha256(f / 'initial.pt'),
                      dataProof=dict(manifestSha256=gm.sha256(f / 'data/manifest.json'), verifiedPOVs={str(root.resolve()): len(rows)}))
        (f / 'identity-monitor.json').write_text(json.dumps(dict(common, monitor=dict(configSha256=gm.sha256(f / 'monitor.json')))))
        (f / 'identity-off.json').write_text(json.dumps(dict(common, monitor=None)))
        me = str(Path(__file__).resolve())
        cls.warm = cls.launch('warm', [me, '--launch-helper', 'warmup', str(f), str(f / 'arm'), 'identity-monitor.json'])
        cls.warm_off = cls.launch('warm-off', [me, '--launch-helper', 'warmup', str(f), str(f / 'off'), 'identity-off.json'])
        cls.interrupted = cls.launch('interrupt', [me, '--launch-helper', 'interrupt', str(f), str(f / 'driver')])
        # In place, as the qualified split-resume: a copy of the warm-up folder, trained inside it with appended logs.
        shutil.copytree(f / 'arm', f / 'inplace')
        cls.before = tree(f / 'arm/warmup')
        cls.gate = cls.launch('gate', [me, '--launch-helper', 'gate', str(f), str(f / 'arm'), 'identity-monitor.json'])
        cls.gate_off = cls.launch('gate-off', [me, '--launch-helper', 'gate', str(f), str(f / 'off'), 'identity-off.json'])
        a = f / 'arm'
        # The monitor journal continues across the resume (the monitor validates it against its cadence), so the
        # training run appends to the warm-up's journal; only its folder and update log are its own.
        cls.separate = cls.launch('train-separate', [me, '--launch-helper', 'train', str(f), str(a / 'warmup'), 'separate', str(a / 'train'),
                                                  str(a / 'train-updates.jsonl'), str(a / 'warmup-monitor.jsonl')])
        cls.fresh = cls.launch('train-fresh-journal', [me, '--launch-helper', 'train', str(f), str(a / 'warmup'), 'fresh', str(a / 'fresh'),
                                                       str(a / 'fresh-updates.jsonl'), str(a / 'fresh-monitor.jsonl')])
        i = f / 'inplace'
        cls.inplace = cls.launch('train-inplace', [me, '--launch-helper', 'train', str(f), str(i / 'warmup'), 'inplace', str(i / 'warmup'),
                                                str(i / 'warmup-updates.jsonl'), str(i / 'warmup-monitor.jsonl')])
        cls.after = tree(f / 'arm/warmup')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def launch(cls, name, argv):
        with (cls.fixture / f'{name}.log').open('w') as log:
            cls.last = subprocess.run([sys.executable, *argv], cwd=tgm.ROOT, env=tgm.environment(cls.fixture),
                                      stdout=subprocess.PIPE, stderr=log, text=True, timeout=3600)
        return cls.last

    def log(self, name):
        return (self.fixture / f'{name}.log').read_text()[-3000:]

    def updates(self, path, start=0):
        return [{k: v for k, v in r.items() if k != 'wallSeconds'}
                for r in (json.loads(s) for s in Path(path).read_text().splitlines())][start:]

    def test_warm_up_stops_at_its_epoch_0_checkpoint_like_the_qualified_split_stop(self):
        f = self.fixture
        for name, result in (('warm', self.warm), ('warm-off', self.warm_off), ('interrupt', self.interrupted)):
            self.assertEqual(result.returncode, 75, f'{name}: ' + self.log(name))
        ready = json.loads((f / 'arm/warmup/run/ckpts/policy_weights/policy_epoch_0.ready.json').read_text())
        self.assertEqual((ready['epoch'], ready['updates']), (0, WARMUP))
        self.assertFalse(state_dir(f / 'arm/warmup', 1).exists())
        mine, qualified = states(state_dir(f / 'arm/warmup', 0)), states(state_dir(f / 'driver/warmup', 0))
        self.assertEqual(mine.keys(), qualified.keys());self.assertTrue(any('optimizer' in k for k in mine))
        for key in mine:self.assertTrue(tgm.files_equal(mine[key], qualified[key]), key)
        policy = lambda d: torch.load(d / 'warmup/run/ckpts/policy_weights/policy_epoch_0.pt', weights_only=True)
        self.assertTrue(tgm.files_equal(policy(f / 'arm'), policy(f / 'driver')))
        self.assertEqual(self.updates(f / 'arm/warmup-updates.jsonl'), self.updates(f / 'driver/warmup-updates.jsonl'))

    def test_gate_with_a_monitor_bound_identity_reports_what_it_reports_without_one(self):
        self.assertEqual(self.gate.returncode, 0, self.log('gate'));self.assertEqual(self.gate_off.returncode, 0, self.log('gate-off'))
        bound = json.loads((self.fixture / 'arm/gate-result.json').read_text())
        unbound = json.loads((self.fixture / 'off/gate-result.json').read_text())
        self.assertEqual(bound['warmed']['updates'], WARMUP);self.assertEqual(bound['optimizerSteps'], 0)
        self.assertTrue(bound['passed']);self.assertEqual(len(bound['rows']), 8 * 2 // tgm.MICROBATCH)
        for key in ('rows', 'summary', 'sampledPOVs', 'filter', 'warmed', 'failures', 'passed'):
            self.assertEqual(bound[key], unbound[key], key)
        self.assertIn('"kind": "install"', (self.fixture / 'arm/gate-monitor.jsonl').read_text())  # the monitor was installed

    def test_training_in_a_separate_folder_equals_training_in_place_and_keeps_the_warm_up(self):
        f = self.fixture
        self.assertEqual(self.separate.returncode, 0, self.log('train-separate'))
        self.assertEqual(self.inplace.returncode, 0, self.log('train-inplace'))
        final = tgm.EPOCHS - 1
        separate, inplace = (json.loads((f / f'{s}-batches.json').read_text()) for s in ('separate', 'inplace'))
        self.assertEqual(len(separate), (tgm.EPOCHS - 1) * WARMUP * tgm.ACCUMULATE);self.assertEqual(separate, inplace)
        warm_rows = len(self.updates(f / 'arm/warmup-updates.jsonl'))
        self.assertEqual(self.updates(f / 'arm/train-updates.jsonl'), self.updates(f / 'inplace/warmup-updates.jsonl', warm_rows))
        a, b = states(state_dir(f / 'arm/train', final)), states(state_dir(f / 'inplace/warmup', final))
        self.assertEqual(a.keys(), b.keys())
        for key in a:self.assertTrue(tgm.files_equal(a[key], b[key]), key)
        policy = lambda d: torch.load(d / 'run/ckpts/policy_weights' / f'policy_epoch_{final}.pt', weights_only=True)
        self.assertTrue(tgm.files_equal(policy(f / 'arm/train'), policy(f / 'inplace/warmup')))
        # Monitor rows: the warm-up's journal, continued by the separate run, equals the one continued in place.
        clean = lambda rows: {k: {n: v for n, v in r.items() if not n.startswith('segment') and n != 'evalSeconds'} for k, r in rows.items()}
        self.assertEqual(clean(gm.effective_rows(f / 'arm/warmup-monitor.jsonl')), clean(gm.effective_rows(f / 'inplace/warmup-monitor.jsonl')))
        # A fresh journal cannot continue a resumed monitor: the run refuses before its first update.
        self.assertNotEqual(self.fresh.returncode, 0)
        self.assertIn('Monitor journal differs from registration', self.log('train-fresh-journal'))
        self.assertFalse((f / 'fresh-batches.json').exists())
        # The retained warm-up: untouched by the gate and the separate training run; in place, epoch 0 is pruned.
        self.assertEqual(self.before, self.after)
        self.assertTrue(state_dir(f / 'arm/warmup', 0).is_dir())
        self.assertFalse(state_dir(f / 'inplace/warmup', 0).exists())


if __name__ == '__main__':
    if sys.argv[1:2] == ['--launch-helper']:helper(*sys.argv[2:])
    else:unittest.main()
