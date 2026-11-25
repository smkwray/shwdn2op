"""Production monitor tests: unit math/cadence/journal plus native generation_train runs.

The native tests drive the real entry point (generation_train.main -> metamon
finetune -> amago Experiment) on CPU with a tiny gin-shrunk Kakuna architecture,
a synthetic initial checkpoint and synthetic in-memory trajectories. Only the
replay file reader is replaced; model, optimizer, scheduler, accumulation,
checkpointing, resume and the monitor are the production code paths.
"""
import copy
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

import generation_monitor as gm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VENDOR = ROOT / 'vendor/metamon'
PRODUCTION = dict(scalarEveryUpdates=100, scalarExtraUpdates=[0, 1000, 1001, 2000],
                  fixedNLLUpdates=[0, 1000, 2000, 6000], finalUpdate=16000, criticWarmupUpdates=1000)


def config(**overrides):
    population = dict(manifest='m.json', manifestSha256='0' * 64, povs=4, battles=2, povsPerBattle=2)
    critics = dict(nStep1=dict(checkpoint='n1.pt', checkpointSha256='1' * 64, nStep=1),
                   nStep32=dict(checkpoint='n32.pt', checkpointSha256='2' * 64, nStep=32))
    row = dict(schema=gm.CONFIG_SCHEMA, referenceCheckpoint='e34.pt', referenceCheckpointSha256='0' * 64,
               deployedGammaIndex=-1, deployedGamma=.999, nativeLogIntervalMicrobatches=300, intervalLevel=.95,
               populations=dict(train=dict(population), reserve=dict(population)), criticWeightDiagnostics=critics,
               **PRODUCTION)
    row.update(overrides)
    return row


class UnitTests(unittest.TestCase):
    def write(self, value):
        handle = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
        json.dump(value, handle);handle.close();self.addCleanup(os.unlink, handle.name)
        return handle.name

    def test_config_has_no_silent_defaults(self):
        loaded, digest = gm.load_config(self.write(config()))
        self.assertEqual(len(digest), 64)
        for key in gm.CONFIG_KEYS:
            row = config();del row[key]
            with self.assertRaisesRegex(ValueError, 'keys differ'):gm.load_config(self.write(row))
        with self.assertRaisesRegex(ValueError, 'keys differ'):gm.load_config(self.write(config(extra=1)))
        for bad in [dict(deployedGammaIndex=0), dict(deployedGamma=1), dict(scalarExtraUpdates=[1001, 1000]),
                    dict(fixedNLLUpdates=[0, 20000]), dict(intervalLevel=1.)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):gm.load_config(self.write(config(**bad)))
        unpaired = config();unpaired['populations']['reserve']['povs'] = 5
        with self.assertRaisesRegex(ValueError, 'POV count'):gm.load_config(self.write(unpaired))

    def test_config_binds_one_n1_and_one_n32_critic(self):
        swapped = config();c = swapped['criticWeightDiagnostics']
        c['nStep1'], c['nStep32'] = c['nStep32'], c['nStep1']  # an n-step 32 checkpoint filed as n-step 1
        with self.assertRaisesRegex(ValueError, 'n-step 1 checkpoint'):gm.load_config(self.write(swapped))
        same = config();same['criticWeightDiagnostics']['nStep32']['checkpointSha256'] = '1' * 64
        with self.assertRaisesRegex(ValueError, 'different checkpoints'):gm.load_config(self.write(same))
        one = config();del one['criticWeightDiagnostics']['nStep32']
        with self.assertRaisesRegex(ValueError, 'exactly'):gm.load_config(self.write(one))
        extra = config();extra['criticWeightDiagnostics']['nStep1']['beta'] = 1.
        with self.assertRaisesRegex(ValueError, 'keys differ'):gm.load_config(self.write(extra))

    def test_weight_stats_use_only_valid_decisions(self):
        # Valid decisions carry 1, 2, 3, 100 (one clipped high); padding/missing positions carry extreme values.
        weights = torch.tensor([[[1.], [2.], [1e6]], [[3.], [100.], [0.]]])
        mask = torch.tensor([[[True], [True], [False]], [[True], [True], [False]]])
        row = gm.weight_stats(weights, mask, (1e-6, 100.))
        valid = torch.tensor([1., 2., 3., 100.], dtype=torch.float64)
        self.assertEqual((row['decisions'], row['excludedPositions']), (4, 2))
        self.assertAlmostEqual(row['mean'], 26.5);self.assertAlmostEqual(row['std'], float(valid.std(unbiased=False)))
        self.assertAlmostEqual(row['kishESS'], 106 ** 2 / 10014);self.assertAlmostEqual(row['essFraction'], 106 ** 2 / 10014 / 4)
        self.assertEqual((row['max'], row['clippedHighFraction'], row['clippedLowFraction'], row['clippedFraction']), (100., .25, 0., .25))
        self.assertAlmostEqual(row['maxOverMean'], 100 / 26.5)
        self.assertAlmostEqual(row['quantiles']['p50'], 2.5);self.assertEqual(sorted(row['quantiles']),
                                                                             ['p01', 'p05', 'p10', 'p25', 'p50', 'p75', 'p90', 'p95', 'p99'])
        everything = gm.weight_stats(weights, torch.ones_like(mask), (1e-6, 100.))
        self.assertNotAlmostEqual(everything['essFraction'], row['essFraction'])  # ignoring the mask is visible
        with self.assertRaisesRegex(ValueError, 'shape'):gm.weight_stats(weights, mask[..., 0], (1e-6, 100.))
        with self.assertRaisesRegex(ValueError, 'shape'):gm.weight_stats(weights, mask.float(), (1e-6, 100.))
        with self.assertRaisesRegex(ValueError, 'Invalid'):gm.weight_stats(weights, torch.zeros_like(mask), (1e-6, 100.))

    def test_critic_summary_pools_exact_sums_per_critic(self):
        path = Path(self.write([]));path.write_text('')
        mask = torch.ones((1, 4, 1), dtype=torch.bool)
        stats = lambda *w: gm.weight_stats(torch.tensor(w).view(1, 4, 1), mask, (1e-6, 100.))
        rows = [dict(kind='segment', startUpdates=0),
                dict(kind='scalar', updates=0, criticWeights=dict(nStep1=stats(1., 1., 1., 1.), nStep32=stats(1., 1., 1., 9.))),
                dict(kind='scalar', updates=100, criticWeights=dict(nStep1=stats(1., 1., 1., 1.), nStep32=stats(4., 4., 4., 4.)),
                     trainingWeights=stats(2., 2., 2., 2.))]
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        summary = gm.critic_weight_summary(path)
        self.assertEqual(summary['nStep1']['pooledESSFraction'], 1.)
        self.assertAlmostEqual(summary['nStep32']['pooledESSFraction'], 28 ** 2 / (3 + 81 + 64) / 8)
        self.assertEqual((summary['nStep32']['rows'], summary['trainingWeights']['rows']), (2, 1))

    def test_production_cadence_matches_readiness_proposal(self):
        scalar, fixed = gm.scalar_updates(config()), gm.fixed_updates(config())
        self.assertEqual(scalar[:3], [0, 100, 200]);self.assertIn(1001, scalar);self.assertEqual(scalar[-1], 16000)
        self.assertEqual(len(scalar), 162)  # 0..16000 every 100 plus the first actor update 1001
        self.assertEqual(set(scalar) - set(range(0, 16001, 100)), {1001})
        self.assertEqual(fixed, [0, 1000, 2000, 6000, 16000])

    def test_missing_or_nonfinite_values_fail_loudly(self):
        for value in [float('nan'), float('inf'), None, [0., float('nan')]]:
            with self.subTest(value=value), self.assertRaises(ValueError):gm.check_row(dict(x=value), ('x',))
        with self.assertRaisesRegex(ValueError, 'Missing'):gm.check_row({}, ('x',))
        p = torch.tensor([[[[.5, .5]]]]);a = torch.zeros((1, 1, 1), dtype=torch.long);m = torch.ones_like(a, dtype=torch.bool)
        with self.assertRaises(ValueError):gm.summarize(p * float('nan'), p, a, m)
        with self.assertRaises(ValueError):gm.summarize(p, p, a, m, torch.full((1, 1, 1), float('inf')))
        with self.assertRaises(ValueError):gm.cluster_interval([(float('inf'), 2), (1., 2)], .95)
        with self.assertRaises(ValueError):gm.cluster_interval([(1., 2)], .95)

    def test_battle_clustered_interval(self):
        row = gm.cluster_interval([(3., 2), (1., 2), (8., 4)], .95)
        se = math.sqrt(3 / 2 * 8) / 8
        self.assertAlmostEqual(row['nll'], 1.5);self.assertAlmostEqual(row['standardError'], se)
        self.assertAlmostEqual(row['ci'][1] - row['nll'], 1.959963984540054 * se)
        # Treating the two POVs of one battle as independent units would shrink the interval.
        split = gm.cluster_interval([(1.5, 1), (1.5, 1), (.5, 1), (.5, 1), (4., 2), (4., 2)], .95)
        self.assertLess(split['standardError'], se)

    def test_preserved_restores_every_rng_and_flag(self):
        module = torch.nn.Sequential(torch.nn.Dropout(.5), torch.nn.Linear(2, 2)).train()
        states = (torch.get_rng_state(), np.random.get_state()[1].copy(), random.getstate())
        with gm.Preserved(list(module.modules()), torch.device('cpu')):
            module.eval();torch.rand(3);np.random.rand(3);random.random()
        self.assertTrue(all(m.training for m in module.modules()))
        self.assertTrue(torch.equal(states[0], torch.get_rng_state()))
        self.assertTrue(np.array_equal(states[1], np.random.get_state()[1]));self.assertEqual(states[2], random.getstate())

    def test_journal_supersedes_crashed_rows_and_rejects_gaps(self):
        c = config(finalUpdate=300, scalarExtraUpdates=[0], fixedNLLUpdates=[0], criticWarmupUpdates=0)
        path = Path(self.write([]));path.write_text('')
        def rows(*items):
            with path.open('a') as stream:
                for kind, u in items:stream.write(json.dumps(dict(kind=kind, updates=u, startUpdates=u)) + '\n')
        rows(('segment', 0), ('scalar', 0), ('fixed', 0), ('scalar', 100), ('scalar', 200))
        with self.assertRaisesRegex(ValueError, 'missing'):gm.validate_journal(path, c)
        self.assertEqual(gm.validate_journal(path, c, reached=200)['scalarRows'], 3)
        rows(('segment', 100), ('scalar', 200), ('scalar', 300), ('fixed', 300))  # crash after 200, resume at 100
        self.assertEqual(gm.validate_journal(path, c)['scalarRows'], 4)
        rows(('scalar', 300))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):gm.validate_journal(path, c)

    def test_base_or_bc_forward_outside_native_log_step_stops_training(self):
        monitor = gm.ProductionMonitor.__new__(gm.ProductionMonitor)
        monitor.e = SimpleNamespace(grad_update_counter=5);monitor.before = 5
        monitor.calls, monitor.auxiliary, monitor.skipped = [1, 0], 0, 0
        with self.assertRaisesRegex(RuntimeError, 'outside the native log step'):monitor.end_step(None, False, {}, False)
        monitor.calls = [1, 1]
        with self.assertRaisesRegex(RuntimeError, 'outside the native log step'):monitor.end_step(None, False, {}, False)
        monitor.calls = [0, 0];monitor.first = True;monitor.started = 0;monitor.e.grad_update_counter = 6
        with self.assertRaisesRegex(RuntimeError, 'gradient accumulation'):monitor.end_step(None, False, {}, False)


# ---------------------------------------------------------------------------
# Native production entry point on a tiny synthetic fixture.

TINY_GIN = """import training_attention
include '{finetune}'
traj_encoders.TformerTrajEncoder.attention_type = @training_attention.WindowSDPA
amago.nets.transformer.SigmaReparam.fast_init = True
MetamonAMAGOExperiment.always_save_latest = False
agent.MultiTaskAgent.n_step = 32
MetamonAMAGOExperiment.learning_rate = 3e-5
MetamonAMAGOExperiment.lr_warmup_steps = 1000
custom_agent.ISAdvantageFilter.seq_p_low = None
custom_agent.MetamonFinetuneAgent.bc_coeff = 0.0
MetamonAMAGOExperiment.max_seq_len = 12
MetamonPerceiverTstepEncoder.extra_emb_dim = 4
MetamonPerceiverTstepEncoder.d_model = 16
MetamonPerceiverTstepEncoder.n_layers = 1
MetamonPerceiverTstepEncoder.n_heads = 2
MetamonPerceiverTstepEncoder.latent_tokens = 2
traj_encoders.TformerTrajEncoder.n_layers = 1
traj_encoders.TformerTrajEncoder.n_heads = 2
traj_encoders.TformerTrajEncoder.d_ff = 32
traj_encoders.TformerTrajEncoder.d_model = 16
MetamonMaskedResidualActor.feature_dim = 16
MetamonMaskedResidualActor.residual_ff_dim = 16
MetamonMaskedResidualActor.residual_blocks = 1
actor_critic.NCriticsTwoHot.d_hidden = 16
actor_critic.NCriticsTwoHot.n_layers = 2
MultiTaskAgent.num_critics = 2
"""
EPOCHS, STEPS, MICROBATCH, ACCUMULATE = 3, 1000, 2, 2


def synthetic_loader():
    """Replace only the replay reader: deterministic trajectories from each file's seed."""
    from metamon.data.parsed_replay_dset import MetamonDataset
    def load(self, filename):
        spec = json.loads(Path(filename).read_text());rng = np.random.default_rng(spec['seed']);turns = spec['turns']
        obs = {}
        for key, space in self.observation_space.gym_space.spaces.items():
            if np.issubdtype(space.dtype, np.integer):
                draw = lambda: rng.integers(max(int(np.min(space.low)), 0), min(int(np.max(space.high)), 60) + 1,
                                            size=space.shape).astype(space.dtype)
            else:
                draw = lambda: rng.uniform(-1, 1, size=space.shape).astype(space.dtype)
            obs[key] = [draw() for _ in range(turns + 1)]
        n = self.action_space.gym_space.n;chosen = rng.integers(0, n, size=turns).tolist()
        legal = [set(rng.choice(n, size=4, replace=False).tolist()) | {c} for c in chosen]
        missing = [False] * turns
        if turns > 4:missing[2] = True;chosen[2] = -1
        rewards = rng.normal(0, 1, size=turns).astype(np.float32);dones = np.zeros(turns, dtype=bool);dones[-1] = True
        return obs, dict(chosen=chosen, legal=legal, missing=missing), rewards, dones
    MetamonDataset.load_filename = load


def environment(fixture):
    return dict(os.environ, PYTHONPATH=f'{VENDOR}:{HERE}', CUDA_VISIBLE_DEVICES='', ACCELERATE_USE_CPU='true',
                METAMON_CACHE_DIR=str(fixture / 'cache'), UU_BASE_GIN=str(fixture / 'tiny.gin'),
                UU_KAKUNA_CKPT=str(fixture / 'initial.pt'), HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                WANDB_MODE='disabled', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                OPENBLAS_NUM_THREADS='1', TORCHDYNAMO_DISABLE='1', AMAGO_FLEX_TRAIN_EAGER='1')


def native_arguments(fixture, run):
    return ['--run_name', 'run', '--save_dir', str(fixture / run), '--base_model', 'UUKakuna', '--base_checkpoint', '34',
            '--dataset_config', str(fixture / 'mix.yaml'), '--train_gin_config', str(fixture / 'tiny.gin'),
            '--reward_function', 'AggressiveShapedReward', '--epochs', str(EPOCHS), '--steps_per_epoch', str(STEPS),
            '--batch_size_per_gpu', str(MICROBATCH), '--grad_accum', str(ACCUMULATE), '--ckpt_interval', '1',
            '--dloader_workers', '0', '--async_env_mp_context', 'spawn', '--eval_gens']


def helper(mode, fixture, run, *extra):
    """Subprocess body: one native process per run, like production."""
    fixture = Path(fixture);torch.set_num_threads(1);synthetic_loader()
    if mode == 'checkpoint':
        import metamon
        from metamon.rl.pretrained import get_pretrained_model
        from metamon.rl.train import create_offline_rl_trainer
        from metamon.rl.dataset_config import load_dataset_config, build_dataset
        torch.manual_seed(11);pretrained = get_pretrained_model('UUKakuna')
        dataset = build_dataset(load_dataset_config(str(fixture / 'mix.yaml')), pretrained.observation_space,
                                pretrained.action_space, pretrained.reward_function)
        e = create_offline_rl_trainer(ckpt_dir=str(fixture / 'build'), run_name='build',
            model_gin_config=pretrained.model_gin_config_path, train_gin_config=str(fixture / 'tiny.gin'),
            obs_space=pretrained.observation_space, action_space=pretrained.action_space,
            reward_function=pretrained.reward_function, amago_dataset=dataset, eval_gens=[],
            dloader_workers=0, epochs=1, steps_per_epoch=1, batch_size_per_gpu=1,
            manual_gin_overrides=pretrained.gin_overrides)
        e.start()
        hare = {k: v.detach().cpu().clone() for k, v in e.policy.state_dict().items()
                if not k.startswith(('_tortoise_', '_base_', '_bc_actor'))}
        torch.save(hare, fixture / 'initial.pt')
        poisoned = {k: v.clone() for k, v in hare.items()}
        weight = next(k for k in poisoned if k.startswith('actor.') and poisoned[k].is_floating_point())
        poisoned[weight][...] = float('nan');torch.save(poisoned, fixture / 'poisoned.pt')
        # Diagnostic critics: 'n1' has an all-zero critic (constant Q, so every valid weight is equal); 'n32' has a
        # perturbed critic. Their rows must differ in exactly that way if critics are kept apart.
        n1 = {k: v.clone() for k, v in hare.items()};n32 = {k: v.clone() for k, v in hare.items()}
        generator = torch.Generator().manual_seed(32)
        for k in hare:
            if k.startswith('critics.') and hare[k].is_floating_point():
                n1[k].zero_();n32[k] += .5 * torch.randn(hare[k].shape, generator=generator)
        torch.save(n1, fixture / 'n1.pt');torch.save(n32, fixture / 'n32.pt')
        print(json.dumps(dict(gammas=[float(g) for g in e.policy.gammas], logInterval=e.log_interval)))
        return
    import generation_train
    if mode == 'interrupt':
        original = generation_train.save_training_checkpoint
        def interrupted(e, save, identity, keep=2):
            original(e, save, identity, keep)
            if e.epoch == int(extra[0]):os._exit(75)
        generation_train.save_training_checkpoint = interrupted
    resume = ['--resume', str(fixture / 'split/run/ckpts/training_states/run_epoch_0')] if mode == 'resume' else []
    monitor = [] if run == 'off' else ['--monitor-config', str(fixture / extra[-1]), '--monitor-out', str(fixture / (run + '-monitor.jsonl'))]
    identity = fixture / ('identity-off.json' if run == 'off' else 'identity-' + extra[-1])
    sys.argv = ['generation_train', '--out', str(fixture / (run + '-updates.jsonl')), '--identity', str(identity),
                '--seed', '2718', '--critic-warmup-updates', '1000', '--actor-warmup-updates', '1000', *resume, *monitor,
                '--', *native_arguments(fixture, run)]
    generation_train.main()


def files_equal(a, b):
    if isinstance(a, torch.Tensor):return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, np.ndarray):return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):return isinstance(b, dict) and a.keys() == b.keys() and all(files_equal(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):return type(a) == type(b) and len(a) == len(b) and all(files_equal(x, y) for x, y in zip(a, b))
    return a == b


@unittest.skipUnless(os.environ.get('UU_NATIVE_MONITOR_TESTS') == '1',
                     'Native CPU run: set UU_NATIVE_MONITOR_TESTS=1 in the metamon runtime (reported as skipped otherwise)')
class NativeProductionEntryPoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='uu-monitor-native-');f = cls.fixture = Path(cls.tmp.name)
        pile = f / 'pile/UUKakuna/metamon/gen9uu';pile.mkdir(parents=True);(f / 'cache').mkdir()
        names = []
        for i in range(24):
            name = pile / f'gen9uu-{100 + i // 2}_1500_alpha{i % 2}_vs_beta{i % 2}_01-01-2026_WIN.json.lz4'
            name.write_text(json.dumps(dict(seed=i, turns=6 + i % 9)));names.append(name)
        (f / 'tiny.gin').write_text(TINY_GIN.format(finetune=VENDOR / 'metamon/rl/configs/training/finetune.gin'))
        (f / 'mix.yaml').write_text(f'replay_weight: 0.0\nformats: [gen9uu]\ncustom_replays:\n  - dir: {pile.parent}\n    weight: 1.0\n')
        cls.run_helper('checkpoint', 'build', check=True)
        build = json.loads(cls.last.stdout.strip().splitlines()[-1])
        def population(members, label):
            rows = [dict(path=str(p), sha256=gm.sha256(p), battleId=p.name.split('_')[0]) for p in members]
            path = f / f'{label}-population.json';path.write_text(json.dumps(dict(schema=gm.POPULATION_SCHEMA, povs=rows)))
            return dict(manifest=str(path), manifestSha256=gm.sha256(path), povs=len(rows), battles=len(rows) // 2, povsPerBattle=2)
        populations = dict(train=population(names[:8], 'train'), reserve=population(names[18:24], 'reserve'))
        final = EPOCHS * STEPS
        critics = dict(nStep1=dict(checkpoint=str(f / 'n1.pt'), checkpointSha256=gm.sha256(f / 'n1.pt'), nStep=1),
                       nStep32=dict(checkpoint=str(f / 'n32.pt'), checkpointSha256=gm.sha256(f / 'n32.pt'), nStep=32))
        for label, reference in [('monitor.json', 'initial.pt'), ('poisoned-monitor.json', 'poisoned.pt')]:
            row = dict(schema=gm.CONFIG_SCHEMA, referenceCheckpoint=str(f / reference),
                       referenceCheckpointSha256=gm.sha256(f / reference), deployedGammaIndex=-1,
                       deployedGamma=build['gammas'][-1], scalarEveryUpdates=100,
                       scalarExtraUpdates=[0, 1000, 1001, 2000], fixedNLLUpdates=[0, 1000, 2000], finalUpdate=final,
                       criticWarmupUpdates=1000, nativeLogIntervalMicrobatches=build['logInterval'],
                       intervalLevel=.95, populations=populations, criticWeightDiagnostics=critics)
            (f / label).write_text(json.dumps(row))
            (f / ('identity-' + label)).write_text(json.dumps(dict(purpose='monitor-test', rewardFunction='AggressiveShapedReward', actorWarmupUpdates=1000,
                monitor=dict(configSha256=gm.sha256(f / label)))))
        (f / 'identity-off.json').write_text(json.dumps(dict(purpose='monitor-test', rewardFunction='AggressiveShapedReward',
                                                          actorWarmupUpdates=1000, monitor=None)))
        cls.config = json.loads((f / 'monitor.json').read_text())
        cls.run_helper('full', 'on', 'monitor.json', check=True)
        cls.run_helper('full', 'off', check=True)
        interrupted = cls.run_helper('interrupt', 'split', '0', 'monitor.json')
        if interrupted.returncode != 75:raise AssertionError('Split run did not stop at its epoch-0 checkpoint')
        cls.run_helper('resume', 'split', 'monitor.json', check=True)
        cls.poisoned = cls.run_helper('full', 'poisoned', 'poisoned-monitor.json')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def run_helper(cls, mode, run, *extra, check=False):
        with (cls.fixture / f'{run}-{mode}.log').open('w') as log:
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--native-helper', mode, str(cls.fixture), run, *extra],
                                    cwd=ROOT, env=environment(cls.fixture), stdout=subprocess.PIPE, stderr=log, text=True, timeout=5400)
        cls.last = result
        if check and result.returncode:
            raise AssertionError(f'{mode}/{run} exited {result.returncode}: ' + (cls.fixture / f'{run}-{mode}.log').read_text()[-3000:])
        return result

    def journal(self, run):
        return gm.effective_rows(self.fixture / (run + '-monitor.jsonl'))

    def states(self, run, epoch):
        root = self.fixture / run / 'run/ckpts/training_states' / f'run_epoch_{epoch}'
        return {p.name: torch.load(p, map_location='cpu', weights_only=False) for p in sorted(root.iterdir())
                if p.name.endswith(('.bin', '.pkl', '.pt'))}

    def policy(self, run, epoch):
        return torch.load(self.fixture / run / 'run/ckpts/policy_weights' / f'policy_epoch_{epoch}.pt', map_location='cpu', weights_only=True)

    def updates(self, run):
        return [json.loads(s) for s in (self.fixture / (run + '-updates.jsonl')).read_text().splitlines()]

    def test_monitor_on_off_and_split_resume_leave_identical_training_state(self):
        final = EPOCHS - 1;reference = self.states('on', final)
        self.assertTrue(any('optimizer' in k for k in reference) and any('random' in k for k in reference))
        for run in ('off', 'split'):
            with self.subTest(run=run):
                states = self.states(run, final);self.assertEqual(states.keys(), reference.keys())
                for name, value in reference.items():
                    other = states[name]
                    if run == 'off' and isinstance(value, dict) and 'identity' in value:
                        # The only declared difference: each run binds its own identity (monitor config vs null).
                        self.assertEqual(value['identity'], gm.sha256(self.fixture / 'identity-monitor.json'))
                        self.assertEqual(other['identity'], gm.sha256(self.fixture / 'identity-off.json'))
                        value, other = ({k: v for k, v in x.items() if k != 'identity'} for x in (value, other))
                    self.assertTrue(files_equal(value, other), f'{run}:{name}')
                self.assertTrue(files_equal(self.policy('on', final), self.policy(run, final)))
        strip = lambda rows: [{k: v for k, v in r.items() if k != 'wallSeconds'} for r in rows]
        self.assertEqual(strip(self.updates('on')), strip(self.updates('off')))
        # Resumed monitor rows equal the uninterrupted ones (segment counters aside).
        clean = lambda rows: {k: {f: v for f, v in r.items() if not f.startswith('segment') and f != 'evalSeconds'}
                              for k, r in rows.items()}
        self.assertEqual(clean(self.journal('on')), clean(self.journal('split')))

    def test_registered_cadence_and_fields(self):
        rows = self.journal('on');scalar = sorted(u for k, u in rows if k == 'scalar')
        self.assertEqual(scalar, gm.scalar_updates(self.config))
        self.assertEqual(sorted(u for k, u in rows if k == 'fixed'), [0, 1000, 2000, 3000])
        self.assertIn(1001, scalar);self.assertNotIn(1002, scalar)
        self.assertEqual(rows[('scalar', 0)]['fixedE34KL'], 0.)  # nothing has moved at update 0
        self.assertGreater(rows[('scalar', 3000)]['fixedE34KL'], 0.)
        for (kind, u), row in rows.items():
            if kind == 'scalar':
                warm = u <= 1000
                self.assertEqual(row['criticWarmup'], warm, u)
                self.assertEqual('weightESS' in row, not warm, u)
                self.assertEqual(row['deployedGammaIndex'], -1)
                if not warm:self.assertTrue(0 < row['weightESS'] and 0 <= row['clippedWeightFraction'] <= 1)
            else:
                for name in ('train', 'reserve'):
                    self.assertEqual(row[name]['battles'] * 2, row[name]['povs'])
                    self.assertLess(row[name]['ci'][0], row[name]['nll']);self.assertGreater(row[name]['ci'][1], row[name]['nll'])
        self.assertEqual({rows[('fixed', u)]['reserve']['decisions'] for u in (0, 1000, 2000, 3000)}.__len__(), 1)

    def test_critic_weight_diagnostics_are_masked_and_kept_apart(self):
        rows = self.journal('on');excluded = 0
        for (kind, u), row in rows.items():
            if kind != 'scalar':continue
            n1, n32 = row['criticWeights']['nStep1'], row['criticWeights']['nStep32']
            # Same microbatch, same trainer valid-decision mask for both critics (and for the trainer's own weights).
            self.assertEqual(n1['decisions'], row['decisions']);self.assertEqual(n32['decisions'], row['decisions'])
            self.assertEqual(n1['excludedPositions'], n32['excludedPositions'])
            if 'trainingWeights' in row:self.assertEqual(row['trainingWeights']['decisions'], row['decisions'])
            excluded += n1['excludedPositions']
            # The constant n-step 1 critic gives equal weights; the perturbed n-step 32 critic does not.
            # Swapping the critics, sharing one, or averaging their advantages or statistics breaks one of these.
            self.assertGreater(n1['essFraction'], 1 - 1e-9, u);self.assertLess(n1['std'], 1e-4 * n1['mean'], u)
            self.assertLess(n32['essFraction'], .999, u);self.assertGreater(n32['std'], 1e-3 * n32['mean'], u)
        self.assertGreater(excluded, 0)  # padding and missing actions exist and are excluded
        summary = gm.critic_weight_summary(self.fixture / 'on-monitor.jsonl')
        self.assertEqual(summary['nStep1']['rows'], len(gm.scalar_updates(self.config)))
        self.assertGreater(summary['nStep1']['pooledESSFraction'], 1 - 1e-9)
        self.assertLess(summary['nStep32']['pooledESSFraction'], .999)
        self.assertEqual(summary['trainingWeights']['rows'], sum(u > 1000 for u in gm.scalar_updates(self.config)))

    def test_disabled_branches_run_only_on_native_log_steps(self):
        row = self.journal('on')[('scalar', EPOCHS * STEPS)]
        microbatches = EPOCHS * STEPS * ACCUMULATE
        # The runtime raises on any other base/BC forward; here both counters are exercised.
        self.assertEqual(row['segmentNativeAuxiliaryForwards'], len(range(0, microbatches, 300)))
        self.assertEqual(row['segmentNativeAuxiliaryForwards'] + row['segmentSkippedAuxiliaryMicrobatches'], microbatches)

    def test_critic_only_warmup_then_actor_ramp(self):
        rows = self.updates('on');initial = torch.load(self.fixture / 'initial.pt', weights_only=True)
        primary = lambda k: k.startswith(('tstep_encoder.', 'traj_encoder.', 'actor.'))
        self.assertTrue(all(torch.equal(v, initial[k]) for k, v in self.policy('on', 0).items() if primary(k)))
        self.assertFalse(all(torch.equal(v, initial[k]) for k, v in self.policy('on', 1).items() if primary(k)))
        # Rows are microbatches; 'updates' is the counter after the call, rates are pre-step.
        update = lambda r, i: r['updates'] if (i + 1) % ACCUMULATE == 0 else r['updates'] + 1
        by_update = {}
        for i, r in enumerate(rows):by_update.setdefault(update(r, i), []).append(r)
        self.assertEqual(sorted(by_update), list(range(1, EPOCHS * STEPS + 1)))
        for u, group in by_update.items():
            self.assertEqual(len(group), ACCUMULATE)
            self.assertEqual({r['criticWarmup'] for r in group}, {u <= 1000}, u)
            expected = 3e-5 * max(0., min(1., (u - 1000) / 1000))
            for r in group:self.assertAlmostEqual(r['actorLearningRate'], expected, delta=1e-20, msg=u)
        self.assertAlmostEqual(by_update[1001][0]['actorLearningRate'], 3e-8, delta=1e-20)
        self.assertEqual(by_update[2000][0]['actorLearningRate'], 3e-5)

    def test_nonfinite_monitor_value_stops_the_production_run(self):
        self.assertNotEqual(self.poisoned.returncode, 0)
        log = (self.fixture / 'poisoned-full.log').read_text()
        self.assertIn('nonfinite', log.lower())
        rows = gm.read_journal(self.fixture / 'poisoned-monitor.jsonl')
        self.assertFalse([r for r in rows if r['kind'] in ('scalar', 'fixed')])
        self.assertFalse((self.fixture / 'poisoned/run/ckpts/policy_weights/policy_epoch_0.pt').exists())


if __name__ == '__main__':
    if sys.argv[1:2] == ['--native-helper']:helper(*sys.argv[2:])
    else:unittest.main()
