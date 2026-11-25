"""Advantage-weight gate: sample rule, pooling and bounds, warm-up checks, and the native trainer path.

The native tests build the trainer through the production entry point (weight_gate.main -> generation_train.main ->
metamon finetune) on CPU with the tiny gin-shrunk Kakuna of test_generation_monitor, resumed from a real critic-only
warm-up checkpoint written by generation_train. They prove the gate reads the trainer's live objects through the
trainer's own step: a beta or clip changed in the trainer's gin reaches the gate's numbers; a stand-in for the runtime
filter class's call is what the gate reports (a gate computing its own weights would not see it); the trainer's
normalization mask is injected at every call; the decisions counted are exactly those the trainer's actor loss
averaged over (a gate recomputing a different mask would disagree); a warm-up checkpoint whose primary moved, or whose
counter is not the declared warm-up length, is refused; the initializer binding (identity baseSha256, --initializer
file, the init checkpoint the trainer's native entry loads) is mandatory and each mismatch is refused; and no parameter
moves.

The gate is also a launch condition: a caller that checks only the exit status must never proceed on an inadmissible
run. So a failed verdict exits FAILED_VERDICT with its result written (a pass exits 0), and a run missing its arm,
gated with another arm's registered initializer or warm-up checkpoint, or missing a registered exclusion is refused
before any forward and writes no result.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import unittest.mock

import torch

import generation_monitor as gm
import test_generation_monitor as tgm
import weight_gate as wg

SELECTED = dict(beta=3.0, clip_weights_low=1e-6, clip_weights_high=100.)
LOOSE = dict(minPooledESSFraction=0., minMedianRowESSFraction=0., maxMedianRowMaxWeightOverMeanPOVWeight=1e9,
             maxClippedHighFraction=1., maxClippedLowFraction=1.)
WARMUP = 10  # native fixture: one 10-update epoch, all critic-only; the production warm-up is 1000 updates (one epoch)
IMPOSSIBLE = dict(LOOSE, minPooledESSFraction=2.)  # Kish ESS/N never exceeds 1, so this setting always fails


def reserve(path, battles, label):
    """A complete reserved manifest of whole battles (filter_families.reserve_manifest format); returns its sha256."""
    inputs = [dict(sha256=hashlib.sha256(f'{label}-{b}-{p}'.encode()).hexdigest()) for b in range(battles) for p in ('p1', 'p2')]
    path.write_text(json.dumps(dict(complete=True, reservedFromFutureTraining=True, povs=len(inputs), inputs=inputs,
                                    battles=[dict(povIndexes=[2 * b, 2 * b + 1]) for b in range(battles)])))
    return gm.sha256(path)


def registration(root, gate, clean_sha, holdback_sha, reserve_battles):
    """A gate amendment and the hash-bound preregistration it amends; returns the amendment's path and sha256."""
    prereg = dict(training=dict(arms=dict(selected='Bound later in a concrete child; no sha256 registered here.',
                                          clean=f'Canonical reference SHA{clean_sha}.')),
                  data=dict(holdbackManifestSha256=holdback_sha, diagnosticReserve=dict(battles=reserve_battles)))
    (root / 'prereg.json').write_text(json.dumps(prereg))
    (root / 'gate.json').write_text(json.dumps(dict(amends='prereg.json', amendsSha256=gm.sha256(root / 'prereg.json'), gate=gate)))
    return root / 'gate.json', gm.sha256(root / 'gate.json')


def manifest_rows(battles):
    return [dict(block='b0', battle_tag=f'battle-{b}', player=p, sha256=hashlib.sha256(f'{b}{p}'.encode()).hexdigest(),
                 file=f'{b}-{p}.json.lz4', sourcePile=0) for b in range(battles) for p in ('p1', 'p2')]


def stats(decisions, povs, total, squares, top, high=0., low=0.):
    mean = total / decisions
    return dict(decisions=decisions, povs=povs, sumWeights=total, sumSquaredWeights=squares, essFraction=total * total / squares / decisions,
                maxOverMean=top / mean, clippedHighFraction=high, clippedLowFraction=low)


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        for name in ('tstep_encoder', 'traj_encoder', 'actor', 'critics'):setattr(self, name, torch.nn.Linear(2, 2))


class UnitTests(unittest.TestCase):
    def test_sample_is_a_seeded_whole_battle_rank(self):
        rows = manifest_rows(20)
        first = wg.sample(rows, 7, 5, set())
        self.assertEqual(first, wg.sample(list(reversed(rows)), 7, 5, set()))  # manifest order is irrelevant
        rank = sorted(range(20), key=lambda b: hashlib.sha256(f'7:b0:battle-{b}'.encode()).hexdigest())[:5]
        self.assertEqual(sorted((r['battle_tag'], r['player']) for r in first),
                         sorted((f'battle-{b}', p) for b in rank for p in ('p1', 'p2')))
        self.assertNotEqual({r['battle_tag'] for r in first}, {r['battle_tag'] for r in wg.sample(rows, 8, 5, set())})

    def test_sample_refuses_reserved_payloads_split_battles_and_short_manifests(self):
        rows = manifest_rows(6)
        with self.assertRaisesRegex(ValueError, 'Holdback/reserve'):wg.sample(rows, 1, 2, {rows[-1]['sha256']})
        with self.assertRaisesRegex(ValueError, 'both seats'):wg.sample(rows[:-1], 1, 2, set())
        with self.assertRaisesRegex(ValueError, 'gate needs 7'):wg.sample(rows, 1, 7, set())

    def test_pool_uses_exact_sums_and_row_medians(self):
        rows = [stats(10, 2, 10., 10., 1.), stats(30, 2, 60., 600., 40.), stats(20, 2, 20., 40., 5., high=.1, low=.05)]
        s = wg.pool(rows)
        self.assertAlmostEqual(s['pooledESSFraction'], 90. ** 2 / 650. / 60)
        self.assertAlmostEqual(s['medianRowESSFraction'], sorted(r['essFraction'] for r in rows)[1])
        self.assertAlmostEqual(s['maxRowMaxOverMean'], 20.)
        self.assertAlmostEqual(s['medianRowMaxWeightOverMeanPOVWeight'], sorted([.2, 20 * 2 / 30, 5 * 2 / 20])[1])
        self.assertAlmostEqual(s['clippedHighFraction'], 2. / 60);self.assertAlmostEqual(s['clippedLowFraction'], 1. / 60)

    def test_every_bound_can_fail_alone(self):
        summary = dict(pooledESSFraction=.1, medianRowESSFraction=.1, medianRowMaxWeightOverMeanPOVWeight=.5,
                       clippedHighFraction=.01, clippedLowFraction=.001)
        bounds = dict(minPooledESSFraction=.05, minMedianRowESSFraction=.03, maxMedianRowMaxWeightOverMeanPOVWeight=1.,
                      maxClippedHighFraction=.12, maxClippedLowFraction=.02)
        self.assertEqual(wg.verdict(summary, bounds), [])
        for key, value in [('pooledESSFraction', .049), ('medianRowESSFraction', .029), ('medianRowMaxWeightOverMeanPOVWeight', 1.01),
                           ('clippedHighFraction', .121), ('clippedLowFraction', .021)]:
            with self.subTest(key=key):self.assertEqual(len(wg.verdict(dict(summary, **{key: value}), bounds)), 1)

    def test_registration_is_hash_bound_and_complete(self):
        tmp = tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);root = Path(tmp.name)
        gate = dict(sample=dict(seed=1, battles=2), settings=dict(selected=SELECTED), bounds=dict(selected=LOOSE))
        path, digest = registration(root, gate, 'c' * 64, 'h' * 64, 3)
        sample, setting, bounds, registered = wg.load_gate(path, digest, 'selected', 'clean')
        self.assertEqual((sample, setting, bounds), (gate['sample'], SELECTED, LOOSE))
        self.assertEqual(registered, dict(arm='clean', initializerSha256='c' * 64, preregSha256=gm.sha256(root / 'prereg.json'),
                                          holdbackSha256='h' * 64, reserveBattles=3))
        self.assertIsNone(wg.load_gate(path, digest, 'selected', 'selected')[3]['initializerSha256'])
        with self.assertRaisesRegex(ValueError, 'Gate registration changed'):wg.load_gate(path, '0' * 64, 'selected', 'clean')
        with self.assertRaisesRegex(ValueError, "Setting 'fallback' is not registered"):wg.load_gate(path, digest, 'fallback', 'clean')
        with self.assertRaisesRegex(ValueError, "Arm 'other' is not registered"):wg.load_gate(path, digest, 'selected', 'other')
        (root / 'prereg.json').write_text((root / 'prereg.json').read_text().replace('"battles": 3', '"battles": 1'))
        with self.assertRaisesRegex(ValueError, 'preregistration the gate amends changed'):wg.load_gate(path, digest, 'selected', 'clean')
        path, digest = registration(root, gate, 'c' * 64 + ' or ' + 'd' * 64, 'h' * 64, 3)
        with self.assertRaisesRegex(ValueError, 'more than one sha256'):wg.load_gate(path, digest, 'selected', 'clean')

    def test_an_arm_with_a_registered_initializer_is_gated_with_exactly_it(self):
        self.assertEqual(wg.arm_initializer(dict(arm='clean', initializerSha256='c' * 64), 'c' * 64), 'c' * 64)
        with self.assertRaisesRegex(ValueError, "Arm 'clean' registers initializer c{64}; --initializer-sha256 is d{64}"):
            wg.arm_initializer(dict(arm='clean', initializerSha256='c' * 64), 'd' * 64)
        self.assertIsNone(wg.arm_initializer(dict(arm='selected', initializerSha256=None), 'd' * 64))

    def test_exactly_the_registered_exclusions_are_required(self):
        tmp = tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);root = Path(tmp.name)
        holdback, big, small = (root / 'holdback.json', root / 'reserve.json', root / 'small.json')
        h, r, s = reserve(holdback, 1, 'holdback'), reserve(big, 3, 'reserve'), reserve(small, 2, 'small')
        registered = dict(holdbackSha256=h, reserveBattles=3)
        described, excluded = wg.exclusions([(str(big), r), (str(holdback), h)], registered)
        self.assertEqual(described, dict(holdback=dict(path=str(holdback), sha256=h, povs=2),
                                         diagnosticReserve=dict(path=str(big), sha256=r, povs=6)))
        self.assertEqual(len(excluded), 8)
        for pairs, message in [([], 'Exactly two distinct --exclude manifests are registered.*got 0'),
                               ([(str(holdback), h)], 'got 1'),
                               ([(str(holdback), h), (str(holdback), h)], 'got 2'),
                               ([(str(holdback), h), (str(big), r), (str(small), s)], 'got 3'),
                               ([(str(big), r), (str(small), s)], 'registered holdback manifest is not excluded'),
                               ([(str(holdback), h), (str(small), s)], 'Diagnostic reserve holds 2 battles; 3 are registered')]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):wg.exclusions(pairs, registered)
        with self.assertRaisesRegex(ValueError, 'drift'):wg.exclusions([(str(holdback), h), (str(big), s)], registered)

    def test_arm_and_exclusions_are_required_arguments(self):
        full = ['--amendment', 'gate.json', '--amendment-sha256', '0' * 64, '--arm', 'clean', '--setting', 'selected',
                '--initializer', 'i.pt', '--initializer-sha256', '0' * 64, '--exclude', 'h.json', '0' * 64, '--out', 'never.json']
        for drop, width in [('--arm', 2), ('--exclude', 3)]:
            i = full.index(drop)
            with self.subTest(drop=drop), self.assertRaises(SystemExit) as caught, \
                    unittest.mock.patch('sys.stderr', new_callable=io.StringIO) as stderr:
                wg.main(full[:i] + full[i + width:] + ['--', '--identity', 'i.json'])
            self.assertEqual(caught.exception.code, 2)
            self.assertIn(f'the following arguments are required: {drop}', stderr.getvalue())

    def test_trainer_must_resume_a_declared_warm_up_and_name_its_manifest(self):
        full = ['--identity', 'i.json', '--critic-warmup-updates', '1000', '--resume', 'state', '--data-manifest', 'm.json',
                '--', '--resume', 'native-is-not-ours']
        self.assertEqual(wg.trainer_options(full)[1:], (1000, Path('i.json')))
        for drop, message in [('--resume', 'warm-up checkpoint'), ('--data-manifest', 'data-manifest'),
                              ('--critic-warmup-updates', 'critic-only warm-up')]:
            i = full.index(drop)
            with self.subTest(drop=drop), self.assertRaisesRegex(ValueError, message):wg.trainer_options(full[:i] + full[i + 2:])

    def test_initializer_binding_requires_the_field_and_three_equal_hashes(self):
        files = {}
        for name in ('a', 'b'):
            handle = tempfile.NamedTemporaryFile(suffix='.pt', delete=False);handle.write(name.encode());handle.close()
            self.addCleanup(os.unlink, handle.name);files[name] = handle.name
        a, b = gm.sha256(files['a']), gm.sha256(files['b'])
        self.assertEqual(wg.bind_initializer(dict(baseSha256=a), files['a'], a, files['a']),
                         dict(sha256=a, nativeInitCheckpoint=files['a']))
        with self.assertRaisesRegex(ValueError, 'baseSha256 is missing'):wg.bind_initializer({}, files['a'], a, files['a'])
        for declared, initializer, native, differs in [(b, files['a'], files['a'], 'identity baseSha256'),
                                                       (a, files['b'], files['a'], '--initializer file'),
                                                       (a, files['a'], files['b'], 'trainer init checkpoint')]:
            with self.subTest(differs=differs), self.assertRaisesRegex(ValueError, f'--initializer-sha256: {differs}$'):
                wg.bind_initializer(dict(baseSha256=declared), initializer, a, native)

    def test_warm_up_check_needs_counter_frozen_primary_and_moved_critic(self):
        torch.manual_seed(0);policy = Tiny();handle = tempfile.NamedTemporaryFile(suffix='.pt', delete=False);handle.close()
        self.addCleanup(os.unlink, handle.name);torch.save(policy.state_dict(), handle.name)
        experiment = SimpleNamespace(grad_update_counter=1000, policy=policy)
        with self.assertRaisesRegex(ValueError, 'critic did not move'):wg.check_warmed(experiment, handle.name, 1000)
        with torch.no_grad():policy.critics.weight += 1.
        self.assertEqual(wg.check_warmed(experiment, handle.name, 1000),
                         dict(updates=1000, primaryTensorsIdentical=6, criticTensorsChanged=1))
        with self.assertRaisesRegex(ValueError, 'at update 999'):wg.check_warmed(experiment, handle.name, 999)
        with torch.no_grad():policy.traj_encoder.bias[0] += 1e-6
        with self.assertRaisesRegex(ValueError, 'Primary tensors changed'):wg.check_warmed(experiment, handle.name, 1000)


SENTINEL = 7.


def trainer_arguments(fixture, gin, run, critic_updates, resume=None, identity='identity.json'):
    """generation_train arguments for the fixture arm; native epochs are WARMUP updates long."""
    native = tgm.native_arguments(fixture, run)
    native[native.index('--train_gin_config') + 1] = str(fixture / gin)
    native[native.index('--steps_per_epoch') + 1] = str(WARMUP)
    own = ['--out', str(fixture / (run + '-updates.jsonl')), '--identity', str(fixture / identity), '--seed', '2718',
           '--critic-warmup-updates', str(critic_updates), '--actor-warmup-updates', str(WARMUP),
           '--data-manifest', str(fixture / 'data/manifest.json')]
    if resume:own += ['--resume', str(fixture / resume / 'run/ckpts/training_states/run_epoch_0')]
    return own + ['--', *native]


def warm_helper(fixture, run, critic_updates, identity='identity.json'):
    """Subprocess body: the arm's trainer, stopped right after its epoch-0 checkpoint (the qualified split-initial stop)."""
    fixture = Path(fixture);torch.set_num_threads(1);tgm.synthetic_loader()
    import generation_train
    original = generation_train.save_training_checkpoint
    def stop(e, save, identity, keep=2):
        original(e, save, identity, keep)
        if e.epoch == 0:os._exit(75)
    generation_train.save_training_checkpoint = stop
    sys.argv = ['generation_train', *trainer_arguments(fixture, 'tiny.gin', run, int(critic_updates), identity=identity)]
    generation_train.main()


def gate_helper(fixture, gin, setting, out, warm, critic_updates, witness='', identity='identity.json', initializer='initial.pt',
                expected='initial.pt', arm='clean', excludes='holdback.json,reserve.json'):
    """Subprocess body: one native gate run, like production. An empty arm omits --arm; excludes lists fixture
    manifests passed as --exclude."""
    fixture = Path(fixture);torch.set_num_threads(1);tgm.synthetic_loader()
    if witness:
        # Stand-in for the runtime filter class's call: still runs the real filter (it clears its injected mask), then
        # returns a constant; records whether the trainer's normalization mask was injected before each call. The
        # actor loss's own masked average records how many deployed-gamma decisions it averaged over.
        from metamon.rl.custom_agent import ISAdvantageFilter
        import amago.utils
        original, average, masked, counted = ISAdvantageFilter.__call__, amago.utils.masked_avg, [], []
        def call(self, advantage):
            masked.append(self._mask is not None)
            return torch.full_like(original(self, advantage), SENTINEL)
        def masked_avg(values, mask):
            if mask.ndim == 4:counted.append([int(mask[:, :, -1, 0].sum()), mask[:, :, -1, 0].numel()])  # actor (B, L, G, 1)
            return average(values, mask)
        ISAdvantageFilter.__call__, amago.utils.masked_avg = call, masked_avg
    exclude = [x for name in excludes.split(',') if name for x in ('--exclude', str(fixture / name), gm.sha256(fixture / name))]
    code = wg.main(['--amendment', str(fixture / 'gate.json'), '--amendment-sha256', gm.sha256(fixture / 'gate.json'),
                    *(['--arm', arm] if arm else []),
                    '--setting', setting, '--initializer', str(fixture / initializer), '--initializer-sha256', gm.sha256(fixture / expected),
                    *exclude, '--out', str(fixture / out), '--',
                    *trainer_arguments(fixture, gin, 'gate-' + Path(out).stem, int(critic_updates), resume=warm, identity=identity)])
    if witness:(fixture / witness).write_text(json.dumps(dict(masked=masked, counted=counted)))
    sys.exit(code)


@unittest.skipUnless(os.environ.get('UU_NATIVE_MONITOR_TESTS') == '1',
                     'Native CPU run: set UU_NATIVE_MONITOR_TESTS=1 in the metamon runtime (reported as skipped otherwise)')
class NativeGateEntryPoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='uu-weight-gate-native-');f = cls.fixture = Path(cls.tmp.name)
        root = f / 'data/pile-0/UUKakuna/metamon';pile = root / 'gen9uu';pile.mkdir(parents=True);(f / 'cache').mkdir()
        rows = []
        for i in range(24):
            battle, player = 100 + i // 2, ('p1', 'p2')[i % 2]
            name = pile / f'gen9uu-{battle}_1500_alpha{i % 2}_vs_beta{i % 2}_01-01-2026_WIN.json.lz4'
            name.write_text(json.dumps(dict(seed=i, turns=6 + i % 9)))
            rows.append(dict(block='b0', battle_tag=f'battle-{battle}', player=player, sha256=gm.sha256(name), file=name.name, sourcePile=0))
        (f / 'data/manifest.json').write_text(json.dumps(dict(kept=rows)))
        tiny = tgm.TINY_GIN.format(finetune=tgm.VENDOR / 'metamon/rl/configs/training/finetune.gin')
        (f / 'tiny.gin').write_text(tiny)
        (f / 'flat.gin').write_text(tiny + 'custom_agent.ISAdvantageFilter.beta = 0.0\n')
        (f / 'capped.gin').write_text(tiny + 'custom_agent.ISAdvantageFilter.clip_weights_high = 1.0\n')
        (f / 'mix.yaml').write_text(f'replay_weight: 0.0\nformats: [gen9uu]\ncustom_replays:\n  - dir: {root}\n    weight: 1.0\n')
        holdback, reserved = reserve(f / 'holdback.json', 1, 'holdback'), reserve(f / 'reserve.json', 2, 'reserve')
        cls.battles = 8
        gate = dict(sample=dict(seed=20261109, battles=cls.battles),
                    settings=dict(selected=SELECTED, flat=dict(SELECTED, beta=0.), capped=dict(SELECTED, clip_weights_high=1.),
                                  strict=SELECTED),
                    bounds=dict(selected=LOOSE, flat=LOOSE, capped=LOOSE, strict=IMPOSSIBLE))
        cls.launch('checkpoint', [str(tgm.HERE / 'test_generation_monitor.py'), '--native-helper', 'checkpoint', str(f), 'build'], check=True)
        # The 'clean' arm registers the fixture's initial.pt (the init checkpoint the trainer's native entry loads here);
        # 'selected' registers none.
        registration(f, gate, gm.sha256(f / 'initial.pt'), holdback, 2)
        identity = dict(purpose='weight-gate-test', rewardFunction='AggressiveShapedReward', actorWarmupUpdates=WARMUP, monitor=None,
                        dataProof=dict(manifestSha256=gm.sha256(f / 'data/manifest.json'), verifiedPOVs={str(root.resolve()): len(rows)}))
        (f / 'identity.json').write_text(json.dumps(dict(identity, baseSha256=gm.sha256(f / 'initial.pt'))))
        (f / 'identity-nobase.json').write_text(json.dumps(identity))
        (f / 'identity-n1.json').write_text(json.dumps(dict(identity, baseSha256=gm.sha256(f / 'n1.pt'))))
        # Another arm's identity on the same initializer: its warm-up checkpoint is not this arm's.
        (f / 'identity-other.json').write_text(json.dumps(dict(identity, purpose='weight-gate-test-other-arm',
                                                               baseSha256=gm.sha256(f / 'initial.pt'))))
        # 'warm': the full epoch is critic-only, as in production. 'moved': the actor starts at update 6, so the epoch-0
        # checkpoint's primary has moved. 'other': another arm's warm-up on the same initializer. 'otherarm': another arm
        # whose whole run (identity, native init checkpoint, warm-up) is bound to its own initializer n1.pt.
        cls.warmups = {name: cls.launch(name, [str(Path(__file__).resolve()), '--warm-helper', str(f), name, str(updates), identity],
                                        native=native)
                       for name, updates, identity, native in (('warm', WARMUP, 'identity.json', 'initial.pt'),
                                                               ('moved', WARMUP // 2, 'identity.json', 'initial.pt'),
                                                               ('other', WARMUP, 'identity-other.json', 'initial.pt'),
                                                               ('otherarm', WARMUP, 'identity-n1.json', 'n1.pt'))}
        cls.results = {}
        for name, gin, setting, warm, updates, witness in [
                ('selected', 'tiny.gin', 'selected', 'warm', WARMUP, ''), ('flat', 'flat.gin', 'flat', 'warm', WARMUP, ''),
                ('capped', 'capped.gin', 'capped', 'warm', WARMUP, ''), ('witness', 'tiny.gin', 'selected', 'warm', WARMUP, 'witness-record.json'),
                ('mismatch', 'tiny.gin', 'capped', 'warm', WARMUP, ''), ('moved', 'tiny.gin', 'selected', 'moved', WARMUP, ''),
                ('counter', 'tiny.gin', 'selected', 'warm', WARMUP // 2, ''), ('strict', 'tiny.gin', 'strict', 'warm', WARMUP, ''),
                ('swappedcheckpoint', 'tiny.gin', 'selected', 'other', WARMUP, '')]:
            cls.results[name] = cls.launch('gate-' + name, [str(Path(__file__).resolve()), '--gate-helper', str(f), gin, setting,
                                                            name + '.json', warm, str(updates), witness])
        # Initializer binding (identity, --initializer file, expected sha): field missing; then exactly one of the three
        # hashes differs. In these runs the trainer's native entry loads initial.pt (UU_KAKUNA_CKPT, --base_checkpoint 34).
        # These run as the 'selected' arm, whose registration names no initializer, so each reaches the binding.
        for name, identity, initializer, expected in [('nobase', 'identity-nobase.json', 'initial.pt', 'initial.pt'),
                                                      ('baseother', 'identity-n1.json', 'initial.pt', 'initial.pt'),
                                                      ('fileother', 'identity.json', 'n1.pt', 'initial.pt'),
                                                      ('nativeother', 'identity-n1.json', 'n1.pt', 'n1.pt')]:
            cls.results[name] = cls.launch('gate-' + name, [str(Path(__file__).resolve()), '--gate-helper', str(f), 'tiny.gin', 'selected',
                                                            name + '.json', 'warm', str(WARMUP), '', identity, initializer, expected, 'selected'])
        # Launch-condition refusals: no arm; another arm's whole self-consistent run (identity, --initializer, native init
        # checkpoint and warm-up all bound to n1.pt) labelled as the clean arm, which only the registration can tell, and
        # the same run under its own arm as the control; a missing exclusion; no exclusions at all.
        for name, warm, identity, initializer, arm, excludes in [
                ('noarm', 'warm', 'identity.json', 'initial.pt', '', 'holdback.json,reserve.json'),
                ('swappedinitializer', 'otherarm', 'identity-n1.json', 'n1.pt', 'clean', 'holdback.json,reserve.json'),
                ('otherarm', 'otherarm', 'identity-n1.json', 'n1.pt', 'selected', 'holdback.json,reserve.json'),
                ('noreserve', 'warm', 'identity.json', 'initial.pt', 'clean', 'holdback.json'),
                ('noexclude', 'warm', 'identity.json', 'initial.pt', 'clean', '')]:
            cls.results[name] = cls.launch('gate-' + name, [str(Path(__file__).resolve()), '--gate-helper', str(f), 'tiny.gin', 'selected',
                                                            name + '.json', warm, str(WARMUP), '', identity, initializer, initializer,
                                                            arm, excludes], native=initializer)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def launch(cls, name, argv, check=False, native='initial.pt'):
        """native: the init checkpoint the trainer's native finetune entry loads (UU_KAKUNA_CKPT)."""
        env = dict(tgm.environment(cls.fixture), UU_KAKUNA_CKPT=str(cls.fixture / native))
        with (cls.fixture / f'{name}.log').open('w') as log:
            result = subprocess.run([sys.executable, *argv], cwd=tgm.ROOT, env=env,
                                    stdout=subprocess.PIPE, stderr=log, text=True, timeout=3600)
        if check and result.returncode:raise AssertionError(f'{name} exited {result.returncode}: ' + (cls.fixture / f'{name}.log').read_text()[-3000:])
        return result

    def log(self, name):
        return (self.fixture / f'gate-{name}.log').read_text()

    def result(self, name):
        self.assertEqual(self.results[name].returncode, 0, self.log(name)[-3000:])
        return json.loads((self.fixture / f'{name}.json').read_text())

    def refused(self, name, message):
        self.assertNotEqual(self.results[name].returncode, 0)
        self.assertIn(message, self.log(name))
        self.assertFalse((self.fixture / f'{name}.json').exists())

    def test_warm_ups_stopped_at_their_epoch_0_checkpoint(self):
        for name, result in self.warmups.items():
            with self.subTest(name=name):
                self.assertEqual(result.returncode, 75, (self.fixture / f'{name}.log').read_text()[-3000:])
                self.assertTrue((self.fixture / name / 'run/ckpts/training_states/run_epoch_0').is_dir())

    def test_gate_reads_the_warmed_checkpoint_with_a_frozen_primary(self):
        warmed = self.result('selected')['warmed']
        self.assertEqual(warmed['updates'], WARMUP);self.assertGreater(warmed['primaryTensorsIdentical'], 0)
        self.assertGreater(warmed['criticTensorsChanged'], 0)
        self.refused('moved', 'Primary tensors changed during the critic-only warm-up')
        self.refused('counter', f'Gate reads the warm-up checkpoint at update {WARMUP // 2}, not {WARMUP}')

    def test_trainer_beta_and_clip_reach_the_gate(self):
        selected, flat, capped = self.result('selected'), self.result('flat'), self.result('capped')
        microbatches = self.battles * 2 // tgm.MICROBATCH
        for r in (selected, flat, capped):
            self.assertEqual(len(r['rows']), microbatches);self.assertEqual(r['microbatch'], tgm.MICROBATCH)
            self.assertEqual(r['optimizerSteps'], 0);self.assertTrue(r['parametersUnchanged'])
            self.assertEqual(r['sampledPOVs'], selected['sampledPOVs'])  # same seeded sample in every run
            self.assertGreater(sum(row['excludedPositions'] for row in r['rows']), 0)  # padding/missing actions excluded
            self.assertEqual(r['summary'], wg.pool(r['rows']))
        self.assertEqual(selected['sequenceSlicing'], [12, 'none'])
        # The default gin's beta 3 spreads the weights; gin beta 0 makes every weight exp(0) = 1.
        self.assertLess(selected['summary']['pooledESSFraction'], .99)
        for row in flat['rows']:
            self.assertEqual((row['mean'], row['max'], row['clippedHighFraction']), (1., 1., 0.));self.assertAlmostEqual(row['essFraction'], 1., 12)
        # Gin clip_weights_high = 1 caps every weight at 1, and the gate counts the clip at the trainer's bound.
        self.assertEqual(capped['filter']['clip_weights_high'], 1.)
        self.assertLessEqual(max(row['max'] for row in capped['rows']), 1.)
        self.assertGreater(capped['summary']['clippedHighFraction'], 0.)
        self.assertGreater(capped['summary']['clippedHighFraction'], selected['summary']['clippedHighFraction'])
        # Same sample, same decisions: only the trainer's filter setting differs between the three runs.
        self.assertEqual([row['decisions'] for row in selected['rows']], [row['decisions'] for row in capped['rows']])

    def test_gate_reports_the_runtime_filter_class_output_after_the_trainer_mask(self):
        witness = self.result('witness')
        for row in witness['rows']:
            self.assertEqual((row['mean'], row['max'], row['std']), (SENTINEL, SENTINEL, 0.));self.assertAlmostEqual(row['essFraction'], 1., 12)
        masked = json.loads((self.fixture / 'witness-record.json').read_text())['masked']
        self.assertEqual(masked, [True] * len(witness['rows']))  # one call per microbatch, mask injected each time

    def test_gate_counts_exactly_the_decisions_the_trainer_actor_loss_averages(self):
        witness = self.result('witness')
        counted = json.loads((self.fixture / 'witness-record.json').read_text())['counted']
        self.assertEqual(counted, [[row['decisions'], row['decisions'] + row['excludedPositions']] for row in witness['rows']])
        self.assertGreater(sum(row['excludedPositions'] for row in witness['rows']), 0)

    def test_initializer_binding_is_mandatory_and_includes_the_trainer_init_checkpoint(self):
        bound = self.result('selected')['initializer']
        self.assertEqual(bound, dict(sha256=gm.sha256(self.fixture / 'initial.pt'), nativeInitCheckpoint=str(self.fixture / 'initial.pt')))
        self.refused('nobase', 'Arm identity must bind its initializer: baseSha256 is missing')
        for name, differs in [('baseother', 'identity baseSha256'), ('fileother', '--initializer file'), ('nativeother', 'trainer init checkpoint')]:
            with self.subTest(name=name):
                self.refused(name, 'Initializer binding differs from --initializer-sha256: ' + differs + '\n')

    def test_registered_setting_must_equal_the_live_filter(self):
        self.refused('mismatch', 'differs from the registered')

    def test_a_failed_verdict_exits_nonzero_with_its_result_written_and_a_pass_exits_zero(self):
        self.assertEqual(self.results['strict'].returncode, wg.FAILED_VERDICT, self.log('strict')[-3000:])
        failed = json.loads((self.fixture / 'strict.json').read_text())
        self.assertEqual((failed['passed'], failed['failures'], failed['setting']), (False, ['minPooledESSFraction'], 'strict'))
        passed = self.result('selected')  # exit 0
        self.assertEqual((passed['passed'], passed['failures']), (True, []))
        # Same sample and same live filter: only the registered bounds differ between the two verdicts.
        self.assertEqual((failed['summary'], failed['filter']), (passed['summary'], passed['filter']))

    def test_the_result_names_its_arm_and_the_registered_exclusions(self):
        r = self.result('selected')
        self.assertEqual((r['arm'], r['registeredArmInitializerSha256'], r['preregSha256']),
                         ('clean', gm.sha256(self.fixture / 'initial.pt'), gm.sha256(self.fixture / 'prereg.json')))
        self.assertEqual({role: m['sha256'] for role, m in r['excludedManifests'].items()},
                         dict(holdback=gm.sha256(self.fixture / 'holdback.json'), diagnosticReserve=gm.sha256(self.fixture / 'reserve.json')))
        self.assertEqual(r['excludedPayloads'], 6)

    def test_a_run_without_its_arm_is_refused(self):
        self.refused('noarm', 'the following arguments are required: --arm')

    def test_another_arms_initializer_or_warm_up_checkpoint_is_refused(self):
        self.refused('swappedinitializer', "Arm 'clean' registers initializer " + gm.sha256(self.fixture / 'initial.pt'))
        control = self.result('otherarm')  # the same run under its own arm is admissible
        self.assertEqual((control['arm'], control['initializer']['sha256']), ('selected', gm.sha256(self.fixture / 'n1.pt')))
        self.refused('swappedcheckpoint', 'Training resume identity mismatch')

    def test_every_registered_exclusion_is_required(self):
        self.refused('noreserve', 'Exactly two distinct --exclude manifests are registered (holdback and diagnostic reserve); got 1')
        self.refused('noexclude', 'the following arguments are required: --exclude')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--gate-helper']:gate_helper(*sys.argv[2:])
    elif sys.argv[1:2] == ['--warm-helper']:warm_helper(*sys.argv[2:])
    else:unittest.main()
