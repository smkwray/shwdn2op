"""g3_gate_launch: a failed weight-gate verdict leads to exactly the registered restart or hold, with zero actor updates.

Synthetic arms: each has an actor parameter file and a checkpoint counter. The fake warm-up trains only a critic file
and exits 75; the fake gate writes a result and exits 0 (pass) or 3 (fail) as the scenario says; the fake trainer
takes an optimizer step on the actor parameters and advances the checkpoint. So "zero actor updates" is observable as
byte-identical actor and checkpoint files and no training call.
"""
import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

import g3_gate_launch as launch

HERE = Path(__file__).resolve().parent
ARMS = ('selected', 'clean')

WARMUP = '''import json, sys
from pathlib import Path
arm, setting = Path(sys.argv[1]), sys.argv[2]
assert '--resume' not in sys.argv
(arm / f'critic-{setting}.json').write_text(json.dumps({'warmedFrom': 'initializer'}))
sys.exit(int(sys.argv[3]) if len(sys.argv) > 3 else 75)
'''
GATE = '''import json, sys
own = sys.argv[1:sys.argv.index('--')] if '--' in sys.argv else sys.argv[1:]  # like weight_gate: trainer args after --
a = dict(zip(own[0::2], own[1::2]))
verdict = a['--verdict']
if verdict == 'crash':sys.exit(1)
passed = verdict in ('pass', 'lie')
open(a['--out'], 'w').write(json.dumps({'arm': a['--arm'], 'setting': a['--setting'], 'passed': passed}))
sys.exit(3 if verdict in ('fail', 'lie') else 0)
'''
TRAIN = '''import json, sys
from pathlib import Path
arm, setting = Path(sys.argv[1]), sys.argv[2]
assert sys.argv[3] == '--resume' and Path(sys.argv[4]).is_file()
actor = json.loads((arm / 'actor.json').read_text()); actor['w'] = [w - 0.01 for w in actor['w']]
(arm / 'actor.json').write_text(json.dumps(actor))
state = json.loads((arm / 'checkpoint.json').read_text()); state['updates'] += 1; state['setting'] = setting
(arm / 'checkpoint.json').write_text(json.dumps(state))
'''


class World:
    def __init__(self, root, verdicts, warmup_exit=None):
        self.root = Path(root);self.verdicts = verdicts
        for name, body in (('warmup.py', WARMUP), ('gate.py', GATE), ('train.py', TRAIN)):(self.root / name).write_text(body)
        self.before = {}
        for arm in ARMS:
            d = self.root / arm;d.mkdir()
            (d / 'actor.json').write_text(json.dumps({'w': [0.5, -1.25, 2.0]}))
            (d / 'checkpoint.json').write_text(json.dumps({'updates': 1000}))
            self.before[arm] = {f: (d / f).read_bytes() for f in ('actor.json', 'checkpoint.json')}
        settings = {}
        for setting in launch.SETTINGS:
            settings[setting] = {}
            for arm in ARMS:
                d = self.root / arm;py = sys.executable
                warm = [py, str(self.root / 'warmup.py'), str(d), setting] + ([str(warmup_exit)] if warmup_exit is not None else [])
                settings[setting][arm] = dict(
                    warmup=warm,
                    # As in production, the trainer's own arguments follow weight_gate's after '--' and carry their
                    # own --out; the training run writes to a folder other than the warm-up state's.
                    gate=[py, str(self.root / 'gate.py'), '--arm', arm, '--setting', setting, '--out',
                          str(d / f'gate-{setting}.json'), '--verdict', verdicts.get((setting, arm), 'pass'),
                          '--', '--out', str(d / f'gate-{setting}-updates.jsonl'), '--resume', str(d / f'critic-{setting}.json'),
                          '--', '--save_dir', str(d / f'gate-{setting}')],
                    train=[py, str(self.root / 'train.py'), str(d), setting, '--resume', str(d / f'critic-{setting}.json'),
                           '--save_dir', str(d / f'train-{setting}')])
        self.plan = self.root / 'plan.json';self.plan.write_text(json.dumps(dict(arms=list(ARMS), settings=settings)))
        self.ledger = self.root / 'ledger.jsonl'

    def launch(self):
        code = launch.main([str(self.plan), str(self.ledger)])
        return code, [json.loads(line) for line in self.ledger.read_text().splitlines()]

    def actor_untouched(self, arm):
        d = self.root / arm
        return {f: (d / f).read_bytes() for f in ('actor.json', 'checkpoint.json')} == self.before[arm]


def steps(events, kind, setting=None):
    return [e['arm'] for e in events if e['event'] == kind and (setting is None or e['setting'] == setting)]


class FailedGate(unittest.TestCase):
    def run_world(self, verdicts, **kw):
        tmp = tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        world = World(tmp.name, verdicts, **kw)
        return world, *world.launch()

    def test_fail_at_selected_and_fallback_holds_with_zero_actor_updates(self):
        world, code, events = self.run_world({('selected', 'clean'): 'fail', ('fallback', 'selected'): 'fail'})
        self.assertEqual(code, 3)
        self.assertEqual(events[-1], dict(event='outcome', status='G3_WEIGHT_CONCENTRATION_HOLD', actorUpdates=0))
        self.assertEqual(steps(events, 'train'), [])
        for arm in ARMS:self.assertTrue(world.actor_untouched(arm), arm)
        # Both arms were gated at both settings: the failure at 'selected' did not skip the other arm's record.
        self.assertEqual(steps(events, 'gate', 'selected'), list(ARMS));self.assertEqual(steps(events, 'gate', 'fallback'), list(ARMS))

    def test_fail_at_selected_restarts_both_arms_from_initializers_at_fallback(self):
        world, code, events = self.run_world({('selected', 'selected'): 'fail'})
        self.assertEqual(code, 0)
        self.assertEqual(steps(events, 'train', 'selected'), [])  # no arm trains from a failed setting's warm-ups
        self.assertEqual(steps(events, 'warmup', 'fallback'), list(ARMS))  # both arms restart, not just the failing one
        self.assertEqual(steps(events, 'train', 'fallback'), list(ARMS))
        order = [(e['event'], e['setting']) for e in events if e['event'] in ('warmup', 'gate', 'train')]
        self.assertLess(order.index(('gate', 'fallback')) + 1, order.index(('train', 'fallback')) + 1)
        self.assertEqual(sum(1 for e in order if e == ('gate', 'fallback')), 2)
        self.assertLess(max(i for i, e in enumerate(order) if e[0] == 'gate'), min(i for i, e in enumerate(order) if e[0] == 'train'))
        for arm in ARMS:
            self.assertEqual(json.loads((world.root / arm / 'checkpoint.json').read_text()), {'updates': 1001, 'setting': 'fallback'})

    def test_passing_gate_control_trains_both_arms_at_selected(self):
        world, code, events = self.run_world({})
        self.assertEqual(code, 0)
        self.assertEqual(events[-1], dict(event='outcome', status='TRAINED', setting='selected'))
        self.assertEqual(steps(events, 'train', 'selected'), list(ARMS))
        self.assertEqual(steps(events, 'warmup', 'fallback'), [])
        for arm in ARMS:self.assertFalse(world.actor_untouched(arm), arm)  # the control does move the actor

    def test_gate_without_verdict_stops_before_training(self):
        for verdict in ('crash', 'lie'):  # no result written; result disagrees with the exit status
            with self.subTest(verdict=verdict):
                world, code, events = self.run_world({('selected', 'clean'): verdict})
                self.assertEqual(code, 1)
                self.assertEqual(events[-1]['status'], 'INFRASTRUCTURE_FAILURE')
                self.assertEqual(steps(events, 'train'), []);self.assertEqual(steps(events, 'warmup', 'fallback'), [])
                for arm in ARMS:self.assertTrue(world.actor_untouched(arm), arm)

    def test_warmup_that_does_not_stop_at_epoch_zero_is_not_gated(self):
        world, code, events = self.run_world({}, warmup_exit=0)
        self.assertEqual(code, 1);self.assertEqual(steps(events, 'gate'), []);self.assertEqual(steps(events, 'train'), [])

    def test_plan_refuses_commands_that_could_train_from_the_wrong_state(self):
        tmp = tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        world = World(tmp.name, {})
        good = json.loads(world.plan.read_text())
        breaks = {'warm-up resumes': lambda p: p['settings']['fallback']['clean']['warmup'].extend(['--resume', 'x']),
                  'train without resume': lambda p: p['settings']['selected']['selected']['train'].__setitem__(4, '--no-resume'),
                  'gate at another setting': lambda p: p['settings']['fallback']['clean']['gate'].__setitem__(5, 'selected'),
                  'missing fallback': lambda p: p['settings'].pop('fallback')}
        for name, edit in breaks.items():
            with self.subTest(name):
                plan = json.loads(json.dumps(good));edit(plan);world.plan.write_text(json.dumps(plan))
                with self.assertRaises((ValueError, KeyError)):launch.load_plan(world.plan)
        self.assertFalse(world.ledger.exists())

    def test_gate_options_are_weight_gates_own_not_the_trainers(self):
        gate = ['python', 'weight_gate.py', '--arm', 'clean', '--setting', 'selected', '--out', 'result.json', '--',
                '--out', 'updates.jsonl', '--identity', 'identity.json', '--resume', 'state', '--', '--save_dir', 'gate']
        self.assertEqual(launch.option(gate, '--out'), 'result.json')
        self.assertEqual(launch.option(gate, '--resume', own=False), 'state')
        with self.assertRaisesRegex(ValueError, 'exactly one --out'):  # never falls back to the trainer's --out
            launch.option(gate[:6] + gate[8:], '--out')
        with self.assertRaisesRegex(ValueError, 'exactly one --setting'):  # nor reads a trainer option as the gate's
            launch.option(gate[:4] + gate[6:] + ['--setting', 'selected'], '--setting')

    def plan_with(self, edit):
        tmp = tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        world = World(tmp.name, {});plan = json.loads(world.plan.read_text());edit(plan, world.root)
        world.plan.write_text(json.dumps(plan))
        return world

    def test_a_step_inside_gpu_job_is_refused(self):
        # gpu_job.py exits 75 when it never started its command: as a warm-up wrapper that reads as a finished warm-up.
        def wrap(plan, root):
            step = plan['settings']['selected']['clean']['warmup']
            step[:] = ['python', 'gpu_job.py', '--receipt', 'guard.json', '--', *step]
        world = self.plan_with(wrap)
        with self.assertRaisesRegex(ValueError, 'gpu_job.py'):launch.load_plan(world.plan)
        with self.assertRaises(ValueError):launch.main([str(world.plan), str(world.ledger)])
        self.assertFalse(world.ledger.exists())  # refused before any step ran

    def test_training_never_writes_into_its_retained_warm_up_folder(self):
        # The trainer keeps only its latest two training states, so a run whose --save_dir holds the warm-up state
        # deletes that epoch-0 state at epoch 2; the registration retains it.
        def inside(plan, root):
            train = plan['settings']['fallback']['selected']['train']
            train[train.index('--save_dir') + 1] = str(root / 'selected')
        world = self.plan_with(inside)
        with self.assertRaisesRegex(ValueError, 'retained warm-up state'):launch.load_plan(world.plan)

    def test_training_continues_the_warm_ups_monitor_journal(self):
        # A resumed production monitor refuses a journal without the warm-up's rows (test_g3_launch_native).
        def journals(plan, root, train_journal):
            for setting, arms in plan['settings'].items():
                for arm, steps in arms.items():
                    steps['warmup'] += ['--monitor-out', str(root / arm / f'warmup-{setting}-monitor.jsonl')]
                    steps['train'] += ['--monitor-out', str(root / arm / f'{train_journal}-{setting}-monitor.jsonl')]
        launch.load_plan(self.plan_with(lambda plan, root: journals(plan, root, 'warmup')).plan)
        world = self.plan_with(lambda plan, root: journals(plan, root, 'train'))
        with self.assertRaisesRegex(ValueError, "continue its warm-up's monitor journal"):launch.load_plan(world.plan)

    def test_gate_and_training_resume_the_same_warm_up(self):
        def other(plan, root):
            gate = plan['settings']['selected']['clean']['gate']
            gate[gate.index('--resume') + 1] = str(root / 'selected' / 'critic-selected.json')
        world = self.plan_with(other)
        with self.assertRaisesRegex(ValueError, 'resume different states'):launch.load_plan(world.plan)

    def test_failed_verdict_status_matches_the_gate(self):
        tree = ast.parse((HERE / 'weight_gate.py').read_text())
        value = next(n.value.value for n in tree.body if isinstance(n, ast.Assign)
                     and any(getattr(t, 'id', None) == 'FAILED_VERDICT' for t in n.targets))
        self.assertEqual(launch.FAILED_VERDICT, value)


def digest(text):
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


class MonitorPopulations(unittest.TestCase):
    """A synthetic world: 6 training battles, 2 holdback battles, 2 reserve battles; POV payload hashes are synthetic."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root = root = Path(tmp.name)
        pov = lambda tag, seat: dict(tag=tag, seat=seat, sha256=digest(f'{tag}-{seat}'))
        self.training = [pov(f'train-{b}', s) for b in range(6) for s in ('p1', 'p2')]
        self.holdback = [pov(f'held-{b}', s) for b in range(2) for s in ('p1', 'p2')]
        self.reserve = [pov(f'reserve-{b}', s) for b in range(2) for s in ('p1', 'p2')]
        self.write('manifest.json', dict(kept=[dict(battle_tag=r['tag'], player=r['seat'], sha256=r['sha256']) for r in self.training]))
        held = self.write('holdback.json', dict(complete=True, reservedFromFutureTraining=True, povs=4,
            inputs=[dict(sha256=r['sha256']) for r in self.holdback],
            battles=[dict(battleTag=f'held-{b}', povIndexes=[2 * b, 2 * b + 1]) for b in range(2)]))
        prereg = self.write('prereg.json', dict(data=dict(holdbackManifestSha256=held)))
        self.amendment = self.write('gate.json', dict(amends='prereg.json', amendsSha256=prereg, gate={}))
        self.reserve_sha = self.write('reserve.json', dict(complete=True, inputs=[dict(sha256=r['sha256']) for r in self.reserve]))

    def write(self, name, value):
        text = json.dumps(value);(self.root / name).write_text(text)
        return digest(text)

    def plan(self, train_rows, reserve_rows):
        populations = {}
        for name, rows in (('train', train_rows), ('reserve', reserve_rows)):
            sha = self.write(f'{name}-population.json', dict(schema='uu-generation-monitor-population@1',
                povs=[dict(path=f'{r["tag"]}-{r["seat"]}.json.lz4', sha256=r['sha256'], battleId=r['tag']) for r in rows]))
            populations[name] = dict(manifest=str(self.root / f'{name}-population.json'), manifestSha256=sha, povs=len(rows))
        self.write('monitor.json', dict(populations=populations))
        r = self.root
        gate = ['python', 'weight_gate.py', '--amendment', str(r / 'gate.json'), '--amendment-sha256', self.amendment,
                '--exclude', str(r / 'holdback.json'), json.loads((r / 'prereg.json').read_text())['data']['holdbackManifestSha256'],
                '--exclude', str(r / 'reserve.json'), self.reserve_sha, '--arm', 'a', '--setting', 's', '--out', 'x', '--',
                '--out', 'u', '--data-manifest', str(r / 'manifest.json'), '--monitor-config', str(r / 'monitor.json')]
        train = ['python', 'generation_train.py', '--out', 'u', '--data-manifest', str(r / 'manifest.json'),
                 '--monitor-config', str(r / 'monitor.json'), '--resume', 'state', '--', '--save_dir', 't']
        steps = dict(warmup=[], gate=gate, train=train)
        return dict(arms=['clean', 'selected'], settings={s: {a: steps for a in ('clean', 'selected')} for s in launch.SETTINGS})

    def test_disjoint_populations_pass(self):
        checked = launch.check_monitor_populations(self.plan(self.training[:4], self.reserve))
        self.assertEqual(list(checked.values()), [dict(train=dict(povs=4, battles=2), reserve=dict(povs=4, battles=2))])

    def test_a_reserve_population_overlapping_training_is_refused(self):
        for rows in (self.reserve[:2] + self.training[4:6],                       # a training battle, both POVs
                     self.reserve[:2] + [dict(self.reserve[2], tag='train-5')]):  # a training battle tag only
            with self.subTest(rows=rows[-1]['tag']), self.assertRaisesRegex(ValueError, 'reserve population overlaps the training'):
                launch.check_monitor_populations(self.plan(self.training[:4], rows))

    def test_a_population_overlapping_the_holdback_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'the reserve population overlaps the holdback'):
            launch.check_monitor_populations(self.plan(self.training[:4], self.reserve[:2] + self.holdback[:2]))
        with self.assertRaisesRegex(ValueError, 'the train population overlaps the holdback'):
            launch.check_monitor_populations(self.plan(self.training[:2] + self.holdback[2:], self.reserve))

    def test_a_train_population_outside_the_training_rows_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'outside the training manifest'):
            launch.check_monitor_populations(self.plan(self.training[:2] + self.reserve[2:], self.reserve[:2]))

    def test_a_changed_population_manifest_is_refused(self):
        plan = self.plan(self.training[:4], self.reserve)
        (self.root / 'reserve-population.json').write_text('{"povs": []}')
        with self.assertRaisesRegex(ValueError, 'differs from its bound sha256'):launch.check_monitor_populations(plan)

    def test_the_launcher_checks_populations_before_any_step(self):
        world_tmp = tempfile.TemporaryDirectory();self.addCleanup(world_tmp.cleanup)
        world = World(world_tmp.name, {});plan = json.loads(world.plan.read_text())
        bad = self.plan(self.training[:4], self.reserve[:2] + self.holdback[:2])
        for setting in launch.SETTINGS:
            for arm in ARMS:
                plan['settings'][setting][arm]['train'] += bad['settings'][setting]['clean']['train'][4:8]
                gate = plan['settings'][setting][arm]['gate'];own = bad['settings'][setting]['clean']['gate'][2:12]
                gate[gate.index('--'):gate.index('--')] = own
        world.plan.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, 'overlaps the holdback'):launch.main([str(world.plan), str(world.ledger)])
        self.assertFalse(world.ledger.exists())


if __name__ == '__main__':
    unittest.main()
