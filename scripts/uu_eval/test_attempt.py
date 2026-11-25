"""Attempt controller: why each behavior matters for a valid paired certification run. Synthetic data only."""
from collections import Counter
import datetime
import os
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import shutil
import tempfile
from types import SimpleNamespace
import unittest
import unittest.mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'uu_selfplay'))
import attempt  # noqa: E402
from campaign import BINDINGS, Ledger, sha  # noqa: E402
import campaign  # noqa: E402
import displayed_pick  # noqa: E402

PAIRS = [('fa', 'fb'), ('fc', 'fd'), ('fe', 'ff')]


POLICIES = [dict(name=n, sha256=hashlib.sha256(n.encode()).hexdigest()) for n in (attempt.HOME_B0, attempt.OPPONENT, attempt.HOME_B1)]


def execution(row):
    """What the collector records about how a slot was executed, here exactly as declared."""
    weights = {m['name']: m['sha256'] for m in POLICIES}
    return dict(policySeed=row['policySeed'], families=row['families'],
                actors={side: dict(name=name, sha256=weights[name]) for side, name in row['models'].items()})


def started(row):
    return dict(id=row['id'], slot=row) | execution(row)


def game(row, winner, status='completed', **kw):
    return dict(id=row['id'], status=status, winner=winner, errors=[], fallbacks=[], censored=False, turns=20,
                stopReason=None, elapsedSeconds=1.) | (execution(row) if 'models' in row else {}) | kw


def bind_units(run, chunks):
    """Write one unit-slot file per chunk and bind them in the run config, as write_run does."""
    cfg = json.loads((run / 'config.json').read_bytes());(run / 'unit-slots').mkdir(exist_ok=True)
    for name, rows in chunks.items():
        attempt.dump(run / 'unit-slots' / f'{name}.json', rows)
    cfg['paths']['unitSlots'] = str(run / 'unit-slots')
    cfg['unitSlots'] = {name: sha(run / 'unit-slots' / f'{name}.json') for name in chunks}
    attempt.dump(run / 'config.json', cfg)


attempt.RUN_UNIT = attempt.run_unit  # the real runner, for tests whose fixture patches run_unit


class Layout(unittest.TestCase):
    def setUp(self):
        self.rows = attempt.layout(PAIRS)

    def test_sixty_four_balanced_paired_slots_per_pair(self):
        # Matters: the registered design is 64 slots per pair, balanced over home roster x server seat.
        slots = {(r['pair'], r['slot']) for r in self.rows}
        self.assertEqual(Counter(p for p, _ in slots), {attempt.pair_key(p): 64 for p in PAIRS})
        cells = Counter((r['pair'], r['homeFamily'], r['home']) for r in self.rows if r['arm'] == 'B0')
        self.assertEqual(set(cells.values()), {16})
        self.assertEqual(len(cells), 3 * 2 * 2)

    def test_arms_differ_only_in_the_home_model(self):
        # Matters: teams, seat, simulator seed and policy streams must be matched across arms, or B1-B0 is confounded.
        by = {}
        for r in self.rows:
            by.setdefault(r['slot'], {})[r['arm']] = r
        for arms in by.values():
            a, b = arms['B0'], arms['B1']
            for key in ('families', 'home', 'policySeed', 'pair', 'homeFamily'):
                self.assertEqual(a[key], b[key])
            away = 'p2' if a['home'] == 'p1' else 'p1'
            self.assertEqual((a['models'][a['home']], b['models'][b['home']]), (attempt.HOME_B0, attempt.HOME_B1))
            self.assertEqual(a['models'][away], b['models'][away])
            self.assertEqual(a['models'][away], attempt.OPPONENT)

    def test_slots_have_independent_seeds(self):
        # Matters: replicate slots reusing a seed would replay one game and overstate the sample size.
        seeds = {r['slot']: r['policySeed'] for r in self.rows}
        self.assertEqual(len(set(seeds.values())), len(seeds))

    def test_pair_order_is_fixed_by_the_registered_seed_not_input_order(self):
        # Matters: the 256-pair cut and dispatch order must not depend on how the supply list happened to be sorted.
        a = attempt.order(PAIRS)
        self.assertEqual(a, attempt.order(list(reversed([(y, x) for x, y in PAIRS]))))
        self.assertEqual(sorted(a), sorted(attempt.order(PAIRS, seed=1)))  # same pairs; order is a function of the seed
        self.assertEqual(attempt.layout(PAIRS, max_pairs=2)[-1]['pairIndex'], 1)

    def test_pairs_must_be_roster_disjoint(self):
        # Matters: a family reused across pairs breaks the independence the between-pair SE assumes.
        with self.assertRaises(ValueError):
            attempt.order([('fa', 'fb'), ('fb', 'fc')])

    def test_units_keep_both_arms_of_a_slot_together(self):
        # Matters: a unit boundary splitting a slot would let one arm run on a different host or time.
        self.assertTrue(attempt.units(self.rows, 128))
        with self.assertRaises(ValueError):
            attempt.units(self.rows[1:] + self.rows[:1], 128)


class Scores(unittest.TestCase):
    def test_home_score_follows_the_home_seat(self):
        # Matters: after seat reversal a p2 win is a home win only when home is p2.
        p1 = dict(id='x', home='p1')
        p2 = dict(id='x', home='p2')
        self.assertEqual(attempt.home_score(game(p2, 'p2'), p2), 1.)
        self.assertEqual(attempt.home_score(game(p1, 'p2'), p1), 0.)
        self.assertEqual(attempt.home_score(game(p1, None), p1), .5)

    def test_failed_and_censored_games_are_missing_not_scored(self):
        # Matters: a crash or deadline must never become a loss, draw or win.
        s = dict(id='x', home='p1')
        self.assertIsNone(attempt.home_score(game(s, None, status='truncated'), s))
        self.assertIsNone(attempt.home_score(game(s, 'p1', censored=True), s))
        self.assertIsNone(attempt.home_score(game(s, 'p1', errors=[{'stage': 'worker'}]), s))

    def test_slot_scores_feed_the_registered_estimator_exactly(self):
        # Matters: the controller must hand campaign_inference exact per-slot (B0, B1) pairs with missing arms as None,
        # so its pessimistic/optimistic ranges apply; a float or a dropped slot would change L and U.
        from fractions import Fraction
        rows = [dict(id='s-B0', slot='s', arm='B0', pair='P'), dict(id='s-B1', slot='s', arm='B1', pair='P'),
                dict(id='t-B1', slot='t', arm='B1', pair='P'), dict(id='t-B0', slot='t', arm='B0', pair='P')]
        got = attempt.slot_scores(rows, {'s-B0': .5, 's-B1': None, 't-B0': 0., 't-B1': 1.})
        self.assertEqual(got, {'P': [(Fraction(1, 2), None), (Fraction(0), Fraction(1))]})
        self.assertIs(type(got['P'][1][1]), Fraction)


class RunFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name) / 'run'
        (self.run / 'units/u000/worker-0').mkdir(parents=True)
        self.rows = attempt.layout(PAIRS[:2], replicates=1)
        files = {n: self.run / f'{n}.json' for n in ('slots', 'block', 'policies')}
        attempt.dump(files['slots'], self.rows)
        attempt.dump(files['block'], {'block': 1})
        attempt.dump(files['policies'], POLICIES)
        runtime = self.run / 'rt'; runtime.mkdir(); (runtime / 'f.py').write_text('x')
        attempt.dump(self.run / 'rtm.json', {'f.py': sha(runtime / 'f.py')})
        paths = {k: str(v) for k, v in files.items()} | dict(runtime=str(runtime), runtimeManifest=str(self.run / 'rtm.json'))
        attempt.dump(self.run / 'config.json', dict(units=[dict(unit='u000', games=len(self.rows))], paths=paths, resources={},
                     manifests={k: sha(v) for k, v in paths.items() if k != 'runtime'}))
        bind_units(self.run, {'u000': self.rows})

    def record(self, winners):
        (self.run / 'units/u000/worker-0').mkdir(parents=True, exist_ok=True)
        with (self.run / 'units/u000/worker-0/games-started.jsonl').open('w') as f:
            f.writelines(json.dumps(started(r)) + '\n' for r in self.rows)
        with (self.run / 'units/u000/worker-0/games.jsonl').open('w') as f:
            f.writelines(json.dumps(game(r, w)) + '\n' for r, w in zip(self.rows, winners))


class Run(RunFixture):
    def test_monitor_is_outcome_and_arm_blind(self):
        # Matters: operators see combined missingness only; it cannot be split by arm or read a score.
        self.record(['p1'] * len(self.rows))
        a = attempt.monitor(self.run); a.pop('observedUtc')
        self.record(['p2'] * len(self.rows))
        b = attempt.monitor(self.run); b.pop('observedUtc')
        self.assertEqual(a, b)
        text = json.dumps(a)
        for word in ('winner', 'score', 'B0', 'B1', 'arm"', self.rows[0]['id']):
            self.assertNotIn(word, text)
        self.assertEqual(a['completed'], 16)

    def test_moving_a_failure_between_arms_cannot_change_the_monitor(self):
        failed = lambda i: dict(status='truncated', errors=[{'stage': 'worker'}])
        outputs = []
        for victim in (0, 1):  # rows 0 and 1 are the two arms of one slot
            with (self.run / 'units/u000/worker-0/games.jsonl').open('w') as f:
                f.writelines(json.dumps(game(r, 'p1') | (failed(i) if i == victim else {})) + '\n' for i, r in enumerate(self.rows))
            m = attempt.monitor(self.run); m.pop('observedUtc'); outputs.append(m)
        self.assertNotEqual(self.rows[0]['arm'], self.rows[1]['arm'])
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual((outputs[0]['missing'], outputs[0]['scheduledToDate']), (1, 16))

    def test_monitor_flags_manifest_drift(self):
        attempt.dump(self.run / 'block.json', {'block': 2})
        self.assertEqual(attempt.monitor(self.run)['integrityProblems'], ['block'])

    def test_score_refuses_before_terminal_reconciliation(self):
        # Matters: an estimate read mid-run is an interim look the registration forbids.
        self.record(['p1'] * len(self.rows)); attempt.dump(self.run / 'units/u000.json', {'phase': 'COMPLETE'})
        with self.assertRaisesRegex(RuntimeError, 'NO_INTERIM_LOOK'):
            attempt.score(self.run, Fraction(12, 5))
        attempt.terminal(self.run)
        result = attempt.score(self.run, Fraction(12, 5))['inference']
        # Both arms won exactly as the home seat dictates (p1 wins), so every slot difference is 0 under seat reversal.
        self.assertEqual((result['pairs'], result['pessimisticMean'], result['missingB0'], result['certify']), (2, '0', 0, False))

    def test_score_refuses_bytes_changed_after_the_terminal_receipt(self):
        # Matters (B6): the receipt closes the attempt; an outcome, config or schedule edited afterwards must not be scored.
        games = self.run / 'units/u000/worker-0/games.jsonl'
        flip = lambda text: text.replace('"p1"', '"p2"', 1)
        edits = {'outcome': (games, flip), 'duplicate': (games, lambda t: t + t.splitlines()[0] + '\n'),
                 'config': (self.run / 'config.json', lambda t: t.replace('"games"', '"games" ', 1)),
                 'schedule': (self.run / 'slots.json', lambda t: t.replace('[', '[ ', 1))}
        for name, (path, edit) in edits.items():
            with self.subTest(name):
                for f in ('terminal-receipt.json', 'units/u000.json'):
                    (self.run / f).unlink(missing_ok=True)
                self.record(['p1'] * len(self.rows)); attempt.dump(self.run / 'units/u000.json', {'phase': 'COMPLETE'})
                original = path.read_text(); attempt.terminal(self.run)
                attempt.score(self.run, Fraction(12, 5))  # unchanged bytes score
                path.write_text(edit(original))
                with self.assertRaisesRegex(RuntimeError, 'changed after the terminal receipt'):
                    attempt.score(self.run, Fraction(12, 5))
                path.write_text(original)

    def test_score_refuses_a_duplicate_record_the_receipt_already_bound(self):
        # Matters: a record file closed with a duplicate id would let one game count twice.
        self.record(['p1'] * len(self.rows)); attempt.dump(self.run / 'units/u000.json', {'phase': 'COMPLETE'})
        attempt.terminal(self.run)
        games = self.run / 'units/u000/worker-0/games.jsonl'
        games.write_text(games.read_text() + games.read_text().splitlines()[0] + '\n')
        receipt = json.loads((self.run / 'terminal-receipt.json').read_bytes())
        receipt['files'] = attempt.outcome_files(self.run, json.loads((self.run / 'config.json').read_bytes()))
        (self.run / 'terminal-receipt.json').write_text(json.dumps(receipt))
        with self.assertRaisesRegex(RuntimeError, 'Duplicate or unscheduled'):
            attempt.score(self.run, Fraction(12, 5))

    def test_records_executed_under_another_assignment_are_never_scored(self):
        # Matters: a game played with another seed, family or model must not be scored as the declared slot.
        for name, field, change in (('seed', 'policySeed', lambda r: r['policySeed'] + 1),
                                    ('families', 'families', lambda r: dict(p1=r['families']['p2'], p2=r['families']['p1'])),
                                    ('model', 'actor:p1', None), ('started slot', 'slot', None)):
            with self.subTest(name):
                for f in ('terminal-receipt.json', 'units/u000.json'):
                    (self.run / f).unlink(missing_ok=True)
                self.record(['p1'] * len(self.rows)); attempt.dump(self.run / 'units/u000.json', {'phase': 'COMPLETE'})
                kind = 'games-started' if name == 'started slot' else 'games'
                path = self.run / f'units/u000/worker-0/{kind}.jsonl';lines = [json.loads(l) for l in path.read_text().splitlines()]
                first = lines[0]
                if name == 'model':first['actors']['p1'] = dict(name='OTHER', sha256='0' * 64)
                elif name == 'started slot':first['slot'] = first['slot'] | dict(policySeed=1)
                else:first[field] = change(first)
                path.write_text(''.join(json.dumps(l) + '\n' for l in lines))
                receipt = json.loads(attempt.terminal(self.run).read_bytes())
                self.assertIn(f"execution:{first['id']}:{kind}:{field}", receipt['integrityProblems'])
                with self.assertRaisesRegex(RuntimeError, 'reconcile'):
                    attempt.score(self.run, Fraction(12, 5))

    def test_a_qualification_run_needs_an_explicit_critical(self):
        self.record(['p1'] * len(self.rows)); attempt.dump(self.run / 'units/u000.json', {'phase': 'COMPLETE'})
        attempt.terminal(self.run)
        with self.assertRaisesRegex(ValueError, 'explicit critical'):
            attempt.score(self.run)

    def test_terminal_reconciles_unstarted_games_as_missing(self):
        self.record(['p1'] * len(self.rows)); attempt.dump(self.run / 'units/u000.json', {'phase': 'FAILED_RETAINED'})
        lines = (self.run / 'units/u000/worker-0/games.jsonl').read_text().splitlines()[:-1]
        (self.run / 'units/u000/worker-0/games.jsonl').write_text('\n'.join(lines) + '\n')
        receipt = json.loads(attempt.terminal(self.run).read_bytes())
        self.assertEqual(sum(sum(v.values()) for v in receipt['statesByArm'].values()), len(self.rows))
        self.assertIn('STARTED_NO_RECORD', json.dumps(receipt['statesByArm']))
        with self.assertRaises(FileExistsError):
            attempt.terminal(self.run)  # one terminal receipt, never rewritten

    def test_a_started_unit_is_never_rerun(self):
        # Matters: rerunning a unit would replace failed or unwanted games.
        with self.assertRaisesRegex(RuntimeError, 'never rerun'):
            attempt.run_unit(self.run, {}, dict(unit='u000', games=8), 0, None)


class TtsYield(unittest.TestCase):
    def test_non_terminal_read_aloud_jobs_hold_unit_starts(self):
        # Matters: the device's TTS work has priority; a unit must not start while a read-aloud job is live.
        with tempfile.TemporaryDirectory() as d:
            Path(d, 'a.json').write_text('{"state": "succeeded"}')
            self.assertEqual(attempt.tts_busy(str(Path(d) / '*.json')), [])
            Path(d, 'b.json').write_text('{"state": "running"}')
            Path(d, 'c.json').write_text('{broken')
            self.assertEqual(sorted(attempt.tts_busy(str(Path(d) / '*.json'))), ['b.json:running', 'c.json:unreadable'])
            self.assertEqual(attempt.tts_busy(None), [])


class BrokerYield(unittest.TestCase):
    """The device's broker work (TTS first, then STT and heavy runtimes) holds every unit start."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.d = Path(self.temp.name); self.proc = self.d / 'proc'; self.proc.mkdir()
        self.status = self.d / 'status.json'
        self.res = dict(readaloudStatus=str(self.status), brokerRuntimeMarkers=['/opt/broker/runtime/'], containerGpuYield=True,
                        exclusiveOf=['g3-replay-a'])

    def process(self, pid, argv, cgroup='0::/user.slice'):
        p = self.proc / str(pid); p.mkdir()
        (p / 'cmdline').write_bytes(argv.replace(' ', '\0').encode() + b'\0'); (p / 'cgroup').write_text(cgroup)

    def busy(self, gpu=()):
        return attempt.broker_busy(self.res, self.proc, lambda: list(gpu) if gpu is not None else None)

    def test_read_aloud_lifecycle_state_holds_starts_only_while_active(self):
        # Matters: TTS has priority over unit starts; a held-warm or stopped worker must not stall the run.
        self.assertEqual(self.busy(), [])
        for state, held in (('busy', True), ('loading', True), ('held_warm', False), ('stopped', False)):
            self.status.write_text(json.dumps(dict(state=state, pid=os.getpid())))
            self.assertEqual(bool(self.busy()), held, state)
        self.status.write_text(json.dumps(dict(state='busy', pid=2**22 + 7)))  # dead worker: its stale status never holds
        self.assertEqual(self.busy(), [])
        self.status.write_text('{broken')
        self.assertEqual(self.busy(), ['read-aloud status unreadable'])

    def test_host_and_container_runtimes_hold_starts(self):
        # Matters: an STT session or a resident LLM can drain the device's memory; attempt units wait for them.
        self.process(10, 'python /opt/broker/runtime/stt/venv/bin/stt --file x')
        self.process(11, 'python -m sglang.launch_server', cgroup='0::/system.slice/docker-abc.scope')
        self.process(12, 'python my_job.py')  # an unrelated GPU user is not the broker
        self.process(14, 'sshd: bash -c ls /opt/broker/runtime/stt')  # a shell naming the path is not a runtime
        self.assertEqual(self.busy(gpu=[11, 12]), ['broker runtime 10', 'container GPU runtime 11'])
        self.assertEqual(self.busy(gpu=None)[-1], 'GPU query failed')  # never read a failed query as idle

    def test_missing_read_aloud_status_is_idle_and_only_an_unreadable_one_holds(self):
        # Matters: the worker publishes its status only while it has run; before that the directory holds just its socket.
        # Reading "missing" as busy would hold every unit start of the locked run forever, while a status that
        # exists but cannot be read may hide a live TTS job (which has priority) and must hold.
        self.assertFalse(self.status.exists())
        self.assertEqual(self.busy(), [])
        for broken in ('{broken', '[1, 2]', ''):
            self.status.write_text(broken)
            self.assertEqual(self.busy(), ['read-aloud status unreadable'], broken)
        self.status.unlink(); self.status.mkdir()  # exists, but no file to read
        self.assertEqual(self.busy(), ['read-aloud status unreadable'])

    def test_the_always_on_idle_reaper_is_not_broker_work(self):
        # Matters: the broker's idle reaper lives beside the runtimes and runs all the time; markers name workload
        # directories, so it matches none of them. Were it read as busy, no unit of the locked run could ever start.
        self.res['brokerRuntimeMarkers'] = ['/opt/broker/runtime/stt', '/opt/broker/runtime/tts', '/opt/broker/runtime/ocr',
                                            '/opt/broker/runtime/qwen', '/opt/broker/runtime-adapters/']
        self.process(30, '/usr/bin/python3 /opt/broker/runtime/broker-idle-reaper.py --config /etc/broker/reaper.toml')
        self.assertEqual(self.busy(), [])
        self.process(31, '/opt/broker/runtime/stt-large/venv/bin/python -m stt_server')  # a workload beside it does hold
        self.assertEqual(self.busy(), ['broker runtime 31'])

    def test_exclusive_jobs_refuse_exposure_and_dispatch(self):
        # Matters: no registered replay may share the device with the locked run; it is refused, never raced.
        self.process(20, 'python run.py /x/g3-replay-a/run')
        self.process(21, 'python other.py')
        self.assertEqual([x.split(':')[0] for x in attempt.exclusive_jobs(self.res, self.proc)], ['20'])


class AdmissionFloor(unittest.TestCase):
    def test_floor_follows_the_locked_lane_count(self):
        # Matters: the admission floor is 3 lane peaks plus the emergency floor, so it depends on the
        # lane count fixed at configure; a stale 3-lane floor on 2 lanes, or a lane count with no floor, must not run.
        res = dict(minimumAvailableGiB={'2': 27, '3': 31})
        self.assertEqual(attempt.admission_floor(dict(resources=res, lanes=3)), 31)
        self.assertEqual(attempt.admission_floor(dict(resources=res, lanes=2)), 27)
        with self.assertRaises(ValueError):
            attempt.admission_floor(dict(resources=res, lanes=4))
        self.assertEqual(attempt.admission_floor(dict(resources=dict(minimumAvailableGiB=40), lanes=4)), 40)


class LedgerOrder(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name) / 'ledger'
        history = Path(self.temp.name) / 'historical-uses.json'
        history.write_text(json.dumps(dict(schema='uu-certification-historical-uses@1', uses=[])))
        self.rule_path = Path(self.temp.name) / 'rule.json'
        self.rule_path.write_text(json.dumps(dict(schema='uu-certification-campaign-rule@1', status='QUALIFIED_CAMPAIGN',
            familywiseAlpha=.05, canonicalLedger=dict(path=str(root), historicalUses=dict(path=str(history), sha256=sha(history)),
            singleControllerBinding=hashlib.sha256(b'c').hexdigest(), ledgerProducer=sha(campaign.__file__)))))
        self.receipt = Path(self.temp.name) / 'exposure.json'; self.receipt.write_text('{"sealed": 1}')
        self.cfg = dict(ledger=dict(root=str(root), rule=str(self.rule_path), controller='c'), candidateSha256='a' * 64,
                        paths=dict(exposureReceipt=str(self.receipt)))
        self.ledger = attempt.ledger_for(self.cfg)

    def test_production_dispatch_needs_recorded_exposure(self):
        # Matters: alpha is charged at first fresh-candidate exposure; a game before that record escapes the ledger.
        self.ledger.reserve('heldout', 'a' * 64, {k: '1' * 64 for k in BINDINGS})
        with self.assertRaises(RuntimeError):
            attempt.require_exposure(self.cfg)
        attempt.expose(self.ledger, 'a' * 64, self.receipt)
        attempt.require_exposure(self.cfg)
        self.receipt.write_text('{"sealed": 2}')
        with self.assertRaisesRegex(RuntimeError, 'changed'):
            attempt.require_exposure(self.cfg)

    def test_alpha_and_single_terminal_event(self):
        row = self.ledger.reserve('heldout', 'a' * 64, {k: '1' * 64 for k in BINDINGS})
        self.assertEqual(row['alpha'], '1/40')  # k = 1: 0.025
        attempt.expose(self.ledger, 'a' * 64, self.receipt)
        attempt.close(self.ledger, 'a' * 64, self.receipt, 'completed')
        with self.assertRaises(ValueError):
            attempt.close(self.ledger, 'a' * 64, self.receipt, 'failed')  # no second look or relabel


class DisplayedPick(unittest.TestCase):
    MAP = [({'kind': 'move', 'moveSlot': 1, 'terastallize': False}, 0),
           ({'kind': 'move', 'moveSlot': 1, 'terastallize': True}, 9),
           ({'kind': 'switch', 'switchSlot': 2}, 4)]

    def test_top_of_the_legal_renormalized_distribution(self):
        # Matters: the advisor shows its most probable legal action, which can differ from the sampled one.
        probs = [0.] * 13; probs[0], probs[9], probs[4], probs[12] = .2, .3, .1, .4  # 12 is illegal
        choice, dist = displayed_pick.shown(probs, self.MAP)
        self.assertEqual(choice, {'kind': 'move', 'moveSlot': 1, 'terastallize': True})
        self.assertAlmostEqual(dist['move:1|tera=1'], .5)

    def test_ties_break_by_companion_action_id(self):
        probs = [0.] * 13; probs[0], probs[4] = .5, .5
        self.assertEqual(displayed_pick.shown(probs, self.MAP[:1] + self.MAP[2:])[0]['kind'], 'move')  # "move:" < "switch:"

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'needs torch (run with the metamon venv)')
    def test_install_keeps_the_worker_sample_and_returns_the_shown_choice(self):
        # Matters: the worker's RNG path and alias index must stay as in the advisor; only the executed choice changes.
        import torch
        probs = torch.zeros(1, 1, 1, 13); probs[0, 0, 0, 4] = .9; probs[0, 0, 0, 0] = .1
        calls = []
        policy = SimpleNamespace(last_dist=SimpleNamespace(probs=probs), pending=(None, self.MAP))
        policy.propose = lambda battle, request, rechoose=False: calls.append(rechoose) or self.MAP[0][0]
        displayed_pick.install(policy)
        self.assertEqual(policy.propose(None, None), {'kind': 'switch', 'switchSlot': 2})
        self.assertEqual(policy.last_pick['sampled'], self.MAP[0][0])
        policy.pending = (None, self.MAP[:2])  # trapped: the switch is no longer legal
        self.assertEqual(policy.propose(None, None, True)['kind'], 'move')
        self.assertEqual(calls, [False, True])
        with self.assertRaises(ValueError):
            displayed_pick.install(policy)


class Runtime(unittest.TestCase):
    def test_edit_anchor_must_be_unique(self):
        # Matters: an anchor that silently fails to apply would freeze a runtime without the certification path.
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / 'base'; (base / 'scripts/uu_selfplay').mkdir(parents=True)
            for rel in attempt.EDITS:
                (base / rel).parent.mkdir(parents=True, exist_ok=True); (base / rel).write_text('nothing here')
            attempt.dump(Path(d) / 'm.json', {rel: sha(base / rel) for rel in attempt.EDITS})
            with self.assertRaisesRegex(ValueError, 'anchor'):
                attempt.build_runtime(base, Path(d) / 'm.json', Path(d) / 'out/runtime', attempt.Path(attempt.__file__).parents[2])

    def test_a_built_runtime_wrapper_accepts_the_worker_it_installs(self):
        # Matters (B3): the frozen wrapper must pin the worker the build copies in, or every certification seat refuses to start.
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / 'base'
            for rel, edits in attempt.EDITS.items():
                (base / rel).parent.mkdir(parents=True, exist_ok=True)
                (base / rel).write_text('\n'.join(old for old, _ in edits) + '\n')
            for rel in attempt.ADDED:  # a qualified base carries older copies that the build replaces
                (base / rel).parent.mkdir(parents=True, exist_ok=True); (base / rel).write_text('old')
            attempt.dump(Path(d) / 'm.json', {rel: sha(base / rel) for rel in [*attempt.EDITS, *attempt.ADDED]})
            target = Path(d) / 'out/runtime'
            attempt.build_runtime(base, Path(d) / 'm.json', target, attempt.Path(attempt.__file__).parents[2])
            line = next(l for l in (target / 'scripts/uu_selfplay/candidate_worker.py').read_text().splitlines()
                        if l.startswith('WORKER_SHA'))
            ns = dict(json=json, WORKER=target / 'scripts/metamon-worker.py'); exec(line, ns)
            self.assertEqual(ns['WORKER_SHA'], sha(target / 'scripts/metamon-worker.py'))
            # The live advisor's lead model (team-preview matching of cosmetic formes) replaces the base runtime's copy.
            project = attempt.Path(attempt.__file__).parents[2]
            self.assertEqual(sha(target / 'scripts/metamon_port/lead_model.py'), sha(project / 'scripts/metamon_port/lead_model.py'))


def supply_manifest(path, families, seed=attempt.SEED, phase='FINAL_AT_CUTOFF', packed=None, shuffle=False):
    """cert-a1-supply-manifest@1 as cert_supply.py writes it, from synthetic family keys."""
    pairs = [(families[i], families[i + 1]) for i in range(0, len(families), 2)]
    keys = attempt.order(pairs, seed)
    if shuffle:
        keys = keys[::-1]
    seat = lambda f: dict(familySha256=f, species=['a'] * 6, packed=(packed or {}).get(f, f'Mon{f}|||ability|move1,move2|||||||]'),
                          imputed=[], illusionRisk=False)
    rows = [dict(pairKey=k, id=f'r{i}', uploadtimeEt='x', source='s', sourceSha256='0' * 64,
                 seats=[seat(f) for f in k.split('|')]) for i, k in enumerate(keys)]
    Path(path).write_text(json.dumps(dict(schema='cert-a1-supply-manifest@1', phase=phase, locked=False,
                                          seedOrderApplied=phase == 'FINAL_AT_CUTOFF', order='x', pairs=rows)))
    return keys


PIN = '5' * 64


def supply_receipts(d, manifest, pin=PIN, fail=(), skip=(), bound=None, row_digest=PIN):
    """cert_supply.py's final status.json and validate-cache.jsonl for every team in a manifest."""
    m = json.loads(Path(manifest).read_bytes())
    status = dict(schema='cert-a1-supply-status@1', phase='FINAL_AT_CUTOFF',
                  manifest=dict(path='manifest-final.json', sha256=bound or sha(manifest), pairs=len(m['pairs'])),
                  inputs=dict(simulator=dict(pinnedDigest=pin, verifiedDigest=pin)))
    Path(d, 'status.json').write_text(json.dumps(status))
    with Path(d, 'validate-cache.jsonl').open('w') as f:
        for p in m['pairs']:
            for s in p['seats']:
                if s['familySha256'] in skip:
                    continue
                team = hashlib.sha256(s['packed'].encode()).hexdigest()
                row = dict(teamSha256=team, exit=int(s['familySha256'] in fail), problems='')
                f.write(json.dumps(row | ({} if row_digest is None else dict(simulatorDigest=row_digest))) + '\n')
    return Path(d, 'status.json'), Path(d, 'validate-cache.jsonl')


class Block(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.d = Path(self.temp.name)
        self.fams = [f'f{i:02d}' for i in range(6)]

    def build(self, name, **receipt):
        status, cache = supply_receipts(self.d, self.d / f'{name}.json', **receipt)
        return attempt.build_block(self.d / f'{name}.json', self.d / f'out-{name}', status, cache, PIN)

    def test_block_reproduces_seeded_order_and_balance(self):
        # Matters: the block must run exactly the registered pairs in the registered order with the 64-slot balance.
        keys = supply_manifest(self.d / 'm.json', self.fams)
        out = self.build('m')
        rows = json.loads((self.d / 'out-m/slots.json').read_bytes())
        self.assertEqual(list(dict.fromkeys(r['pair'] for r in rows)), keys)
        self.assertEqual((out['pairs'], out['games'], out['units']), (3, 3 * 128, 3))
        block = json.loads((self.d / 'out-m/block.json').read_bytes())
        self.assertEqual(block['poolManifestSha256'], sha(self.d / 'out-m/pool/manifest.json'))
        self.assertEqual(block['legality']['simulatorDigest'], PIN)
        for r in block['families']:
            self.assertEqual(sha(self.d / 'out-m/pool' / r['source']), r['sha256'])
            self.assertEqual(r['validateTeam']['exit'], 0)
        cells = Counter((r['pair'], r['homeFamily'], r['home']) for r in rows if r['arm'] == 'B1')
        self.assertEqual(set(cells.values()), {16})

    def test_block_refuses_interim_reordered_or_revival_supply(self):
        supply_manifest(self.d / 'i.json', self.fams, phase='INTERIM_UNLOCKED')
        supply_manifest(self.d / 'r.json', self.fams, shuffle=True)
        supply_manifest(self.d / 'v.json', self.fams, packed={'f03': 'Pawmot|||ironfist|revivalblessing,closecombat|||||||]'})
        for name, why in (('i', 'Final'), ('r', 'order'), ('v', 'Revival')):
            with self.assertRaisesRegex(ValueError, why):
                self.build(name)

    def test_every_team_needs_a_validate_pass_under_the_pinned_simulator(self):
        # Matters: one illegal team crashes its whole unit, so the block is sealed only when all pass.
        supply_manifest(self.d / 'm.json', self.fams)
        cases = (dict(skip={'f03'}), dict(fail={'f04'}), dict(pin='6' * 64), dict(bound='7' * 64),
                 dict(row_digest=None), dict(row_digest='8' * 64))  # rows must each carry the pinned digest
        for i, case in enumerate(cases):
            status, cache = supply_receipts(self.d, self.d / 'm.json', **case)
            with self.assertRaises(ValueError):
                attempt.build_block(self.d / 'm.json', self.d / f'refused-{i}', status, cache, PIN)
            self.assertFalse((self.d / f'refused-{i}').exists())  # nothing sealed, nothing replaced
        with Path(cache).open('a') as f:  # a later failing receipt for a passed team also refuses
            f.write(json.dumps(dict(teamSha256=hashlib.sha256(b'x').hexdigest(), exit=1)) + '\n')
        status, cache = supply_receipts(self.d, self.d / 'm.json')
        team = json.loads((self.d / 'm.json').read_bytes())['pairs'][0]['seats'][0]['packed']
        with Path(cache).open('a') as f:
            f.write(json.dumps(dict(teamSha256=hashlib.sha256(team.encode()).hexdigest(), simulatorDigest=PIN, exit=1,
                                    problems='x')) + '\n')
        with self.assertRaisesRegex(ValueError, 'legality'):
            attempt.build_block(self.d / 'm.json', self.d / 'refused-late', status, cache, PIN)


class Exposure(RunFixture):
    """Production ordering on a temp ledger: reservation, sealed exposure before any unit, one terminal event."""

    def setUp(self):
        super().setUp()
        import shutil
        shutil.rmtree(self.run / 'units')  # nothing has started yet
        root = Path(self.temp.name) / 'ledger'
        history = Path(self.temp.name) / 'history.json'
        history.write_text(json.dumps(dict(schema='uu-certification-historical-uses@1', uses=[])))
        rule = Path(self.temp.name) / 'rule.json'
        rule.write_text(json.dumps(attempt.attempt_rule(root, history, 'c')))
        cfg = json.loads((self.run / 'config.json').read_bytes())
        cfg.update(mode='production', candidateSha256='a' * 64, ledger=dict(root=str(root), rule=str(rule), controller='c'))
        cfg['paths']['exposureReceipt'] = str(self.run / 'exposure-receipt.json')
        attempt.dump(self.run / 'config.json', cfg)
        self.ledger = attempt.ledger_for(cfg)

    def test_expose_before_any_unit_then_one_terminal_event(self):
        with self.assertRaises(ValueError):  # no reservation, no exposure
            attempt.expose_run(self.run)
        (self.run / 'exposure-receipt.json').unlink()
        self.ledger.reserve('heldout', 'a' * 64, {k: '1' * 64 for k in BINDINGS})
        attempt.expose_run(self.run)
        attempt.require_exposure(json.loads((self.run / 'config.json').read_bytes()))
        with self.assertRaises(FileExistsError):  # a second exposure cannot be sealed
            attempt.expose_run(self.run)
        self.record(['p1'] * len(self.rows)); attempt.dump(self.run / 'units/u000.json', {'phase': 'COMPLETE'})
        attempt.terminal(self.run)
        self.assertEqual(attempt.close_run(self.run)['event'], 'completed')
        with self.assertRaises(ValueError):
            attempt.close_run(self.run)

    def test_a_production_run_refuses_a_source_or_simulator_other_than_the_gated_one(self):
        # Matters: the preview gate proved the teams under one source tree and simulator; a run configured with
        # another installation would execute inputs nobody checked.
        cfg = json.loads((self.run / 'config.json').read_bytes())
        cfg['identities'] = dict(sourceTreeSha256='6' * 64, simulatorDigest=PIN);attempt.dump(self.run / 'config.json', cfg)
        with unittest.mock.patch.object(attempt, 'require_cpu_only', lambda: None), \
                unittest.mock.patch.object(attempt, 'exclusive_jobs', lambda r: []), \
                unittest.mock.patch.object(attempt, 'require_exposure', side_effect=AssertionError('reached exposure')), \
                unittest.mock.patch.object(attempt, 'execution_identities', lambda c: dict(sourceTreeSha256='6' * 64, simulatorDigest='0' * 64)):
            with self.assertRaisesRegex(RuntimeError, 'preview-gated'):
                attempt.run(self.run)

    def test_reservation_binds_the_run_and_takes_k_1(self):
        manifest, power = Path(self.temp.name) / 'supply.json', Path(self.temp.name) / 'power.json'
        manifest.write_text('{}'); power.write_text('{"p": 1}')
        lead = Path(self.temp.name) / 'lead.pt'; lead.write_bytes(b'lead')
        cfg = json.loads((self.run / 'config.json').read_bytes())
        cfg['paths']['lead'], cfg['manifests']['lead'] = str(lead), sha(lead)
        attempt.dump(self.run / 'config.json', cfg)
        row = attempt.reserve_run(self.run, manifest, power, 'b' * 64)
        self.assertEqual((row['attemptIndex'], row['alpha'], set(row['bindings'])), (1, '1/40', set(BINDINGS)))
        self.assertEqual(row['bindings']['seeds'], sha(self.run / 'slots.json'))

    def lock_receipt(self, critical='5/2', **override):
        rule = Path(self.temp.name) / 'rule.json'
        value = json.loads(rule.read_bytes()); value['criticalValue'] = critical; rule.write_text(json.dumps(value))
        receipt = dict(result='LOCKED', criticalValue=critical, rule=dict(path=str(rule), sha256=sha(rule)),
                       block=dict(path=str(Path(self.temp.name) / 'block'))) | override
        path = Path(self.temp.name) / 'lock-receipt.json'; path.write_text(json.dumps(receipt))
        return path

    def test_production_scores_only_at_its_own_locked_critical(self):
        # Matters (B5): the registered critical value is fixed at lock; a caller-chosen value or a receipt from another
        # attempt would change the certification decision after outcomes exist.
        import campaign_inference
        self.record(['p1'] * len(self.rows)); attempt.dump(self.run / 'units/u000.json', {'phase': 'COMPLETE'})
        attempt.terminal(self.run)
        lock = self.lock_receipt()
        with unittest.mock.patch.object(campaign_inference, 'bounds', wraps=campaign_inference.bounds) as bounds:
            attempt.score(self.run, lock_receipt=lock)
        self.assertEqual(bounds.call_args.args[1], Fraction(5, 2))
        with self.assertRaisesRegex(ValueError, 'no override'):
            attempt.score(self.run, Fraction(12, 5), lock_receipt=lock)
        with self.assertRaisesRegex(ValueError, 'no override'):
            attempt.score(self.run, Fraction(5, 2))
        foreign = dict(block=dict(path=str(Path(self.temp.name) / 'other/block')))
        for name, bad in (('foreign block', foreign), ('dry run', dict(result='DRY_RUN_LOCKED')),
                          ('other rule', dict(rule=dict(path=str(Path(self.temp.name) / 'x.json'), sha256='0' * 64)))):
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'does not belong'):
                attempt.score(self.run, lock_receipt=self.lock_receipt(**bad))
        lock = self.lock_receipt()
        receipt = json.loads(lock.read_bytes()); receipt['criticalValue'] = '12/5'; lock.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, 'disagree'):
            attempt.score(self.run, lock_receipt=lock)

    def test_exposure_refused_once_a_unit_started(self):
        # Matters: a game played before the exposure record escapes the alpha ledger.
        self.ledger.reserve('heldout', 'a' * 64, {k: '1' * 64 for k in BINDINGS})
        self.record(['p1'] * len(self.rows))
        with self.assertRaisesRegex(RuntimeError, 'already started'):
            attempt.expose_run(self.run)


class AttemptRule(unittest.TestCase):
    """The attempt-1 ledger rule: k = 1 at alpha .025, terminal receipts, no refunds, imported history."""
    CANDIDATE, WEIGHTS = '44cd6cb3911cd51935012ff31ca0fd9b67f650a7076b7cb98acf6323a5f76b66', \
        'a791575df7e080e1e3146b294b2f6409b629e2947a43919bcecf25eb83f501ca'
    REAL_HISTORY = campaign.PROJECT / 'do/certification/historical-uses-with-tensors.json'

    def ledger(self, history):
        # The canonical ledger keeps its imported history beside it; a byte copy keeps the private original untouched.
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        copy = Path(self.temp.name) / 'historical-uses.json'
        copy.write_bytes(Path(history).read_bytes())
        root = Path(self.temp.name) / 'ledger'
        return Ledger(root, attempt.attempt_rule(root, copy, 'c'), 'c')

    def bindings(self, weights):
        return {k: '1' * 64 for k in BINDINGS} | {'modelWeights': weights}

    def test_lifecycle_without_refund(self):
        with tempfile.TemporaryDirectory() as d:
            h = Path(d) / 'h.json'; h.write_text(json.dumps(dict(schema='uu-certification-historical-uses@1', uses=[])))
            ledger = self.ledger(h)
            row = ledger.reserve('heldout', self.CANDIDATE, self.bindings(self.WEIGHTS))
            self.assertEqual((row['attemptIndex'], row['alpha']), (1, '1/40'))
            ledger.record('heldout', self.CANDIDATE, 'exposed', 'e' * 64)
            ledger.record('heldout', self.CANDIDATE, 'failed', 'f' * 64)
            with self.assertRaises(ValueError):  # no second attempt, no refund for this identity
                ledger.reserve('heldout', self.CANDIDATE, self.bindings(self.WEIGHTS))
            with self.assertRaises(ValueError):  # a renamed manifest with the same tensors is the same identity
                ledger.reserve('heldout', 'b' * 64, self.bindings(self.WEIGHTS))
            nxt = ledger.reserve('heldout', 'c' * 64, self.bindings('d' * 64))
            self.assertEqual((nxt['attemptIndex'], nxt['alpha']), (2, '1/120'))  # spent alpha stays spent

    @unittest.skipUnless(REAL_HISTORY.is_file(), 'private history absent in a public clone')
    def test_real_history_admits_this_candidate_and_blocks_a_historical_one(self):
        history = json.loads(self.REAL_HISTORY.read_bytes())['uses']
        self.assertNotIn(self.WEIGHTS, {r['modelWeightsSha256'] for r in history})
        ledger = self.ledger(self.REAL_HISTORY)
        old = next(r for r in history if r['stage'] == 'heldout') if any(r['stage'] == 'heldout' for r in history) else history[0]
        with self.assertRaises(ValueError):
            ledger.reserve(old['stage'], old['candidateSha256'], self.bindings(old['modelWeightsSha256']))
        self.assertEqual(ledger.reserve('heldout', self.CANDIDATE, self.bindings(self.WEIGHTS))['attemptIndex'], 1)


class MissingnessAlarm(RunFixture):
    """A combined rate > 0.25% pauses at a unit boundary; fix and resume are explicit; nothing is redone."""

    def setUp(self):
        super().setUp()
        import shutil
        shutil.rmtree(self.run / 'units')
        cfg = json.loads((self.run / 'config.json').read_bytes())
        # four units of whole slots, 4 games each, registered order u000..u003
        cfg.update(mode='qualification', ledger=None, lanes=1, units=[dict(unit=f'u{i:03d}', games=4) for i in range(4)])
        attempt.dump(self.run / 'config.json', cfg)
        self.unit_rows = {f'u{i:03d}': self.rows[4 * i:4 * i + 4] for i in range(4)}
        bind_units(self.run, self.unit_rows)
        self.fail = {}  # unit -> number of failed games it will record
        self.calls = []
        self.patches = [(attempt, 'require_cpu_only', lambda: None), (attempt, 'run_unit', self.fake_unit)]
        self.saved = [(m, n, getattr(m, n)) for m, n, _ in self.patches]
        for m, n, v in self.patches:
            setattr(m, n, v)
        self.addCleanup(lambda: [setattr(m, n, v) for m, n, v in self.saved])

    def fake_unit(self, run, cfg, unit, lane, stop):
        self.calls.append(unit['unit'])
        out = run / 'units' / unit['unit'] / 'worker-0'
        out.mkdir(parents=True)  # a second dispatch of the same unit would fail here, like the real runner
        rows = self.unit_rows[unit['unit']]
        bad = self.fail.get(unit['unit'], 0)
        with (out / 'games-started.jsonl').open('w') as f:
            f.writelines(json.dumps(started(r)) + '\n' for r in rows)
        with (out / 'games.jsonl').open('w') as f:
            f.writelines(json.dumps(game(r, 'p1') | ({'status': 'truncated', 'errors': [{'s': 1}]} if i < bad else {})) + '\n'
                         for i, r in enumerate(rows))
        report = dict(unit=unit['unit'], phase='COMPLETE', games=unit['games'])
        attempt.dump(run / 'units' / f"{unit['unit']}.json", report)
        return report

    def test_threshold_is_combined_and_strictly_above_a_quarter_percent(self):
        cfg = json.loads((self.run / 'config.json').read_bytes())
        cfg['units'] = [dict(unit='u000', games=400)]
        attempt.dump(self.run / 'config.json', cfg)
        (self.run / 'units/u000/worker-0').mkdir(parents=True)
        attempt.dump(self.run / 'units/u000.json', dict(phase='COMPLETE'))
        for missing, over in ((1, False), (2, True)):
            with (self.run / 'units/u000/worker-0/games.jsonl').open('w') as f:
                for i in range(400):
                    f.write(json.dumps(dict(id=f'g{i}', status='truncated' if i < missing else 'completed', errors=[],
                                            fallbacks=[], winner='p1')) + '\n')
            m = attempt.monitor(self.run)
            self.assertEqual((m['missing'], m['scheduledToDate'], m['overThreshold']), (missing, 400, over))

    def test_alarm_pauses_then_explicit_fix_and_resume_finish_the_same_schedule(self):
        self.fail = {'u001': 1}  # 1 missing of 8 scheduled to date: far above 0.25%
        self.assertEqual(attempt.run(self.run), 3)
        self.assertEqual(self.calls, ['u000', 'u001'])  # paused at the unit boundary, nothing beyond
        self.assertFalse((self.run / 'terminal-receipt.json').exists())
        alarm = attempt.receipts(self.run, 'alarms')[0]
        receipt = json.loads(alarm.read_bytes())
        self.assertEqual((receipt['atPause']['missing'], receipt['atPause']['scheduledToDate']), (1, 8))
        self.assertNotIn('B1', json.dumps(receipt))
        with self.assertRaisesRegex(RuntimeError, 'record-fix'):
            attempt.run(self.run)  # a fresh dispatch is refused
        with self.assertRaisesRegex(RuntimeError, 'no recorded fix'):
            attempt.run(self.run, resume=True)
        with self.assertRaisesRegex(RuntimeError, 'paused or running'):
            attempt.terminal(self.run)  # per-arm closing states are unavailable while paused
        evidence = self.run / 'u001-log.txt'; evidence.write_text('worker OOM in guard log')
        attempt.record_fix(self.run, alarm, 'worker ran out of memory', 'raised the memory floor', [evidence])
        with self.assertRaises(ValueError):
            attempt.record_fix(self.run, alarm, 'again', 'again', [])
        self.assertEqual(attempt.run(self.run, resume=True), 0)
        self.assertEqual(self.calls, ['u000', 'u001', 'u002', 'u003'])  # registered order, u001 not redone
        closed = json.loads((self.run / 'terminal-receipt.json').read_bytes())
        self.assertEqual(sum(r['state'] != 'TERMINAL' for r in closed['rows']), 1)  # the missing game stays missing
        final = attempt.final_missingness(self.run / 'terminal-receipt.json')
        self.assertEqual((final['missing'], final['scheduled'], final['powerConditionHeld']), (1, 16, False))
        self.assertIn('did not hold', final['statement'])

    def test_no_path_reruns_replaces_or_reschedules_a_missing_game(self):
        # Matters: a missing arm may only stay missing; any redo would let outcomes choose the data.
        self.fail = {'u000': 1}
        self.assertEqual(attempt.run(self.run), 3)
        attempt.record_fix(self.run, attempt.receipts(self.run, 'alarms')[0], 'cause', 'fix', [])
        with self.assertRaisesRegex(RuntimeError, 'never rerun'):
            self.saved[1][2](self.run, {}, dict(unit='u000', games=4), 0, None)  # the real runner refuses the unit
        slots = sha(self.run / 'slots.json')
        attempt.run(self.run, resume=True)
        self.assertEqual(self.calls.count('u000'), 1)
        self.assertEqual(sha(self.run / 'slots.json'), slots)  # schedule unchanged
        with self.assertRaisesRegex(RuntimeError, 'terminal'):
            attempt.run(self.run, resume=True)
        public = [n for n in dir(attempt) if not n.startswith('_')]
        for word in ('rerun', 'replace', 'reschedule', 'retry'):
            self.assertFalse([n for n in public if word in n.lower()], word)

    def test_a_schedule_edit_after_a_pause_is_refused(self):
        self.fail = {'u000': 1}
        attempt.run(self.run)
        attempt.record_fix(self.run, attempt.receipts(self.run, 'alarms')[0], 'cause', 'fix', [])
        attempt.dump(self.run / 'slots.json', list(reversed(self.rows)))
        with self.assertRaisesRegex(RuntimeError, 'integrity'):
            attempt.run(self.run, resume=True)

    def test_a_unit_file_edit_after_a_pause_is_refused_even_with_the_same_ids(self):
        # Matters: the collector executes the unit file, not slots.json; a same-ID row with another seed would play
        # one assignment and be scored as another.
        self.fail = {'u000': 1}
        attempt.run(self.run)
        attempt.record_fix(self.run, attempt.receipts(self.run, 'alarms')[0], 'cause', 'fix', [])
        rows = self.unit_rows['u002'];attempt.dump(self.run / 'unit-slots/u002.json', [rows[0] | dict(policySeed=rows[0]['policySeed'] + 1)] + rows[1:])
        with self.assertRaisesRegex(RuntimeError, 'integrity'):
            attempt.run(self.run, resume=True)

    def test_a_drifted_unit_file_is_never_launched(self):
        cfg = json.loads((self.run / 'config.json').read_bytes());(self.run / 'units').mkdir(exist_ok=True)
        rows = self.unit_rows['u000'];attempt.dump(self.run / 'unit-slots/u000.json', [rows[0] | dict(models=dict(p1='X', p2='Y'))] + rows[1:])
        with unittest.mock.patch.object(attempt, 'admission_floor', lambda c: 0), unittest.mock.patch.object(attempt, 'broker_busy', lambda r: []), \
                unittest.mock.patch.object(attempt, 'exclusive_jobs', lambda r: []), unittest.mock.patch.object(attempt, 'available_gib', lambda: 100.), \
                unittest.mock.patch.object(attempt.subprocess, 'Popen', side_effect=AssertionError('launched')):
            with self.assertRaisesRegex(RuntimeError, 'not launched'):
                attempt.RUN_UNIT(self.run, cfg, dict(unit='u000', games=4), 0, __import__('threading').Event())
        self.assertEqual(json.loads((self.run / 'units/u000.json').read_bytes())['phase'], 'UNSTARTED_STOPPED')

    def test_score_reports_the_final_combined_rate(self):
        self.assertEqual(attempt.run(self.run), 0)
        result = attempt.score(self.run, Fraction(12, 5))
        self.assertEqual((result['missingness']['rate'], result['missingness']['powerConditionHeld']), (0., True))

class Lock(unittest.TestCase):
    """The lock verifies the final supply, the cutoff and the targets before its first write; only a dry run may waive the
    time gate and the n-dependent checks, and only under a scratch base."""
    REG = attempt.PROJECT / attempt.ATTEMPT / 'registration.json'

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        d = self.d = Path(self.temp.name)
        self.supply = d / 'supply'; self.supply.mkdir()
        supply_manifest(self.supply / 'manifest-final.json', [f'f{i:02d}' for i in range(6)])
        supply_receipts(self.supply, self.supply / 'manifest-final.json')  # writes validate-cache.jsonl
        self.bindings = d / 'bindings.json'
        self.bindings.write_text(json.dumps(dict(simulator=dict(nativeDistDataConfigDigest=dict(sha256=PIN)))))
        self.inference = d / 'inference.json'
        self.inference.write_text(json.dumps(dict(schema='uu-cert-a1-inference-qualification@1', allPairCountsPass=True,
                                                  table=[dict(pairs=n, critical='49/20', gate='PASS') for n in range(192, 257)])))
        self.status()
        self.gate = d / 'preview-gate.json'
        self.preview_gate()

    def preview_gate(self, **change):
        g = dict(schema='uu-lead-preview-gate@1', ok=True, bad={}, manifestSha256=sha(self.supply / 'manifest-final.json'),
                 teams=6, runtimeManifestSha256=hashlib.sha256(b'{}').hexdigest(), runtimeVerified=True,
                 sourceTreeSha256='6' * 64, simulatorDigest=PIN) | change
        self.gate.write_text(json.dumps(g))

    def status(self, **change):
        s = dict(schema='cert-a1-supply-status@1', phase='FINAL_AT_CUTOFF', qualifiedIndependentPairs=3,
                 manifest=dict(path='manifest-final.json', sha256=sha(self.supply / 'manifest-final.json'), pairs=3),
                 inputs=dict(registrationSha256=sha(self.REG), simulator=dict(pinnedDigest=PIN, verifiedDigest=PIN)),
                 outputs={'validate-cache.jsonl': sha(self.supply / 'validate-cache.jsonl')}) | change
        (self.supply / 'status.json').write_text(json.dumps(s))

    def lock(self, base, **kw):
        return attempt.lock(self.supply, self.inference, self.bindings, self.gate, base, **kw)

    @unittest.skipUnless(REG.is_file(), 'private registration absent in a public clone')
    def test_dry_run_locks_a_scratch_base_and_configures_a_production_run(self):
        base = self.d / 'scratch'
        from zoneinfo import ZoneInfo  # before the cutoff, so the dry run's time-gate waiver stays exercised after it
        before = datetime.datetime(2026, 11, 17, 12, tzinfo=ZoneInfo('America/New_York'))
        receipt = json.loads(self.lock(base, dry_run=True, controller='host', now_et=before).read_bytes())
        self.assertEqual((receipt['result'], sorted(receipt['waived'])), ('DRY_RUN_LOCKED', ['criticalRow', 'pairCountInRange', 'timeGate']))
        rule = json.loads((base / attempt.LAYOUT['rule']).read_bytes())
        ledger = Ledger(base / attempt.LAYOUT['ledger'], rule, 'host')
        ledger.require_qualification()  # the written rule is one the canonical writer accepts
        self.assertEqual((rule['criticalValue'], rule['alpha'], rule['pairs']), ('49/20', '1/40', 3))
        self.assertEqual(json.loads((base / attempt.ATTEMPT_RUN / 'block/block.json').read_bytes())['legality']['simulatorDigest'], PIN)
        reg = json.loads(self.REG.read_bytes())
        runtime = base / 'rt'; (runtime / 'runtime').mkdir(parents=True); (runtime / 'runtime-manifest.json').write_text('{}')
        settings = dict(projectRoot=str(base), nativeRoot='/native', e34=dict(path='/e34', sha256=reg['arms']['e34Sha256']),
                        members=[dict(name=k, sha256=v, path=f'/{k}', epoch=1, policyId=f'x:{k}') for k, v in reg['candidate']['members'].items()],
                        candidatePolicyId='metamon:ActorEnsemble:x', source='/src', nodeModules='/nm', lead=dict(path='/lead', sha256='4' * 64),
                        python='/py', environment={}, lanes=3,
                        resources=dict(minimumAvailableGiB={'2': 27, '3': 31}))
        other = base / 'rt-other'; (other / 'runtime').mkdir(parents=True); (other / 'runtime-manifest.json').write_text('{"x": 1}')
        with self.assertRaisesRegex(ValueError, 'lead-preview gate'):
            attempt.configure(base / attempt.ATTEMPT / 'lock-receipt.json', settings, other, 3)
        block = base / attempt.ATTEMPT_RUN / 'block'
        for name, path, edit, error in (
                ('block bytes', block / 'block.json', lambda b: b + b' ', 'differs from the one the lock sealed'),
                ('same-ID unit row', block / 'unit-slots/u000.json',
                 lambda b: json.dumps([json.loads(b)[0] | dict(policySeed=json.loads(b)[0]['policySeed'] + 1)] + json.loads(b)[1:]).encode(),
                 'row for row')):
            with self.subTest(name):
                original = path.read_bytes();path.write_bytes(edit(original))
                with self.assertRaisesRegex(ValueError, error):
                    attempt.configure(base / attempt.ATTEMPT / 'lock-receipt.json', settings, runtime, 3)
                path.write_bytes(original);shutil.rmtree(block.parent / 'run', ignore_errors=True)
        run = attempt.configure(base / attempt.ATTEMPT / 'lock-receipt.json', settings, runtime, 3)
        cfg = json.loads((run / 'config.json').read_bytes())
        self.assertEqual(cfg['identities'], dict(sourceTreeSha256='6' * 64, simulatorDigest=PIN))
        self.assertEqual(set(cfg['unitSlots']), {u['unit'] for u in cfg['units']})
        self.assertEqual((cfg['mode'], cfg['candidateSha256'], len(cfg['units']), cfg['lanes']),
                         ('production', reg['candidate']['manifestSha256'], 3, 3))
        self.assertEqual(attempt.admission_floor(cfg), 31)  # the configured lanes pick their own floor
        with self.assertRaisesRegex(RuntimeError, 'freshTargets'):  # no second lock over a locked base
            self.lock(base, dry_run=True, controller='host')

    @unittest.skipUnless(REG.is_file(), 'private registration absent in a public clone')
    def test_any_mismatch_refuses_before_the_first_write(self):
        for change in (dict(phase='INTERIM_UNLOCKED'), dict(manifest=dict(sha256='0' * 64, pairs=3)),
                       dict(inputs=dict(registrationSha256='0' * 64, simulator=dict(pinnedDigest=PIN, verifiedDigest=PIN))),
                       dict(inputs=dict(registrationSha256=sha(self.REG), simulator=dict(pinnedDigest=PIN, verifiedDigest='6' * 64))),
                       dict(outputs={'validate-cache.jsonl': '0' * 64})):
            self.status(**change)
            base = self.d / f'scratch-{len(list(self.d.glob("scratch-*")))}'
            with self.assertRaisesRegex(RuntimeError, 'LOCK_REFUSED'):
                self.lock(base, dry_run=True, controller='host')
            self.assertFalse((base / attempt.LAYOUT['rule']).exists())
            self.assertFalse((base / attempt.ATTEMPT_RUN).exists())

    @unittest.skipUnless(REG.is_file(), 'private registration absent in a public clone')
    def test_a_supply_with_any_team_the_lead_model_refuses_never_locks(self):
        # A team the lead model refuses fails every game of its pair, so the supply must not lock with one. A refused,
        # missing, partial or other-manifest gate receipt must stop the lock before its first write; a dry run cannot waive it.
        for change in (dict(ok=False, bad={'f00': 'team_unmatched'}), dict(manifestSha256='0' * 64), dict(teams=5),
                       dict(runtimeManifestSha256=''), dict(schema='other'), dict(runtimeVerified=False),
                       dict(simulatorDigest='0' * 64), dict(sourceTreeSha256=''), None):
            if change is None:
                self.gate.unlink()
            else:
                self.preview_gate(**change)
            base = self.d / f'scratch-{len(list(self.d.glob("scratch-*")))}'
            with self.assertRaisesRegex(RuntimeError, 'leadPreviewGate'):
                self.lock(base, dry_run=True, controller='host')
            self.assertFalse((base / attempt.LAYOUT['rule']).exists())
            self.assertFalse((base / attempt.ATTEMPT_RUN).exists())

    @unittest.skipUnless(REG.is_file(), 'private registration absent in a public clone')
    def test_a_real_lock_refuses_before_the_cutoff_and_a_dry_run_never_targets_the_project(self):
        from zoneinfo import ZoneInfo
        before = datetime.datetime(2026, 11, 17, 23, 59, 58, tzinfo=ZoneInfo('America/New_York'))
        rule = attempt.PROJECT / attempt.LAYOUT['rule']
        existed = rule.exists()
        with self.assertRaisesRegex(RuntimeError, 'timeGate'):
            self.lock(attempt.PROJECT, now_et=before)
        self.assertEqual(rule.exists(), existed)
        with self.assertRaises(ValueError):
            self.lock(attempt.PROJECT, dry_run=True)
        with self.assertRaises(ValueError):
            self.lock(self.d / 'scratch-real')  # a real lock writes only under the project
        after = before + datetime.timedelta(seconds=2)
        self.assertTrue(after > attempt.cutoff_et(json.loads(self.REG.read_bytes())) > before)

class MemoryProbe(unittest.TestCase):
    def test_each_process_counts_once_toward_its_nearest_unit(self):
        # Matters: the floors are sized from these sums; a process counted twice, or a stranger counted, misstates the need.
        import attempt_qualify as q
        G = 2**30
        table = {1: (0, 'init', G, G), 10: (1, 'python batch_collect.py --out /r/run-a/units/u000', G, G),
                 11: (10, 'python batch_server.py --out /r/run-a/units/u000/server', 3 * G, 2 * G),
                 12: (10, 'node batch_collect.mts /r/run-a/units/u000/worker-0/job.json', G, G),
                 13: (12, 'python batch_client.py --socket /tmp/x', G // 2, G // 4),
                 20: (1, 'python batch_collect.py --out /r/run-a/units/u001', G, G),
                 30: (1, 'python other_job.py', 9 * G, 9 * G)}
        trees = q.unit_trees(table, ['/r/run-a'])
        self.assertEqual(trees['run-a/u000'], dict(rss=5 * G + G // 2, pss=4 * G + G // 4, procs=4))
        self.assertEqual(trees['run-a/u001']['procs'], 1)
        self.assertEqual(set(trees), {'run-a/u000', 'run-a/u001'})
        with tempfile.TemporaryDirectory() as d:
            samples = Path(d) / 's.jsonl'
            samples.write_text(''.join(json.dumps(dict(t=i, available=40 * G, units={'run-a/u000': dict(rss=i * G, pss=i * G, procs=3)})) + '\n'
                                       for i in range(1, 21)))
            out = q.memprobe_summary(samples, Path(d) / 'sum.json')
        self.assertEqual((out['units']['run-a/u000']['peakPssGiB'], out['units']['run-a/u000']['p95PssGiB']), (20.0, 20.0))
        self.assertEqual(out['byRun']['run-a']['units'], 1)

class LaneProbe(unittest.TestCase):
    """The lock step reads only this file to fix the lane count, so it must be computed, never permissive."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.d = Path(self.temp.name)
        import attempt_qualify
        self.q = attempt_qualify

    def run_dir(self, name, lanes, slots, games, hours, phases=None, peaks=None):
        run = self.d / name; (run / 'units').mkdir(parents=True); (run / 'rt').mkdir()
        attempt.dump(run / 'rtm.json', {})
        attempt.dump(run / 'slots.json', [dict(slot=s, arm=a, id=f'{s}-{a}') for s in slots for a in ('B0', 'B1')])
        phases = phases or ['COMPLETE'] * lanes
        units = [dict(unit=f'u{i:03d}', games=2) for i in range(len(phases))]
        attempt.dump(run / 'config.json', dict(lanes=lanes, units=units, paths=dict(runtime=str(run / 'rt'),
                     runtimeManifest=str(run / 'rtm.json')), manifests={'runtimeManifest': sha(run / 'rtm.json')}))
        bind_units(run, {u['unit']: [] for u in units})
        t0 = datetime.datetime(2026, 11, 16, 11, tzinfo=datetime.timezone.utc)
        for u, phase in zip(units, phases):
            attempt.dump(run / 'units' / f"{u['unit']}.json", dict(phase=phase, startedUtc=t0.isoformat(),
                         endedUtc=(t0 + datetime.timedelta(hours=hours)).isoformat()))
        attempt.dump(run / 'terminal-receipt.json', dict(scheduled=2 * len(slots), configSha256=sha(run / 'config.json'),
                     statesByArm=dict(B0=dict(TERMINAL=games // 2), B1=dict(TERMINAL=games - games // 2))))
        return run, {f"{name}/{u['unit']}": dict(peakRssGiB=p) for u, p in zip(units, peaks or [4.0] * len(units))}

    def probe(self, specs, out='result.json'):
        runs, units = [], {}
        for spec in specs:
            run, u = self.run_dir(*spec); runs.append(run); units |= u
        attempt.dump(self.d / 'mem.json', dict(units=units))
        return self.q.lane_probe_result(self.d / out, runs, [self.d / 'mem.json'])

    def slots(self, i, n=4):
        return [f's{i}{k}' for k in range(n)]

    def test_rates_pool_both_runs_of_each_lane_count_and_peak_is_three_lane_only(self):
        # Matters: 2-3-3-2 cancels linear drift in background load only if each rate is total games over total hours;
        # averaging the two runs' rates would weight a slow run like a fast one. The 2-lane run's larger peak must not
        # count: the 4.5 GiB condition is about lanes packed three at a time.
        r = self.probe([('a', 2, self.slots(0), 64, 1, None, [5.0, 5.0]), ('b', 3, self.slots(1), 96, 1, None, [4.1, 4.3, 4.2]),
                        ('c', 3, self.slots(2), 96, 1), ('d', 2, self.slots(3), 64, 3)])
        self.assertEqual((r['rate2GamesPerHour'], r['rate3GamesPerHour'], r['allUnitsComplete'], r['maxLanePeakRssGiB']),
                         (32.0, 96.0, True, 4.3))
        self.assertEqual([x['gamesPerHour'] for x in r['runs']], [64.0, 96.0, 96.0, 21.333])
        self.assertEqual(len({x['slotsSha256'] for x in r['runs']}), 4)
        self.assertEqual(json.loads((self.d / 'result.json').read_bytes())['rate2GamesPerHour'], 32.0)

    def test_overlapping_or_unequal_slot_sets_are_refused_and_nothing_is_written(self):
        # Matters: the lane comparison uses equal, disjoint slot sets; a reused or larger set would let the
        # teams, not the lanes, decide the rate.
        bad = {'overlap': [self.slots(0), self.slots(1), self.slots(2), self.slots(0)[:1] + self.slots(3)[1:]],
               'unequal': [self.slots(0), self.slots(1), self.slots(2), self.slots(3, 5)]}
        for case, sets in bad.items():
            with self.subTest(case), tempfile.TemporaryDirectory() as d:
                self.d = Path(d)
                with self.assertRaisesRegex(ValueError, 'overlap' if case == 'overlap' else 'differ in size'):
                    self.probe([(n, l, s, 8, 1) for n, l, s in zip('abcd', (2, 3, 3, 2), sets)])
                self.assertFalse((self.d / 'result.json').exists())

    def test_a_failed_unit_is_recorded_as_incomplete_not_hidden(self):
        # Matters: a lane count that crashes a unit must resolve to 2 lanes; dropping the unit would read as success.
        r = self.probe([('a', 2, self.slots(0), 8, 1), ('b', 3, self.slots(1), 8, 1, ['COMPLETE', 'FAILED_RETAINED', 'COMPLETE']),
                        ('c', 3, self.slots(2), 8, 1), ('d', 2, self.slots(3), 8, 1)])
        self.assertIs(r['allUnitsComplete'], False)

    def test_wrong_order_live_units_or_unsampled_lanes_refuse(self):
        # Matters: each would make the result describe something other than the registered probe.
        cases = {'order': ([2, 2, 3, 3], None, None, '2-3-3-2'), 'live': ([2, 3, 3, 2], ['RUNNING', 'COMPLETE', 'COMPLETE'], None, 'still live'),
                 'unsampled': ([2, 3, 3, 2], None, 'drop', 'no memory samples')}
        for case, (lanes, phases, drop, msg) in cases.items():
            with self.subTest(case), tempfile.TemporaryDirectory() as d:
                self.d = Path(d)
                runs, units = [], {}
                for i, (n, l) in enumerate(zip('abcd', lanes)):
                    run, u = self.run_dir(n, l, self.slots(i), 8, 1, phases if n == 'b' else None)
                    runs.append(run); units |= u
                if drop:
                    units.pop('b/u001')
                attempt.dump(self.d / 'mem.json', dict(units=units))
                with self.assertRaisesRegex(ValueError, msg):
                    self.q.lane_probe_result(self.d / 'result.json', runs, [self.d / 'mem.json'])
                self.assertFalse((self.d / 'result.json').exists())


    def test_a_probe_that_ran_but_gives_no_comparison_is_written_as_failed(self):
        # Matters: a failed probe means 2 lanes; it must reach the lock as a file saying so, with its reason, not as a
        # refusal that blocks the lock path or as a zero rate the lock step reads as malformed.
        cases = {'zero 2-lane games': ([0, 8, 8, 0], [None] * 4, '0 completed games in the 2-lane runs'),
                 'stopped run': ([8, 8, 8, 8], [None, ['COMPLETE', 'UNSTARTED_STOPPED', 'PENDING'], None, None], 'never ran'),
                 'every 3-lane unit failed': ([8, 8, 8, 8], [None, ['FAILED_RETAINED'] * 3, ['FAILED_RETAINED'] * 3, None],
                                              'no completed 3-lane unit')}
        for case, (games, phases, why) in cases.items():
            with self.subTest(case), tempfile.TemporaryDirectory() as d:
                self.d = Path(d)
                r = self.probe([(n, l, self.slots(i), g, 1, ph) for i, (n, l, g, ph) in enumerate(zip('abcd', (2, 3, 3, 2), games, phases))])
                self.assertIs(r['probeFailed'], True); self.assertIn(why, r['reason']); self.assertIs(r['allUnitsComplete'], False)
                self.assertNotIn('rate3GamesPerHour', r)
                self.assertEqual(len(json.loads((self.d / 'result.json').read_bytes())['runs']), 4)

    def test_deadline_fallback_quotes_the_refusal_only_after_the_deadline_and_never_replaces_a_result(self):
        # Matters: nothing in the lock path is hand-typed; the fallback must not run before its deadline or
        # overwrite a real result, and its reason must be the refusal the tool itself printed.
        import contextlib, io
        from zoneinfo import ZoneInfo
        made = [self.run_dir(n, l, s, 8, 1) for n, l, s in zip('abcd', (2, 3, 3, 2), [self.slots(0)] * 4)]  # every run reuses one set
        runs = [r for r, _ in made]
        attempt.dump(self.d / 'mem.json', dict(units={k: v for _, u in made for k, v in u.items()}))
        err = io.StringIO()
        with contextlib.redirect_stderr(err), unittest.mock.patch.object(sys, 'argv', ['q', 'lane-probe-result', str(self.d / 'result.json'),
                                                                                   '--runs', *map(str, runs), '--memprobes', str(self.d / 'mem.json')]):
            self.assertEqual(self.q.main(), 2)
        self.assertFalse((self.d / 'result.json').exists())
        refusal = self.d / 'refusal.txt'; refusal.write_text(err.getvalue())
        et = ZoneInfo('America/New_York')
        with self.assertRaisesRegex(ValueError, 'before'):
            self.q.lane_probe_fallback(self.d / 'result.json', refusal, datetime.datetime(2026, 11, 17, 11, 59, tzinfo=et))
        r = self.q.lane_probe_fallback(self.d / 'result.json', refusal, datetime.datetime(2026, 11, 17, 12, 0, tzinfo=et))
        self.assertEqual(json.loads((self.d / 'result.json').read_bytes()), r)
        self.assertEqual(set(r), {'probeFailed', 'reason'})
        self.assertTrue(r['reason'].startswith('integrity failure unresolved by deadline: Probe slot sets overlap'))
        self.assertEqual((self.d / 'result.refusal.txt').read_text(), err.getvalue())
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.q.lane_probe_fallback(self.d / 'result.json', refusal, datetime.datetime(2026, 11, 18, tzinfo=et))

    def test_deadline_fallback_resolves_a_probe_that_left_no_file_from_its_own_evidence(self):
        # Matters: the lock aborts on a missing result after `attempt.py lock` has run, and hand-written JSON is
        # forbidden. A probe that never started, failed its preflight or died mid-run must still reach the lock as a
        # probeFailed file (read as 2 lanes) whose reason says what happened, never a blank.
        from zoneinfo import ZoneInfo
        et = ZoneInfo('America/New_York'); noon = datetime.datetime(2026, 11, 17, 12, 0, tzinfo=et)
        cases = {'never started': (None, None, None, ['never started']),
                 'preflight failed': (dict(phase='PREFLIGHT_FAILED', observedUtc='2026-11-16T06:00:05+00:00'), None, '',
                                      ['PREFLIGHT_FAILED', '2026-11-16T06:00:05']),
                 'died mid-run': (dict(phase='RUNNING r2-3lane', observedUtc='2026-11-16T09:12:00+00:00', runs={}),
                                  'run r2-3lane unit 4\nKilled\n\n', None, ['RUNNING r2-3lane', 'last log line: Killed'])}
        for case, (status, log, refusal_text, expect) in cases.items():
            with self.subTest(case), tempfile.TemporaryDirectory() as d:
                probe = Path(d); (probe / 'r1-2lane').mkdir()  # a built tree has its run dirs before launch
                if status is not None:
                    (probe / 'status.json').write_text(json.dumps(status))
                if log is not None:
                    (probe / 'probe.log').write_text(log)
                refusal = probe / 'refusal.txt'
                if refusal_text is not None:
                    refusal.write_text(refusal_text)
                with self.assertRaisesRegex(ValueError, 'before'):
                    self.q.lane_probe_fallback(probe / 'result.json', refusal, noon - datetime.timedelta(minutes=1))
                self.assertFalse((probe / 'result.json').exists())
                r = self.q.lane_probe_fallback(probe / 'result.json', refusal, noon)
                self.assertEqual(set(r), {'probeFailed', 'reason'}); self.assertIs(r['probeFailed'], True)
                self.assertTrue(r['reason'].startswith('no probe result by deadline: '))
                for want in expect:
                    self.assertIn(want, r['reason'])
                self.assertEqual(json.loads((probe / 'result.json').read_bytes()), r)
                self.assertFalse((probe / 'result.refusal.txt').exists())
                with self.assertRaisesRegex(ValueError, 'already exists'):
                    self.q.lane_probe_fallback(probe / 'result.json', refusal, noon + datetime.timedelta(days=1))

    def test_deadline_fallback_never_replaces_an_existing_result_even_without_a_refusal(self):
        # Matters: a real probe result decides the lane count; no fallback path may overwrite it.
        from zoneinfo import ZoneInfo
        et = ZoneInfo('America/New_York')
        (self.d / 'result.json').write_text('{"rate2GamesPerHour": 10}')
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.q.lane_probe_fallback(self.d / 'result.json', self.d / 'refusal.txt', datetime.datetime(2026, 11, 17, 13, tzinfo=et))
        self.assertEqual((self.d / 'result.json').read_text(), '{"rate2GamesPerHour": 10}')


class Inputs(unittest.TestCase):
    """Device-local inputs drift between the authoring host and the controller host; step 0 must catch every kind."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.d = Path(self.temp.name)
        (self.d / 'rt/pkg').mkdir(parents=True); (self.d / 'rt/pkg/a.py').write_text('a'); (self.d / 'settings.json').write_text('{}')
        (self.d / 'out').mkdir(); (self.d / 'out/config.json').write_text('{}')
        self.spec = dict(entries=[dict(path='rt', exact=True), dict(path='settings.json'), dict(path='out', exact=False)])
        with unittest.mock.patch('platform.node', return_value='macbox'):
            attempt.input_manifest(self.spec, self.d, self.d / 'm.json')
        self.expected = sha(self.d / 'm.json')

    def verify(self, expected=None, host='winbox'):
        with unittest.mock.patch('platform.node', return_value=host):
            return attempt.verify_inputs(self.d / 'm.json', expected or self.expected, self.d)

    def test_an_unchanged_controller_copy_verifies_and_caches_or_new_outputs_do_not_count(self):
        # Matters: running the controller writes bytecode caches and run outputs; those are not input drift.
        (self.d / 'rt/pkg/__pycache__').mkdir(); (self.d / 'rt/pkg/__pycache__/a.cpython-312.pyc').write_text('c')
        (self.d / 'out/units.json').write_text('{}')
        self.assertEqual(self.verify(), [])

    def test_every_kind_of_drift_stops_step_0(self):
        # Matters: the old settings sat on the controller host for hours; a changed, missing or stray input must stop
        # the lock path, whichever file it is.
        (self.d / 'settings.json').write_text('{"old": 1}'); (self.d / 'rt/pkg/stray.py').write_text('x')
        (self.d / 'out/config.json').unlink()
        self.assertEqual(sorted(self.verify()), ['changed settings.json', 'extra rt/pkg/stray.py', 'missing out/config.json'])

    def test_the_reference_must_be_the_expected_one_and_never_made_on_the_controller(self):
        # Matters: regenerating the manifest on the controller host would bless whatever drifted there.
        self.assertIn('not the expected', self.verify(expected='0' * 64)[0])
        self.assertIn('generated on this host', self.verify(host='macbox')[0])
        with self.assertRaises(FileNotFoundError):  # a named input that is absent is never pinned as empty
            attempt.input_manifest(dict(entries=[dict(path='absent.json')]), self.d)


class LaneProbeLaunch(unittest.TestCase):
    """The detached probe decides the locked lane count, so its plan, preconditions and partial failures must be exact."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.d = Path(self.temp.name)
        import attempt_qualify
        self.q = attempt_qualify

    def test_plan_gives_four_equal_disjoint_runs_or_refuses(self):
        # Matters: the lane comparison uses equal, disjoint slot sets; too few units must not shrink one run.
        chunks = [[dict(slot=f'p{i}-{k}') for k in range(4)] for i in range(25)]
        plan = self.q.probe_plan(chunks)
        self.assertEqual(list(plan), ['r1-2lane', 'r2-3lane', 'r3-3lane', 'r4-2lane'])
        self.assertEqual({len(v) for v in plan.values()}, {6})
        slots = [r['slot'] for v in plan.values() for c in v for r in c]
        self.assertEqual(len(slots), len(set(slots)))
        with self.assertRaises(ValueError):
            self.q.probe_plan(chunks[:23])

    def test_only_registered_yielding_jobs_leave_the_exclusive_list(self):
        # Matters: a job that yields may share the probe; every other registered job still refuses it.
        res = dict(minimumAvailableGiB={'2': 27, '3': 31}, exclusiveOf=['orig', 'tail', 'late'])
        self.assertEqual(self.q.probe_resources(res, ['tail'])['exclusiveOf'], ['orig', 'late'])
        self.assertEqual(res['exclusiveOf'], ['orig', 'tail', 'late'])
        with self.assertRaises(ValueError):
            self.q.probe_resources(res, ['unknown'])

    def checks(self):
        orig, late, tail = self.d / 'g3-orig-v1', self.d / 'g3-late-v1', self.d / 'g3-tail-v1'
        (orig / 'execution').mkdir(parents=True); late.mkdir(); tail.mkdir()
        attempt.dump(orig / 'execution/closure.json', dict(phase='CLOSED_EXACT'))
        attempt.dump(late / 'preregistration.json', dict(deadline=dict(hardStopUtc='2026-11-15T02:45:00+00:00')))
        attempt.dump(tail / 'preregistration.json', dict(resources=dict(yieldToProcesses=['cert-a1-', 'scripts/uu_eval/attempt(_qualify)?\\.py'],
                                                                         yieldExcludeSubstrings=['remrun.cli'])))
        attempt.dump(self.d / 'dry.json', dict(result='PASS'))
        (self.d / 'in').mkdir(); (self.d / 'in/settings.json').write_text('{}')
        with unittest.mock.patch('platform.node', return_value='macbox'):
            attempt.input_manifest(dict(entries=[dict(path='in', exact=True)]), self.d, self.d / 'inputs.json')
        (self.d / 'runbook.md').write_text(f"## 0. Inputs\nINPUTS_SHA256={sha(self.d / 'inputs.json')}\n")
        return dict(original=str(orig), finished=str(late), yielding=str(tail), dryRunStatus=str(self.d / 'dry.json'),
                    projectRoot='/proj/root', runbook=str(self.d / 'runbook.md'), inputsManifest=str(self.d / 'inputs.json'),
                    root=str(self.d))

    def test_each_precondition_blocks_the_launch_on_its_own(self):
        # Matters: the launch is pre-authorized only when all four hold and the dry run passed; any one failing must stop
        # it, with its evidence recorded for the report.
        from zoneinfo import ZoneInfo
        at = datetime.datetime(2026, 11, 16, 1, tzinfo=ZoneInfo('America/New_York'))
        argv = ['scripts/uu_eval/attempt_qualify.py', 'lane-probe', '/proj/root/probe']
        base = dict(procs=[(5, ['python', 'x.py'])], gpu=lambda: [])
        cases = {'ok': ({}, None), 'original live': (dict(procs=[(9, ['python', '/x/g3-orig-v1/run.py'])]), 'originalClosed'),
                 'late before hard stop': (dict(now=datetime.datetime(2026, 11, 14, 21, 44, tzinfo=ZoneInfo('America/New_York'))),
                                           'finishedPastHardStop'),
                 'gpu query failed': (dict(gpu=lambda: None), 'noProjectGpuWork'),
                 'project gpu job': (dict(procs=[(7, ['python', '/proj/root/train.py'])], gpu=lambda: [7]), 'noProjectGpuWork')}
        for case, (kw, failing) in cases.items():
            with self.subTest(case), tempfile.TemporaryDirectory() as d:
                self.d = Path(d); checks = self.checks(); (self.d / 'probe').mkdir()
                with unittest.mock.patch.object(sys, 'argv', argv):
                    r = self.q.lane_probe_preflight(self.d / 'probe', checks, **(dict(now=at) | base | kw))
                self.assertEqual(r['ok'], failing is None)
                self.assertEqual([k for k, v in r['preconditions'].items() if not v['ok']], [failing] if failing else [])
        for case, edit, key in (('not closed', lambda c: (Path(c['original']) / 'execution/closure.json').unlink(), 'originalClosed'),
                                ('dry run failed', lambda c: attempt.dump(Path(c['dryRunStatus']), dict(result='FAIL')), 'dryRunPassed'),
                                ('input drifted', lambda c: (Path(c['root']) / 'in/settings.json').write_text('{"old": 1}'), 'inputsVerified'),
                                ('no step-0 sha', lambda c: Path(c['runbook']).write_text('no sha here'), 'inputsVerified')):
            with self.subTest(case), tempfile.TemporaryDirectory() as d:
                self.d = Path(d); checks = self.checks(); edit(checks); (self.d / 'probe').mkdir()
                with unittest.mock.patch.object(sys, 'argv', argv):
                    r = self.q.lane_probe_preflight(self.d / 'probe', checks, **(dict(now=at) | base))
                self.assertFalse(r['preconditions'][key]['ok'])
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.object(sys, 'argv', ['other.py']):
            self.d = Path(d); checks = self.checks(); (self.d / 'probe').mkdir()
            r = self.q.lane_probe_preflight(self.d / 'probe', checks, **(dict(now=at) | base))
            self.assertFalse(r['preconditions']['yieldingYieldsToProbe']['ok'])  # the tail would not see this process

    def probe_dir(self):
        probe = self.d / 'probe'
        for i, (name, lanes) in enumerate(zip(self.q.PROBE_RUNS, self.q.PROBE_LANES)):
            run = probe / name; (run / 'units').mkdir(parents=True); (run / 'rt').mkdir()
            attempt.dump(run / 'rtm.json', {})
            attempt.dump(run / 'slots.json', [dict(slot=f's{i}{k}', arm='B0', id=f's{i}{k}') for k in range(4)])
            attempt.dump(run / 'config.json', dict(lanes=lanes, units=[dict(unit=f'u{k:03d}', games=2) for k in range(lanes)],
                         paths=dict(runtime=str(run / 'rt'), runtimeManifest=str(run / 'rtm.json')),
                         manifests={'runtimeManifest': sha(run / 'rtm.json')}))
            bind_units(run, {f'u{k:03d}': [] for k in range(lanes)})
        return probe

    def fake(self, probe, fail_run=None):
        called = []

        def call(cmd):
            action, run = cmd[2], Path(cmd[3]); called.append((action, run.name))
            cfg = json.loads((run / 'config.json').read_bytes())
            if action == 'run':
                t0 = datetime.datetime(2026, 11, 16, 6, tzinfo=datetime.timezone.utc)
                for k, u in enumerate(cfg['units']):
                    attempt.dump(run / 'units' / f"{u['unit']}.json", dict(phase='FAILED_RETAINED' if run.name == fail_run and k == 0 else 'COMPLETE',
                                 startedUtc=t0.isoformat(), endedUtc=(t0 + datetime.timedelta(hours=1)).isoformat()))
                attempt.dump(probe / f'memprobe-{run.name}.json', dict(units={f"{run.name}/{u['unit']}": dict(peakRssGiB=4.0) for u in cfg['units']}))
            else:
                attempt.dump(run / 'terminal-receipt.json', dict(scheduled=4, configSha256=sha(run / 'config.json'),
                                                                 statesByArm=dict(B0=dict(TERMINAL=8 * cfg['lanes']))))
            return SimpleNamespace(returncode=0)
        return call, called

    def test_an_incomplete_run_stops_the_probe_and_still_writes_a_failed_result(self):
        # Matters: once a run fails a unit the rule gives 2 lanes whatever follows, so later runs would only burn the
        # host's day; the lock path still needs a written result to read, never a missing file.
        probe = self.probe_dir(); call, called = self.fake(probe, fail_run='r2-3lane')
        ok = lambda p, c: dict(ok=True)
        self.assertEqual(self.q.lane_probe(probe, {}, call=call, preflight=ok, sample=False, cpu_only=lambda: None), 0)
        self.assertEqual(called, [('run', 'r1-2lane'), ('terminal', 'r1-2lane'), ('run', 'r2-3lane'), ('terminal', 'r2-3lane')])
        r = json.loads((probe / 'result.json').read_bytes())
        self.assertIs(r['probeFailed'], True); self.assertIn('never ran', r['reason'])
        self.assertIn('stoppedEarly', json.loads((probe / 'status.json').read_bytes()))

    def test_a_complete_probe_writes_the_four_fields_and_a_failed_preflight_runs_nothing(self):
        # Matters: the full path is the one the launch selects; a failed precondition must leave the host untouched.
        probe = self.probe_dir(); call, called = self.fake(probe)
        self.assertEqual(self.q.lane_probe(probe, {}, call=call, preflight=lambda p, c: dict(ok=True), sample=False, cpu_only=lambda: None), 0)
        r = json.loads((probe / 'result.json').read_bytes())
        self.assertEqual((r['rate2GamesPerHour'], r['rate3GamesPerHour'], r['allUnitsComplete'], r['maxLanePeakRssGiB']), (16.0, 24.0, True, 4.0))
        with tempfile.TemporaryDirectory() as d:
            self.d = Path(d); probe = self.probe_dir(); call, called = self.fake(probe)
            self.assertEqual(self.q.lane_probe(probe, {}, call=call, preflight=lambda p, c: dict(ok=False), sample=False,
                                               cpu_only=lambda: None), 3)
            self.assertEqual(called, [])
            self.assertEqual(json.loads((probe / 'status.json').read_bytes())['phase'], 'PREFLIGHT_FAILED')
            self.assertFalse((probe / 'result.json').exists())


if __name__ == '__main__':
    unittest.main()
