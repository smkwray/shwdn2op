"""Whole-cohort exact replay keeps every original and every failure; nothing is rerun or replaced."""
import datetime
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import copy
from types import SimpleNamespace
from unittest.mock import patch

import cohort_replay as cr

# Stand-in verifier: behaviour per game id; every invocation is counted so reruns are visible.
FAKE = r'''
import json, sys, time
from pathlib import Path
game = Path(sys.argv[1]); name = game.name
with open(game.parents[4] / 'invocations.log', 'a') as s: s.write(name + '\n')
if name.endswith('fail'): sys.exit(1)
if name.endswith('slow'): time.sleep(30)
status = 'SOMETHING_ELSE' if name.endswith('drift') else 'PASS_EXACT_RECORDED_CHOICE_NATIVE_REPLAY'
(game / 'native-replay.json').write_text(json.dumps(dict(status=status, choices=3, modelOrNNCalls=0,
    publicAndBothPrivateTracesEqualExceptWallclock=True)))
'''


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()



class FakeProc:
    """psutil.Process stand-in for both scan styles: .info (an attrs scan) and pid/name()/cmdline() (per-process reads).
    With an error set, reading it raises that error, as psutil's macOS proc_cmdline once raised SystemError."""
    def __init__(self, pid, name, cmdline, error=None):
        self.pid, self._name, self._cmdline, self.error = pid, name, cmdline, error

    @property
    def info(self):
        if self.error:raise self.error
        return dict(pid=self.pid, name=self._name, cmdline=self._cmdline)

    def name(self):
        return self._name

    def cmdline(self):
        if self.error:raise self.error
        return self._cmdline

class Cohort:
    """Blocks of two games (the last may be short); block 0 is closed by an earlier exact replay."""
    def __init__(self, root, names):
        self.root = root;self.out = root / 'qualification';self.out.mkdir()
        slots = [dict(id=n) for n in names];(root / 'slots.json').write_text(json.dumps(slots))
        manifest = {};proofs = []
        for index, slot in enumerate(slots):
            block = index // 2;games = root / 'cohort' / f'production-{block:04d}' / 'games' / 'worker-0';game = games / slot['id']
            game.mkdir(parents=True)
            for name in cr.ORIGINALS:(game / name).write_text(name + slot['id'])
            (game / 'summary.json').write_text(json.dumps(dict(status='completed', versions=dict(engines=['engine-a']))))
            with (games / 'games-started.jsonl').open('a') as s:s.write(json.dumps(dict(id=slot['id'], slot=slot)) + '\n')
            with (games / 'games.jsonl').open('a') as s:s.write(json.dumps(dict(id=slot['id'], status='completed')) + '\n')
            if block == 0:
                receipt = game / 'native-replay.json'
                receipt.write_text(json.dumps(dict(status=cr.EXACT, modelOrNNCalls=0, publicAndBothPrivateTracesEqualExceptWallclock=True)))
                proofs.append(dict(id=slot['id'], receipt=str(receipt), sha256=sha(receipt)))
                manifest |= {str(game / n):sha(game / n) for n in cr.ORIGINALS}
        (root / 'prior-result.json').write_text(json.dumps(dict(pass_=True, originalFilesUnchanged=True, proofs=proofs)))
        (root / 'prior-manifest.json').write_text(json.dumps(manifest))
        (root / 'fake.py').write_text(FAKE)
        self.reg = dict(
            cohort=dict(slots=str(root / 'slots.json'), blockSize=2, blocks=(len(names) + 1) // 2, gamesRoot=str(root / 'cohort/{stage}/games/worker-0')),
            priorExact=[dict(blocks=[0], result=str(root / 'prior-result.json'), resultSha256=sha(root / 'prior-result.json'),
                             inputManifest=str(root / 'prior-manifest.json'), inputManifestSha256=sha(root / 'prior-manifest.json'))],
            replayBlocks=list(range(1, (len(names) + 1) // 2)), bindings={str(root / 'slots.json'):sha(root / 'slots.json')},
            runtime=dict(verifier=[sys.executable, str(root / 'fake.py')], cwd=str(root), timeoutMs=1000, processTimeoutSeconds=10,
                         engineVersions=['engine-a'], environment={}),
            resources=dict(workers=2, nice=0, minimumAvailableGiB=40, maximumCpuBusyPercent=85, stableSeconds=0,
                           ttsJobs=None, ttsTerminal=[], stopMarker=str(root / 'STOP')),
            deadline=dict(stopStartingUtc='2099-01-01T00:00:00+00:00', hardStopUtc='2099-01-01T01:00:00+00:00'))
        self.write()

    def write(self):(self.out / 'preregistration.json').write_text(json.dumps(self.reg))

    def invocations(self):
        path = self.root / 'invocations.log'
        return path.read_text().split() if path.exists() else []


OPEN = lambda res:([], dict(availableGiB=99, cpuBusyPercent=1))


class CohortReplay(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory();self.root = Path(self.tmp.name)

    def tearDown(self):self.tmp.cleanup()

    def test_all_exact_closes_whole_cohort_and_prior_block_is_not_replayed(self):
        c = Cohort(self.root, ['a0', 'a1', 'b0', 'b1', 'c0', 'c1'])
        state = cr.run(c.reg, c.out, gate=OPEN)
        self.assertEqual(state['phase'], 'COMPLETE_EXACT');self.assertTrue(state['originalFilesUnchanged'])
        closure = cr.close(c.reg, c.out)
        self.assertTrue(closure['pass_']);self.assertEqual(closure['exact'], 6)
        self.assertEqual(sorted(c.invocations()), ['b0', 'b1', 'c0', 'c1'])  # block 0 verified from its prior closure only

    def test_short_last_block_is_replayed_and_counted(self):
        c = Cohort(self.root, ['a0', 'a1', 'b0', 'b1', 'c0'])
        self.assertEqual(cr.run(c.reg, c.out, gate=OPEN)['phase'], 'COMPLETE_EXACT')
        closure = cr.close(c.reg, c.out)
        self.assertTrue(closure['pass_']);self.assertEqual((closure['games'], closure['exact']), (5, 5))
        self.assertEqual(closure['blocks'][-1]['exact'], 1)

    def multisource(self):
        c = Cohort(self.root, ['a0', 'a1', 'b0', 'bfail', 'c0', 'c1'])
        sources = []
        for block in range(3):
            root = cr.games_root(c.reg, block);slots = cr.block_slots(c.reg, block)
            if block == 2:
                # The source retains a censored collection outcome, never eligible for replay.
                slots = slots[:1]
                (root / 'games.jsonl').write_text(json.dumps(dict(id='c0', status='completed')) + '\n' +
                                                  json.dumps(dict(id='c1', status='truncated')) + '\n')
            if block == 1:
                # A physically separate collector root, with its own engine identity.
                target = self.root / 'other' / 'production-0001' / 'games' / 'worker-0'
                target.parent.mkdir(parents=True);root.rename(target);root = target
                for slot in slots:
                    (root / slot['id'] / 'summary.json').write_text(json.dumps(dict(status='completed', versions=dict(engines=['engine-b']))))
            sources.append(dict(gamesRoot=str(root), slots=slots, runtime='b' if block == 1 else 'a',
                                journals={n:sha(root / n) for n in ['games-started.jsonl', 'games.jsonl']}))
        c.reg['cohort'] = dict(blocks=3, sources=sources)
        c.reg['runtimeProfiles'] = {'a':copy.deepcopy(c.reg['runtime']), 'b':copy.deepcopy(c.reg['runtime'])}
        c.reg['runtimeProfiles']['b']['engineVersions'] = ['engine-b']
        c.write();return c

    def test_multiple_sources_keep_partial_failures_and_resume_without_reruns(self):
        c = self.multisource()
        cr.run(c.reg, c.out, gate=OPEN)
        result = cr.close(c.reg, c.out)
        self.assertEqual((result['games'], result['exact']), (5, 4))
        self.assertEqual(result['retainedFailures'], [dict(block=1, id='bfail', verdict='FAILED_RETAINED')])
        self.assertEqual(sorted(c.invocations()), ['b0', 'bfail', 'c0'])
        cr.run(c.reg, c.out, gate=OPEN)
        self.assertEqual(len(c.invocations()), 3)

    def test_multiple_sources_reject_journal_drift_and_duplicate_ids_before_replay(self):
        c = self.multisource();source = c.reg['cohort']['sources'][2]
        source['journals']['games.jsonl'] = '0' * 64
        with self.assertRaisesRegex(AssertionError, 'Closed journal drift'):cr.run(c.reg, c.out, gate=OPEN)
        self.assertEqual(c.invocations(), [])
        source['slots'] = c.reg['cohort']['sources'][1]['slots']
        with self.assertRaisesRegex(AssertionError, 'Duplicate selected'):cr.replay_blocks(c.reg)

    def test_failures_are_retained_once_and_the_cohort_does_not_pass(self):
        c = Cohort(self.root, ['a0', 'a1', 'b0', 'bfail', 'cdrift', 'c1'])
        state = cr.run(c.reg, c.out, gate=OPEN)
        self.assertEqual(state['phase'], 'COMPLETE_WITH_RETAINED_FAILURES');self.assertEqual(state['exact'], 2)
        closure = cr.close(c.reg, c.out)
        self.assertFalse(closure['pass_']);self.assertEqual(closure['phase'], 'CLOSED_WITH_RETAINED_FAILURES')
        self.assertEqual({(f['id'], f['verdict']) for f in closure['retainedFailures']},
                         {('bfail', 'FAILED_RETAINED'), ('cdrift', 'NONEXACT_RETAINED')})
        self.assertEqual(sorted(c.invocations()), ['b0', 'bfail', 'c1', 'cdrift'])  # each game tried exactly once
        cr.run(c.reg, c.out, gate=OPEN)                                             # a second run reruns nothing
        self.assertEqual(len(c.invocations()), 4)

    def test_resume_retains_a_started_game_without_verdict_and_never_reruns_it(self):
        c = Cohort(self.root, ['a0', 'a1', 'b0', 'b1', 'c0', 'c1'])
        (self.root / 'STOP').touch()
        self.assertEqual(cr.run(c.reg, c.out, gate=OPEN)['phase'], 'STOPPED_RETAINED')
        self.assertEqual(c.invocations(), [])
        with (c.out / 'ledger.jsonl').open('a') as s:s.write(json.dumps(dict(event='start', id='b1', block=1)) + '\n')  # crash mid-game
        (self.root / 'STOP').unlink()
        cr.run(c.reg, c.out, gate=OPEN)
        self.assertNotIn('b1', c.invocations())
        closure = cr.close(c.reg, c.out)
        self.assertEqual(closure['retainedFailures'], [dict(block=1, id='b1', verdict='INTERRUPTED_RETAINED')])
        self.assertEqual(closure['exact'], 5)

    def test_receipt_lost_after_an_exact_verdict_is_retained_and_never_rerun(self):
        c = Cohort(self.root, ['a0', 'a1', 'b0', 'b1', 'c0', 'c1'])
        cr.run(c.reg, c.out, gate=OPEN)
        (self.root / 'cohort/production-0001/games/worker-0/b0/native-replay.json').write_bytes(b'')  # power cut: data never reached disk
        with self.assertRaisesRegex(AssertionError, 'Receipt drift'):cr.close(c.reg, c.out)            # unaudited loss fails loud
        cr.run(c.reg, c.out, gate=OPEN)                                                                 # resume audits the evidence
        self.assertEqual(sorted(c.invocations()), ['b0', 'b1', 'c0', 'c1'])
        closure = cr.close(c.reg, c.out)
        self.assertFalse(closure['pass_']);self.assertEqual(closure['exact'], 5)
        self.assertEqual(closure['retainedFailures'], [dict(block=1, id='b0', verdict='EVIDENCE_LOST_RETAINED')])
        cr.run(c.reg, c.out, gate=OPEN)                                                                 # a second resume adds nothing
        self.assertEqual(sum(r['event'] == 'evidence-lost' for r in cr.ledger_rows(c.out)), 1)

    def test_amendment_binds_the_producer_to_this_registration(self):
        c = Cohort(self.root, ['a0', 'a1', 'b0', 'b1', 'c0', 'c1'])
        producer = self.root / 'producer.py';producer.write_text('v2')
        c.reg['producerSha256'] = sha(cr.__file__);c.write()
        with self.assertRaisesRegex(AssertionError, 'Producer drift'):cr.check_producer(c.reg, c.out, producer)
        amendment = c.out / 'amendment-01.json'
        amendment.write_text(json.dumps(dict(preregistrationSha256='0' * 64, producerSha256=sha(producer))))
        with self.assertRaisesRegex(AssertionError, 'another registration'):cr.check_producer(c.reg, c.out, producer)
        amendment.write_text(json.dumps(dict(preregistrationSha256=sha(c.out / 'preregistration.json'), producerSha256=sha(producer))))
        self.assertEqual(cr.check_producer(c.reg, c.out, producer), 'amendment-01.json')
        with self.assertRaisesRegex(AssertionError, 'against amendment'):cr.check_producer(c.reg, c.out, cr.__file__)

    def test_windows_collectors_use_windows_primitives(self):
        # Collectors replay their own stages natively on Windows: no killpg, no directory fsync, idle class for nice 19.
        calls, opened = [], []
        real_open = cr.os.open
        def open_file_only(path, flags):
            if Path(path).is_dir():raise PermissionError('Windows cannot open a directory')
            if not flags & cr.os.O_RDWR:raise OSError(9, 'Windows fsync needs a writable handle')
            opened.append(Path(path).name);return real_open(path, flags)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'receipt.json').write_text('{}')
            idle = lambda value:patch.object(cr.psutil, 'Process', lambda:SimpleNamespace(nice=lambda:value))
            with patch.object(cr, 'WINDOWS', True), patch.object(cr.psutil, 'IDLE_PRIORITY_CLASS', 64, create=True), \
                    patch.object(cr.subprocess, 'run', lambda argv, **kw:calls.append(argv)), patch.object(cr.os, 'open', open_file_only):
                cr.kill_tree(SimpleNamespace(pid=4242))
                cr.durable(Path(tmp) / 'receipt.json', Path(tmp), Path(tmp) / 'absent.json')
                with idle(64):self.assertTrue(cr.low_priority(dict(nice=19)))
                with idle(32):self.assertFalse(cr.low_priority(dict(nice=19)))   # normal class is not nice 19
                with idle(32):self.assertTrue(cr.low_priority(dict(nice=0)))
        self.assertEqual(calls, [['taskkill', '/F', '/T', '/PID', '4242']]);self.assertEqual(opened, ['receipt.json'])

    def test_gate_yields_while_a_priority_process_is_alive(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        res = dict(minimumAvailableGiB=0, maximumCpuBusyPercent=101, ttsJobs=None, ttsTerminal=[],
                   yieldToProcesses=['uu-ensemble-distill-v1/', 'uu-actor-ensemble-v2b/'])
        procs = [FakeProc(11, 'python', ['python', 'tmp/x/uu-ensemble-distill-v1/recovery/run.py']),
                 FakeProc(12, 'tail', ['tail', '-f', 'tmp/x/uu-actor-ensemble-v2b/log']),
                 FakeProc(13, 'python3', ['python3', 'other.py'])]
        with patch.object(cr.psutil, 'process_iter', lambda attrs=None:procs), patch.object(cr.psutil, 'cpu_percent', lambda interval:1):
            reasons, _ = cr.gate(res)
            self.assertEqual(reasons, ['priority process 11 (uu-ensemble-distill-v1/)'])   # a tail of a log is not a live screen
            reasons, _ = cr.gate(res | dict(yieldToProcesses=[]))
            self.assertEqual(reasons, [])

    def test_gate_yields_only_to_processes_playing_screen_units(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        res = dict(minimumAvailableGiB=0, maximumCpuBusyPercent=101, ttsJobs=None, ttsTerminal=[],
                   yieldToProcesses=[r'uu-ensemble-distill-v1/screen/run/units/', r'uu-actor-ensemble-v2b/.*/units/'],
                   yieldExcludeSubstrings=['remrun.cli'])
        row = lambda pid, name, *args:FakeProc(pid, name, list(args))
        procs = [row(1, 'python', 'python', 'ensemble_v2b.py', 'queue', '/x/uu-actor-ensemble-v2b'),          # waiter: no game
                 row(2, 'python3', '/usr/bin/python3', '-m', 'remrun.cli', 'observe', '--', 'x', '/x/uu-actor-ensemble-v2b/run/units/u1'),
                 row(3, 'python', 'python', 'batch_collect.py', '--out', '/x/uu-actor-ensemble-v2b/run/units/u007'),
                 row(4, 'node', 'node', 'sim.mts', '/x/uu-ensemble-distill-v1/screen/run/units/u003/server'),
                 row(5, 'python', 'python', 'distill_resume.py', 'supervise', '--out', '/x/uu-ensemble-distill-v1')]  # supervisor
        with patch.object(cr.psutil, 'process_iter', lambda attrs=None:procs), patch.object(cr.psutil, 'cpu_percent', lambda interval:1):
            reasons, _ = cr.gate(res)
        self.assertEqual([r.split()[2] for r in reasons], ['3', '4'])
        with patch.object(cr.psutil, 'process_iter', lambda attrs=None:procs[:1] + procs[4:]), patch.object(cr.psutil, 'cpu_percent', lambda interval:1):
            self.assertEqual(cr.gate(res)[0], [])   # only waiters and supervisors: replay proceeds

    def test_an_unreadable_process_fails_closed_only_while_it_exists(self):
        # The scans exist to yield to priority processes. A process whose command line cannot be read (macOS raised
        # SystemError) must not end the scan; if it has exited it is skipped, if it still exists the gate stays closed.
        from unittest.mock import patch
        res = dict(minimumAvailableGiB=0, maximumCpuBusyPercent=101, ttsJobs=None, ttsTerminal=[], yieldToProcesses=['batch_collect\\.py'])
        bad = FakeProc(21, 'python', ['python', 'x'], error=SystemError('proc_cmdline returned a result with an exception set'))
        procs = [FakeProc(11, 'python3', ['python3', 'other.py']), bad]
        for exists, want in ((False, []), (True, ['unreadable process 21'])):
            with self.subTest(exists=exists), patch.object(cr.psutil, 'process_iter', lambda attrs=None:procs), \
                    patch.object(cr.psutil, 'pid_exists', lambda pid:exists), patch.object(cr.psutil, 'cpu_percent', lambda interval:1):
                self.assertEqual(cr.gate(res)[0], want)

    def test_phase_yield_fails_closed_on_an_unreadable_live_process(self):
        from unittest.mock import patch
        status = self.root / 'run-status.json';status.write_text(json.dumps(dict(phase='RUNNING')))
        rule = dict(name='other', status=str(status), terminalReceipt=str(self.root / 'none.json'), yieldPhases=['RUNNING'],
                    processPattern=r'other_run\.py')
        bad = FakeProc(31, 'python', ['python', 'other_run.py'], error=SystemError('proc_cmdline'))
        for exists, closed in ((False, False), (True, True)):
            with self.subTest(exists=exists), patch.object(cr.psutil, 'process_iter', lambda attrs=None:[bad]), \
                    patch.object(cr.psutil, 'pid_exists', lambda pid:exists):
                reasons = cr.phase_yields([rule])
                self.assertEqual(bool(reasons), closed)
                if closed:self.assertIn('unreadable process 31', reasons[0])

    def test_phase_yield_covers_a_whole_run_phase_but_not_waiting_or_terminal(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        status, closed = self.root / 'queue-status.json', self.root / 'closed.json'
        rule = dict(name='v2b', status=str(status), terminalReceipt=str(closed), yieldPhases=['DISPATCHING'],
                    processPattern=r'uu-actor-ensemble-v2b/producer/.*ensemble_v2b\.py (queue|resume)')
        runner = FakeProc(7, 'python', ['python', '/x/uu-actor-ensemble-v2b/producer/s/ensemble_v2b.py', 'queue', '/x'])
        wrapper = FakeProc(8, 'python3', ['python3', '-m', 'remrun.cli', 'observe', '--', 'python',
                                                                              '/x/uu-actor-ensemble-v2b/producer/s/ensemble_v2b.py', 'queue'])
        def check(phase, procs):
            if phase is None:status.unlink(missing_ok=True)
            elif phase == 'garbage':status.write_text('{')
            else:status.write_text(json.dumps(dict(phase=phase)))
            with patch.object(cr.psutil, 'process_iter', lambda attrs=None:procs):return cr.phase_yields([rule], ['remrun.cli'])
        self.assertEqual(check('WAIT_DISTILLATION', [runner, wrapper]), [])                   # waiter only: no yield
        self.assertEqual(len(check('DISPATCHING', [runner, wrapper])), 1)                     # run phase, between games: yield
        self.assertEqual(check('DISPATCHING', [wrapper]), [])                                 # status alone (wrapper excluded): no yield
        self.assertEqual(len(check('garbage', [runner])), 1)                                  # unreadable status, live runner: fail closed
        self.assertEqual(check('PAUSED_DIAGNOSIS', []), [])                                   # runner exited: resume
        closed.write_text('{}')
        self.assertEqual(check('DISPATCHING', [runner]), [])                                  # terminal receipt: resume

    def test_phase_yield_holds_until_its_registered_release_then_replay_runs(self):
        # The tail replay waits behind a long original replay, but must still finish before its own deadline.
        from types import SimpleNamespace
        from unittest.mock import patch
        c = Cohort(self.root, ['a0', 'a1', 'b0', 'b1'])
        status = self.root / 'original-status.json';status.write_text(json.dumps(dict(phase='RUNNING_SHARED_REPLAY')))
        rule = dict(name='original', status=str(status), terminalReceipt=str(self.root / 'closure.json'), yieldPhases=['RUNNING_SHARED_REPLAY'],
                    processPattern=r'g3-original-qualification-v1/run_qualified\.py', releaseUtc='2030-01-01T00:00:00+00:00')
        c.reg['resources'] |= dict(minimumAvailableGiB=0, maximumCpuBusyPercent=101, yieldToPhases=[rule]);c.write()
        runner = FakeProc(7, 'python', ['python', '/x/g3-original-qualification-v1/run_qualified.py'])
        real = cr.psutil.process_iter
        procs = lambda attrs=None:[runner, *real()]
        def at(moment):
            ticks = iter(range(10**6))
            return lambda:moment + datetime.timedelta(seconds=5 * next(ticks))
        before = datetime.datetime(2029, 12, 31, 23, 59, 0, tzinfo=datetime.timezone.utc)
        c.reg['deadline']['stopStartingUtc'] = '2029-12-31T23:59:30+00:00';c.write()
        with patch.object(cr.psutil, 'process_iter', procs), patch.object(cr, 'now', lambda:before):
            state = cr.run(c.reg, c.out, clock=at(before))
        self.assertEqual((state['unstarted'], c.invocations()), (2, []))          # live original run phase: no start
        self.assertIn('original run phase RUNNING_SHARED_REPLAY', state['gate']['reasons'][0])
        after = datetime.datetime(2030, 1, 1, 0, 0, 1, tzinfo=datetime.timezone.utc)
        c.reg['deadline']['stopStartingUtc'] = '2030-01-01T00:01:01+00:00';c.write()   # bounded: an unreleased yield fails, not hangs
        with patch.object(cr.psutil, 'process_iter', procs), patch.object(cr, 'now', lambda:after):
            state = cr.run(c.reg, c.out, clock=at(after))
        self.assertEqual((state['phase'], sorted(c.invocations())), ('COMPLETE_EXACT', ['b0', 'b1']))   # released: replay runs

    def test_closed_gate_starts_no_game_before_the_deadline(self):
        c = Cohort(self.root, ['a0', 'a1', 'b0', 'b1', 'c0', 'c1'])
        c.reg['deadline']['stopStartingUtc'] = '2030-01-01T00:00:00+00:00';c.write()
        ticks = iter(range(10**6))
        clock = lambda:datetime.datetime(2029, 12, 31, 23, 59, 50, tzinfo=datetime.timezone.utc) + datetime.timedelta(seconds=next(ticks))
        state = cr.run(c.reg, c.out, gate=lambda res:(['CPU 99% >= 85'], {}), clock=clock)
        self.assertEqual((state['phase'], state['unstarted'], state['stopCause']), ('STOPPED_RETAINED', 4, 'deadline'))
        self.assertEqual(c.invocations(), []);self.assertGreaterEqual(state['yields'], 1)
        self.assertEqual(cr.close(c.reg, c.out)['phase'], 'CLOSED_PARTIAL_RETAINED')

    def test_host_heat_stop_kills_the_game_in_flight(self):
        # A host HOLD (its marker) or a lost watcher (stale heartbeat) must end the running game within seconds,
        # not when it finishes: the replay host is the one that power-cuts when held hot.
        import os, threading, time, heat_guard
        for case in ('marker', 'heartbeat'):
            with self.subTest(case), tempfile.TemporaryDirectory() as d:
                root = Path(d);c = Cohort(root, ['a0', 'a1', 'bslow', 'b1'])
                marker = root / 'STOP-host';beat = Path(heat_guard.heartbeat_path(marker));beat.touch()
                c.reg['resources'] |= dict(hostStopMarker=str(marker), workers=1);c.write()
                trip = (lambda:marker.touch()) if case == 'marker' else (lambda:os.utime(beat, (0, 0)))
                timer = threading.Timer(2.0, trip);timer.start()
                began = time.monotonic();state = cr.run(c.reg, c.out, gate=OPEN)
                timer.cancel()
                self.assertLess(time.monotonic() - began, 15)   # the slow game sleeps 30 s
                self.assertTrue(state['stopCause'].startswith('host stop: ' + ('STOP_MARKER' if case == 'marker' else 'HEARTBEAT_STALE')))
                _, done = cr.verdicts(c.out)
                self.assertEqual(done['bslow']['verdict'], 'INTERRUPTED_RETAINED')
                self.assertNotIn('b1', done)

    def test_without_a_host_guard_nothing_changes(self):
        c = Cohort(self.root, ['a0', 'a1', 'b0', 'b1'])
        self.assertNotIn('hostStopMarker', c.reg['resources'])
        self.assertEqual(cr.run(c.reg, c.out, gate=OPEN)['phase'], 'COMPLETE_EXACT')

    def test_timeout_is_a_retained_failure(self):
        c = Cohort(self.root, ['a0', 'a1', 'bslow', 'b1', 'c0', 'c1'])
        c.reg['runtime']['processTimeoutSeconds'] = 1;c.write()
        cr.run(c.reg, c.out, gate=OPEN)
        self.assertEqual(cr.close(c.reg, c.out)['retainedFailures'], [dict(block=1, id='bslow', verdict='TIMEOUT_RETAINED')])

    def test_changed_original_fails_the_closure(self):
        c = Cohort(self.root, ['a0', 'a1', 'b0', 'b1', 'c0', 'c1'])
        cr.run(c.reg, c.out, gate=OPEN)
        (self.root / 'cohort/production-0002/games/worker-0/c0/trajectory.jsonl').write_text('edited')
        with self.assertRaisesRegex(AssertionError, 'Original changed'):cr.close(c.reg, c.out)

    def test_changed_prior_receipt_fails(self):
        c = Cohort(self.root, ['a0', 'a1', 'b0', 'b1', 'c0', 'c1'])
        (self.root / 'cohort/production-0000/games/worker-0/a1/native-replay.json').write_text('{}')
        with self.assertRaises(AssertionError):cr.run(c.reg, c.out, gate=OPEN)
        self.assertEqual(c.invocations(), [])

    def test_existing_receipt_in_a_replay_block_refuses_before_any_game(self):
        c = Cohort(self.root, ['a0', 'a1', 'b0', 'b1', 'c0', 'c1'])
        (self.root / 'cohort/production-0002/games/worker-0/c1/native-replay.json').write_text('{}')
        with self.assertRaisesRegex(AssertionError, 'Receipt exists before replay'):cr.run(c.reg, c.out, gate=OPEN)
        self.assertEqual(c.invocations(), []);self.assertFalse((c.out / 'ledger.jsonl').exists())


if __name__ == '__main__':unittest.main()
