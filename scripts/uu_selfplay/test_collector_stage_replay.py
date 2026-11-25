"""A collector replays every completed game of its own finished stage, leaves the stage untouched, and its
per-game verdicts can be compared one-for-one with another host's replay of the same block."""
import hashlib
import json
import subprocess
import os
from pathlib import Path
import sys
import tempfile
import unittest

import collector_stage_replay as csr

# Stand-in verifier: per-game behaviour from the game id or FAKE_FAIL; counts invocations so reruns are visible.
FAKE = r'''
import json, os, sys
from pathlib import Path
game = Path(sys.argv[1]); name = game.name
with open(Path(os.environ['FAKE_LOG']), 'a') as s: s.write(name + '\n')
if name in os.environ.get('FAKE_FAIL', '').split(','): sys.exit(1)
choices = 4 if name in os.environ.get('FAKE_CHOICES', '').split(',') else 3
(game / 'native-replay.json').write_text(json.dumps(dict(status='PASS_EXACT_RECORDED_CHOICE_NATIVE_REPLAY', choices=choices,
    modelOrNNCalls=0, publicAndBothPrivateTracesEqualExceptWallclock=True)))
'''


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(Path(root).rglob('*')) if p.is_file()}


class CollectorStageReplay(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='collector-replay-');self.root = Path(self.tmp.name)
        self.stage = self.root / 'production-0007' / 'worker-0';self.stage.mkdir(parents=True)
        self.runtime = self.root / 'production-0007' / 'runtime';(self.runtime / 'node_modules').mkdir(parents=True)
        (self.runtime / 'engine.js').write_text('engine');(self.runtime / 'node_modules' / 'dep.js').write_text('dep')
        (self.root / 'fake.py').write_text(FAKE);self.log = self.root / 'invocations.log'
        os.environ['FAKE_LOG'] = str(self.log);os.environ.pop('FAKE_FAIL', None);os.environ.pop('FAKE_CHOICES', None)
        # Five started games: two completed, one failed (retained, not replayed), two completed.
        for index, status in enumerate(['completed', 'completed', 'failed', 'completed', 'completed']):
            identifier = f'g-{index}';slot = dict(id=identifier, policySeed=index)
            with (self.stage / 'games-started.jsonl').open('a') as s:s.write(json.dumps(dict(id=identifier, slot=slot)) + '\n')
            with (self.stage / 'games.jsonl').open('a') as s:s.write(json.dumps(dict(id=identifier, status=status)) + '\n')
            game = self.stage / identifier;game.mkdir()
            for name in csr.ORIGINALS:(game / name).write_text(name + identifier)
            (game / 'summary.json').write_text(json.dumps(dict(status=status, versions=dict(engines=['engine-a']))))
        self.before = snapshot(self.root / 'production-0007')

    def tearDown(self):
        self.tmp.cleanup()

    def request(self, name, **overrides):
        out = self.root / name;out.mkdir()
        request = dict(schema=csr.REQUEST_SCHEMA, label='winbox-production-0007', stageRoot=str(self.stage), selectedIds=None,
                       sourceFiles=None, runtimeFiles=None,
                       runtime=dict(cwd=str(self.runtime), verifier=[sys.executable, str(self.root / 'fake.py')], timeoutMs=1000,
                                    processTimeoutSeconds=20, engineVersions=['engine-a'], environment={}),
                       resources=dict(workers=1, nice=0, minimumAvailableGiB=0, maximumCpuBusyPercent=101, stableSeconds=0,
                                      ttsJobs=None, ttsTerminal=[], stopMarker=str(out / 'STOP')),
                       deadline=dict(stopStartingUtc='2099-01-01T00:00:00+00:00', hardStopUtc='2099-01-01T01:00:00+00:00'))
        request.update(overrides);(out / 'request.json').write_text(json.dumps(request))
        return out / 'request.json'

    def replay(self, name, **overrides):
        request = self.request(name, **overrides);csr.prepare(request)
        return request.parent, csr.run(request.parent)

    def invocations(self):
        return self.log.read_text().split() if self.log.exists() else []

    def test_every_completed_game_is_replayed_once_and_the_stage_is_untouched(self):
        out, code = self.replay('ns')
        self.assertEqual(code, 0)
        closure = json.loads((out / 'closure.json').read_bytes())
        self.assertEqual((closure['pass_'], closure['games'], closure['exact'], closure['unstarted']), (True, 4, 4, 0))
        self.assertEqual(sorted(self.invocations()), ['g-0', 'g-1', 'g-3', 'g-4'])   # the failed game is not replayed
        self.assertEqual(snapshot(self.root / 'production-0007'), self.before)       # receipts land in the copy only
        reg = json.loads((out / 'preregistration.json').read_bytes())
        self.assertEqual(reg['unselectedStartedGames'], 1);self.assertEqual(reg['resources']['workers'], 1)
        runtime = json.loads((out / 'runtime-manifest.json').read_bytes())
        self.assertEqual(set(runtime), {'engine.js'})   # node_modules is not part of the bound runtime
        rows = [json.loads(line) for line in (out / 'ledger.jsonl').read_text().splitlines()]
        verdict = next(r for r in rows if r['event'] == 'verdict')
        self.assertTrue({'id', 'block', 'verdict', 'returncode', 'logSha256', 'seconds', 'receiptSha256', 'choices', 'utc'} <= set(verdict))
        self.assertEqual(csr.run(out), 0);self.assertEqual(len(self.invocations()), 4)   # a second run reruns nothing

    @unittest.skipIf(os.name == 'nt', 'POSIX nice levels (Windows uses the idle priority class)')
    def test_run_entry_point_started_at_the_lowest_priority_replays_the_stage(self):
        # Why: started at nice 20 (zsh BG_NICE on macOS), the entry point must not try to raise or even re-read its priority
        # with os.nice(0) (EPERM at 20 on macOS); it must still run and close the cohort.
        request = self.request('lowest');csr.prepare(request)
        r = subprocess.run([sys.executable, str(Path(csr.__file__)), 'run', str(request.parent)], capture_output=True, text=True, timeout=120,
                           preexec_fn=lambda: os.setpriority(os.PRIO_PROCESS, 0, 20))
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertTrue(json.loads((request.parent / 'closure.json').read_bytes())['pass_'])

    def test_a_host_heat_guard_travels_with_the_frozen_producer(self):
        # The namespace's frozen cohort_replay.py imports heat_guard when a host stop is registered; without its own
        # bound copy beside it the replay died at the first loop (a real collector parity once failed this way).
        import heat_guard
        marker = self.root / 'STOP-host';Path(heat_guard.heartbeat_path(marker)).touch()
        resources = dict(workers=1, nice=0, minimumAvailableGiB=0, maximumCpuBusyPercent=101, stableSeconds=0, ttsJobs=None,
                         ttsTerminal=[], stopMarker=str(self.root / 'guarded' / 'STOP'), hostStopMarker=str(marker))
        out, code = self.replay('guarded', resources=resources)
        self.assertEqual(code, 0)
        self.assertTrue(json.loads((out / 'closure.json').read_bytes())['pass_'])
        reg = json.loads((out / 'preregistration.json').read_bytes())
        bound = {Path(p).name: d for p, d in reg['bindings'].items()}
        self.assertEqual(bound['heat_guard.py'], sha(out / 'heat_guard.py'))

    def test_the_sealed_producer_reaches_the_host_stop_under_isolated_python(self):
        # The namespace's frozen producer must find its bound heat_guard with no help from the source tree: run it from a
        # namespace outside scripts/, under python -I (no script dir, cwd or PYTHONPATH on sys.path), cwd = namespace.
        import heat_guard
        marker = self.root / 'STOP-host';Path(heat_guard.heartbeat_path(marker)).touch();marker.touch()
        resources = dict(workers=1, nice=0, minimumAvailableGiB=0, maximumCpuBusyPercent=101, stableSeconds=0, ttsJobs=None,
                         ttsTerminal=[], stopMarker=str(self.root / 'isolated' / 'STOP'), hostStopMarker=str(marker))
        request = self.request('isolated', resources=resources);csr.prepare(request);ns = request.parent
        self.assertFalse(str(ns.resolve()).startswith(str(Path(csr.__file__).resolve().parent)))
        probe = ("import importlib.util,json,sys;from pathlib import Path;p=Path('cohort_replay.py').resolve();"
                 "s=importlib.util.spec_from_file_location('cr',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
                 "print(m.host_stop_reason(json.loads(Path(sys.argv[1]).read_text())['resources']))")
        r = subprocess.run([sys.executable, '-I', '-c', probe, str(ns / 'preregistration.json')], cwd=ns, capture_output=True, text=True, timeout=60)
        self.assertNotIn('ImportError', r.stderr, r.stderr[-800:]);self.assertNotIn('ModuleNotFoundError', r.stderr, r.stderr[-800:])
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        self.assertEqual((r.returncode, r.stdout.strip()), (0, 'STOP_MARKER'))

    def test_a_failed_game_is_retained_and_the_stage_does_not_pass(self):
        os.environ['FAKE_FAIL'] = 'g-3'
        out, code = self.replay('ns')
        self.assertEqual(code, 3)
        closure = json.loads((out / 'closure.json').read_bytes())
        self.assertEqual((closure['pass_'], closure['exact']), (False, 3))
        self.assertEqual(closure['retainedFailures'], [dict(block=0, id='g-3', verdict='FAILED_RETAINED')])

    def test_bound_sources_runtime_selection_and_worker_bounds(self):
        bound = {n: sha(self.stage / n) for n in csr.JOURNALS} | {f'g-0/{n}': sha(self.stage / 'g-0' / n) for n in csr.ORIGINALS}
        csr.prepare(self.request('ok', selectedIds=['g-0'], sourceFiles=bound))
        (self.stage / 'g-0' / 'replay.log').write_text('tampered')
        with self.assertRaisesRegex(ValueError, 'bound hash'):csr.prepare(self.request('tampered', selectedIds=['g-0'], sourceFiles=bound))
        with self.assertRaisesRegex(ValueError, 'not completed'):csr.prepare(self.request('failed', selectedIds=['g-2']))
        with self.assertRaisesRegex(ValueError, 'start order'):csr.prepare(self.request('order', selectedIds=['g-1', 'g-0']))
        for workers in (0, 5):   # a replay host runs 1-4 verifiers; more would outrun its heat and memory gates
            with self.assertRaisesRegex(ValueError, '1 to 4 battles'):
                csr.prepare(self.request(f'w{workers}', resources=dict(workers=workers, nice=0, minimumAvailableGiB=0, maximumCpuBusyPercent=101,
                                                                       stableSeconds=0, ttsJobs=None, ttsTerminal=[], stopMarker='STOP')))
        reg = json.loads((Path(csr.prepare(self.request('four', selectedIds=['g-0'], resources=dict(workers=4, nice=0, minimumAvailableGiB=0, maximumCpuBusyPercent=101,
                                                   stableSeconds=0, ttsJobs=None, ttsTerminal=[], stopMarker='STOP')))['namespace']) / 'preregistration.json').read_bytes())
        self.assertEqual(reg['resources']['workers'], 4)   # the sealed registration carries the worker count cohort_replay runs with
        with self.assertRaisesRegex(FileExistsError, 'preregistration'):csr.prepare(self.root / 'ok' / 'request.json')
        out, code = self.replay('runtime', runtimeFiles={'engine.js': '0' * 64})
        self.assertNotEqual(code, 0);self.assertFalse((out / 'ledger.jsonl').exists())   # runtime drift: no game starts

    def parity(self, collector_out):
        reference_out, _ = self.replay('reference')
        reference = csr.extract(reference_out / 'preregistration.json', 0, self.root / f'reference-{collector_out.name}.json')
        return csr.compare(self.root / f'reference-{collector_out.name}.json', collector_out, self.root / f'parity-{collector_out.name}.json'), reference

    def test_parity_passes_only_on_identical_games_and_verdicts(self):
        collector, _ = self.replay('collector')
        result, reference = self.parity(collector)
        self.assertTrue(result['pass'], result);self.assertEqual(result['games'], 4)
        self.assertEqual(result['referenceVerdicts'], {'EXACT': 4});self.assertEqual(result['collectorVerdicts'], {'EXACT': 4})

    def test_reference_producer_is_found_through_the_registration_bindings(self):
        # The reference host seals its execution registration one folder below its frozen producer.
        reference_out, _ = self.replay('reference');execution = reference_out / 'execution';execution.mkdir()
        for name in ('preregistration.json', 'ledger.jsonl'):(execution / name).write_bytes((reference_out / name).read_bytes())
        result = csr.extract(execution / 'preregistration.json', 0, self.root / 'reference.json')
        self.assertEqual((len(result['verdicts']), result['missing']), (4, []))
        (reference_out / 'cohort_replay.py').write_text('# drifted\n')
        with self.assertRaisesRegex(ValueError, 'No bound producer'):csr.extract(execution / 'preregistration.json', 0, self.root / 'again.json')

    def test_parity_fails_on_a_different_verdict(self):
        os.environ['FAKE_FAIL'] = 'g-1';collector, _ = self.replay('collector');os.environ.pop('FAKE_FAIL')
        result, _ = self.parity(collector)
        self.assertFalse(result['pass']);self.assertFalse(result['checks']['identicalVerdicts'])
        self.assertIn(dict(id='g-1', field='verdict', reference='EXACT', collector='FAILED_RETAINED'), result['mismatches'])

    def test_parity_fails_on_different_receipt_bytes_with_the_same_verdict(self):
        os.environ['FAKE_CHOICES'] = 'g-4';collector, _ = self.replay('collector');os.environ.pop('FAKE_CHOICES')
        result, _ = self.parity(collector)
        self.assertFalse(result['pass']);self.assertEqual({m['field'] for m in result['mismatches']}, {'receiptSha256', 'choices'})

    def test_parity_fails_on_a_different_game_set(self):
        collector, _ = self.replay('collector', selectedIds=['g-0', 'g-1', 'g-3'])
        result, _ = self.parity(collector)
        self.assertFalse(result['pass']);self.assertEqual(result['missingOnCollector'], ['g-4'])

    def test_parity_fails_while_the_reference_block_is_incomplete(self):
        collector, _ = self.replay('collector')
        reference_out = self.request('reference').parent;csr.prepare(reference_out / 'request.json')
        (reference_out / 'ledger.jsonl').write_text('')   # sealed, nothing replayed yet
        csr.extract(reference_out / 'preregistration.json', 0, self.root / 'reference.json')
        result = csr.compare(self.root / 'reference.json', collector, self.root / 'parity.json')
        self.assertFalse(result['pass']);self.assertFalse(result['checks']['referenceComplete'])


if __name__ == '__main__':unittest.main()
