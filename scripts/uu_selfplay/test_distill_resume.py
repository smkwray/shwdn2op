"""No-retry partition, dead-process reconciliation and natural in-flight drain."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import distill_resume as d
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'uu_eval'))
import attempt
import ensemble_v2b as adapter


class ResumeTests(unittest.TestCase):
    def test_partition_preserves_started_unit_and_exact_schedule(self):
        cfg = {'units': [{'unit': 'u005', 'games': 2}, {'unit': 'u006', 'games': 2}], 'other': 'unchanged'}
        rows = {'u005': [{'id': 'a'}, {'id': 'b'}], 'u006': [{'id': 'c'}, {'id': 'd'}]}
        frozen = copy.deepcopy(cfg)
        result, additions = d.split_pending(cfg, rows, {'u005': {'phase': 'FAILED_RETAINED'}}, {'a'})
        self.assertEqual(cfg, frozen)
        self.assertEqual(result['units'][0], cfg['units'][0])
        self.assertEqual(additions, {'u006-g000': [{'id': 'c'}], 'u006-g001': [{'id': 'd'}]})
        self.assertEqual(result['other'], 'unchanged')
        with self.assertRaisesRegex(ValueError, 'already started'):
            d.split_pending(cfg, rows, {'u005': {'phase': 'FAILED_RETAINED'}}, {'c'})

    def test_external_stop_preserves_receipt_and_never_touches_games(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            run = out / 'screen/run'
            (run / 'units/u005/worker-0').mkdir(parents=True)
            d.dump(run / 'config.json', {'units': [{'unit': 'u005', 'games': 32}]})
            d.dump(run / 'units/u005.json', {'phase': 'RUNNING', 'unit': 'u005', 'games': 32})
            games = run / 'units/u005/worker-0/games.jsonl'
            games.write_text('retained opaque games\n')
            receipt = out / 'guard.json'
            d.dump(receipt, {'status': 'YIELDED', 'reasons': ['host_cpu_above_85percent'], 'returncode': 0,
                            'capturedProcesses': {'12345': 1.0}})
            before = games.read_bytes()
            with patch.object(d, 'live_owned', return_value=[]), patch.object(attempt, 'monitor', return_value={'missing': 25}):
                alarm = d.external_alarm(run, receipt, attempt)
            self.assertEqual(games.read_bytes(), before)
            self.assertEqual(json.loads((run / 'units/u005.json').read_bytes())['phase'], 'FAILED_RETAINED')
            self.assertEqual(json.loads((run / 'status.json').read_bytes())['phase'], 'PAUSED_ALARM')
            self.assertEqual(json.loads(alarm.read_bytes())['atPause']['missing'], 25)
            self.assertEqual(len(list((out / 'recovery/prior-status').glob('*.json'))), 1)

    def prepared(self, temp, authorization=None):
        """prepare() over a stopped screen: u010 complete, u011 and u012 interrupted mid-run, u013 untouched."""
        root = Path(temp)
        out = root / 'tmp/screen-out'
        run = out / 'screen/run'
        units = [{'unit': 'u010', 'games': 3}, {'unit': 'u011', 'games': 2}, {'unit': 'u012', 'games': 2},
                 {'unit': 'u013', 'games': 2}]
        slots = {u['unit']: [{'id': f"{u['unit']}-{i}"} for i in range(u['games'])] for u in units}
        for folder in (run / 'unit-slots', run / 'units', out / 'recovery'):
            folder.mkdir(parents=True)
        d.dump(run / 'config.json', {'units': units, 'resources': {'ttsJobs': 1}})
        d.dump(run / 'status.json', {'phase': 'RUNNING'})
        d.dump(run / 'slots.json', [r for u in units for r in slots[u['unit']]])
        for name, rows in slots.items():
            d.dump(run / 'unit-slots' / f'{name}.json', rows)
        d.dump(run / 'units/u010.json', {'phase': 'COMPLETE'})
        for name, started, recorded in (('u011', ['u011-0', 'u011-1'], ['u011-0']), ('u012', ['u012-0'], [])):
            d.dump(run / f'units/{name}.json', {'phase': 'RUNNING'})
            worker = run / 'units' / name / 'worker-0'
            worker.mkdir(parents=True)
            (worker / 'games-started.jsonl').write_text(''.join(json.dumps({'id': i}) + '\n' for i in started))
            (worker / 'games.jsonl').write_text(''.join(json.dumps({'id': i}) + '\n' for i in recorded))
        receipt = out / 'stop.json'
        d.dump(receipt, {'status': 'FAILED', 'reasons': ['memory_below_40GiB'], 'returncode': -9,
                         'capturedProcesses': {'4242': 1.0}})
        files = {}
        for name in ('scripts/uu_selfplay/distill_resume.py', 'scripts/uu_selfplay/test_distill_resume.py',
                     'scripts/uu_selfplay/ensemble_v2b.py', 'scripts/uu_selfplay/ensemble_v2.py', 'scripts/uu_eval/attempt.py'):
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(name)
            files[name] = d.sha(root / name)
        d.dump(out / 'recovery/producer-commit.json', {'commit': 'c0ffee', 'files': files})
        d.dump(out / 'prereg.json', {})
        d.dump(out / 'screen/prereg.json', {'run': {}, 'binds': []})
        with patch.object(d, 'load_plan', return_value=({'drainBy': '2099-01-01T00:00:00-05:00'}, None, None)), \
             patch.object(d, 'live_owned', return_value=[]), patch.object(attempt, 'integrity', return_value=[]), \
             patch.object(attempt, 'monitor', return_value={'missing': 4}):
            amendment = d.prepare(out, root, receipt, 'c0ffee', **({'authorization': authorization} if authorization else {}))
        fix = json.loads(next((run / 'fixes').glob('fix-*.json')).read_bytes())
        return amendment, fix

    def test_recovery_receipt_reflects_the_supplied_run_and_stop(self):
        # The amendment is the evidence a resumed screen is judged by: its interrupted units, counts and stop cause
        # must be this run's, and it may name an authorization only when one was supplied.
        with tempfile.TemporaryDirectory() as temp:
            amendment, fix = self.prepared(temp)
        self.assertEqual(amendment['stopCause'], {'status': 'FAILED', 'reasons': ['memory_below_40GiB'], 'returncode': -9})
        self.assertEqual(amendment['interruptedUnits'], [
            {'unit': 'u011', 'planned': 2, 'started': 2, 'recorded': 1, 'unstarted': 0},
            {'unit': 'u012', 'planned': 2, 'started': 1, 'recorded': 0, 'unstarted': 1}])
        self.assertEqual((amendment['repartitionedUnits'], amendment['newSingleGameUnits']), (['u013'], 2))
        self.assertNotIn('authorization', amendment)
        self.assertIn('memory_below_40GiB', fix['cause'])
        self.assertIn('u011, u012', fix['cause'])
        text = json.dumps([amendment, fix]).lower()
        for claim in ('approved', 'lead', 'owner', 'u005', 'u006', 'cpu >85%'):
            self.assertNotIn(claim, text)
        with tempfile.TemporaryDirectory() as temp:
            amendment, _ = self.prepared(temp, 'Recovery go-ahead recorded in change 42')
        self.assertEqual(amendment['authorization'], 'Recovery go-ahead recorded in change 42')

    def test_live_descendants_forbid_reconciliation(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / 'proof.json'
            d.dump(p, {'capturedProcesses': {'10': 1.0}})
            with patch.object(d, 'live_owned', return_value=[object()]), self.assertRaisesRegex(RuntimeError, 'still alive'):
                d.external_alarm(Path(temp), p, attempt)

    def test_cpu_admission_is_only_before_game_not_in_flight(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            (run / 'units').mkdir()
            proc = MagicMock()
            proc.poll.side_effect = [None, 0]
            proc.returncode = 0
            cfg = {'nativeRoot': str(run), 'environment': {}}
            resources = {'noNewStartsAfter': '2099-01-01T00:00:00-05:00', 'stopBelowAvailableGiB': 40}
            with patch.object(adapter, 'admission', side_effect=[{'allowed': False}, {'allowed': True}]) as gate, \
                 patch.object(adapter.time, 'sleep'), patch.object(adapter.subprocess, 'Popen', return_value=proc), \
                 patch.object(attempt, 'unit_command', return_value=['fixture']), \
                 patch.object(attempt, 'available_gib', return_value=80), patch.object(adapter.v2, 'stop_group') as stop:
                result = adapter.dispatch_unit(run, cfg, {'unit': 'u006-g000', 'games': 1}, 0,
                                               MagicMock(is_set=lambda: False), resources)
            self.assertEqual(gate.call_count, 2)
            self.assertEqual(result['phase'], 'COMPLETE')
            stop.assert_not_called()


if __name__ == '__main__':
    unittest.main()
