"""Admission, preserved exposure, and controller failure-path tests."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import ensemble_v2b as b


class ScreenTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        self.run = self.out / 'run'
        (self.run / 'units').mkdir(parents=True)
        self.unit = dict(unit='u000', games=1)
        self.cfg = dict(nativeRoot=str(self.out), environment={}, units=[self.unit])
        self.resources = dict(minimumAvailableGiB=40, maximumCpuBusyPercent=85, stopBelowAvailableGiB=12,
                              ttsJobs='none', noNewStartsAfter='2099-01-01T00:00:00-05:00')
        self.stop = threading.Event()

    def dispatch(self):
        return b.dispatch_unit(self.run, self.cfg, self.unit, 0, self.stop, self.resources)

    def old_schedule(self):
        rows = [dict(id='old', slot=0, arm='B1'), dict(id='new', slot=1, arm='B1'),
                dict(id='missing', slot=2, arm='B1')]
        b.save(self.run / 'slots.json', rows)
        b.save(self.run / 'config.json', self.cfg)
        b.save(self.run / 'terminal-receipt.json', dict(configSha256=b.sha(self.run / 'config.json'),
            integrityProblems=[], rows=[dict(id=r['id'], state=s) for r, s in zip(rows,
                ['TERMINAL', 'UNSTARTED', 'STARTED_NO_RECORD'])]))
        return rows

    def test_only_unstarted_selected(self):
        self.old_schedule()
        self.assertEqual([r['id'] for r in b.unstarted(self.run)[0]], ['new'])

    def test_unstarted_with_raw_start_refused(self):
        self.old_schedule()
        p = self.run / 'units/u000/worker-0'
        p.mkdir(parents=True)
        (p / 'games-started.jsonl').write_text(json.dumps(dict(id='new')) + '\n')
        with self.assertRaisesRegex(ValueError, 'raw start'):
            b.unstarted(self.run)

    def test_unknown_raw_record_refused(self):
        self.old_schedule()
        p = self.run / 'units/u000/worker-0'
        p.mkdir(parents=True)
        (p / 'games.jsonl').write_text(json.dumps(dict(id='unknown')) + '\n')
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            b.unstarted(self.run)

    def test_deadline_does_not_launch(self):
        self.resources['noNewStartsAfter'] = '2000-01-01T00:00:00-05:00'
        with patch.object(b.subprocess, 'Popen') as spawn:
            self.assertIsNone(self.dispatch())
        spawn.assert_not_called()
        self.assertTrue(self.stop.is_set())
        self.assertEqual(b.load(self.run / 'units/u000.json')['phase'], 'UNSTARTED_STOPPED')

    def test_existing_unit_never_restarted(self):
        (self.run / 'units/u000').mkdir()
        with self.assertRaisesRegex(RuntimeError, 'never rerun'):
            self.dispatch()

    def test_normal_pressure_waits_before_start_only(self):
        proc = Mock(returncode=0)
        proc.poll.side_effect = [None, 0]
        with patch.object(b, 'admission', side_effect=[dict(allowed=False), dict(allowed=True)]) as gate, \
             patch.object(b.time, 'sleep'), patch.object(b.attempt, 'unit_command', return_value=['fake']), \
             patch.object(b.subprocess, 'Popen', return_value=proc) as spawn, \
             patch.object(b.attempt, 'available_gib', return_value=30), patch.object(b.v2, 'stop_group') as kill:
            result = self.dispatch()
        self.assertEqual(result['phase'], 'COMPLETE')
        self.assertEqual(gate.call_count, 2)
        spawn.assert_called_once()
        kill.assert_not_called()

    def test_emergency_retained_with_receipt(self):
        proc = Mock(returncode=-15, pid=1234)
        proc.poll.return_value = None
        with patch.object(b, 'admission', return_value=dict(allowed=True)), patch.object(b.time, 'sleep'), \
             patch.object(b.attempt, 'unit_command', return_value=['fake']), \
             patch.object(b.subprocess, 'Popen', return_value=proc), \
             patch.object(b.attempt, 'available_gib', return_value=11.9), patch.object(b.v2, 'stop_group') as kill:
            result = self.dispatch()
        kill.assert_called_once_with(proc)
        self.assertEqual(result['phase'], 'FAILED_RETAINED')
        self.assertEqual(b.load(self.run / 'units/u000-emergency.json')['thresholdGiB'], 12)
        with self.assertRaisesRegex(RuntimeError, 'never rerun'):
            self.dispatch()

    def test_controller_pauses_after_retained_failure(self):
        cfg = self.cfg | dict(mode='qualification', ledger=None, lanes=1, resources=self.resources,
                             units=[self.unit, dict(unit='u001', games=1)])
        b.save(self.run / 'config.json', cfg)
        monitor = dict(overThreshold=True, missing=1, scheduledToDate=1)
        with patch.object(b.attempt, 'require_cpu_only'), patch.object(b.attempt, 'integrity', return_value=[]), \
             patch.object(b.attempt, 'monitor', return_value=monitor), \
             patch.object(b.attempt, 'run_unit', return_value=dict(phase='FAILED_RETAINED')) as dispatch:
            code = b.attempt.run(self.run)
        self.assertEqual(code, 3)
        dispatch.assert_called_once()
        self.assertEqual(b.load(self.run / 'status.json')['phase'], 'PAUSED_ALARM')
        self.assertEqual(len(list((self.run / 'alarms').glob('*.json'))), 1)

    def test_terminal_predecessor_with_live_process_waits(self):
        b.save(self.run / 'config.json', {})
        b.save(self.run / 'terminal-receipt.json', dict(integrityProblems=[], configSha256=b.sha(self.run / 'config.json')))
        b.save(self.run / 'status.json', dict(phase='TERMINAL', terminalReceiptSha256=b.sha(self.run / 'terminal-receipt.json')))
        queue = dict(screen=str(self.run), processMarkers=['student'])
        with patch.object(b, 'active_processes', return_value=[123]):
            self.assertFalse(b.predecessor_ready(queue)[0])
        with patch.object(b, 'active_processes', return_value=[]):
            self.assertTrue(b.predecessor_ready(queue)[0])

    def test_combined_preserves_old_and_missing(self):
        old = {(0, 'B1'): ('a', 1), (1, 'B1'): ('a', None), (2, 'B1'): ('b', None)}
        new = {(1, 'B1'): ('a', .5)}
        with patch.object(b.v2, 'results', side_effect=[old, new]), \
             patch.object(b, 'unstarted', return_value=([dict(slot=1, arm='B1')], [])):
            merged = b.combined(self.out, self.run)
        self.assertEqual(merged[(0, 'B1')], old[(0, 'B1')])
        self.assertEqual(merged[(2, 'B1')], old[(2, 'B1')])
        self.assertEqual(merged[(1, 'B1')], new[(1, 'B1')])

    def test_combined_rejects_overwriting_terminal(self):
        with patch.object(b.v2, 'results', side_effect=[{(0, 'B1'): ('a', 1)}, {(0, 'B1'): ('a', 0)}]), \
             patch.object(b, 'unstarted', return_value=([dict(slot=0, arm='B1')], [])):
            with self.assertRaisesRegex(ValueError, 'replace an old outcome'):
                b.combined(self.out, self.run)

    def test_no_interim_score(self):
        with self.assertRaisesRegex(RuntimeError, 'No interim'):
            b.score(self.out)


if __name__ == '__main__':
    unittest.main()
