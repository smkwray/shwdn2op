"""A stopped unit must stop its whole workload, not just its supervisor.

Why it matters: the collector runs a model server and Node simulator children, and Node starts detached clients in
their own process groups. Signalling only the supervisor leaves them running: they keep the memory the stop was meant
to free and keep writing records after the unit is marked finished. These tests start real processes (no data, no
simulator): a supervisor that writes records, an unresponsive same-group child (ignores SIGTERM), and a detached
grandchild in its own session, plus an unrelated sentinel that must survive.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attempt  # noqa: E402

WORKLOAD = r'''
import json, os, signal, subprocess, sys, time
out = sys.argv[1]
stubborn = subprocess.Popen([sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)'])
detached = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'], start_new_session=True)
with open(out + '/pids.json', 'w') as f: json.dump(dict(stubborn=stubborn.pid, detached=detached.pid), f)
signal.signal(signal.SIGTERM, signal.SIG_DFL)
with open(out + '/records.jsonl', 'a') as f:
    while True:
        f.write('{}\n'); f.flush(); time.sleep(0.05)
'''


class Cleanup(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name) / 'run'; (self.run / 'units').mkdir(parents=True)
        (self.run / 'unit-slots').mkdir();attempt.dump(self.run / 'unit-slots/u000.json', [])
        self.cfg = dict(nativeRoot=self.temp.name, environment={}, resources=dict(stopBelowAvailableGiB=8, stopGraceSeconds=2, pollSeconds=0.2),
                        paths=dict(unitSlots=str(self.run / 'unit-slots')), unitSlots=dict(u000=attempt.sha(self.run / 'unit-slots/u000.json')))
        self.sentinel = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'], start_new_session=True)
        self.addCleanup(self.sentinel.kill)
        self.memory = 100.0
        self.patches = [mock.patch.object(attempt, 'unit_command', lambda cfg, unit, out: (Path(out).mkdir(parents=True), [sys.executable, '-c', WORKLOAD, str(out)])[1]),
                        mock.patch.object(attempt, 'admission_floor', lambda cfg: 0),
                        mock.patch.object(attempt, 'broker_busy', lambda resources: []),
                        mock.patch.object(attempt, 'exclusive_jobs', lambda resources: []),
                        mock.patch.object(attempt, 'available_gib', lambda: self.memory)]
        for p in self.patches:p.start();self.addCleanup(p.stop)

    def owned(self):
        out = self.run / 'units/u000'
        for _ in range(200):
            if (out / 'pids.json').exists():return json.loads((out / 'pids.json').read_text())
            time.sleep(0.05)
        self.fail('workload never started')

    def stop_after_start(self, trigger):
        def go():
            self.pids = self.owned();trigger()
        t = threading.Thread(target=go);t.start();return t

    def check_stopped(self, result, thread):
        thread.join()
        record = json.loads((self.run / 'units/u000.json').read_bytes())
        self.assertEqual(record['phase'], 'FAILED_RETAINED')
        self.assertNotIn('ownedSurvivors', record)
        for name, pid in self.pids.items():
            self.assertFalse(psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE, f'{name} still running')
        self.assertIsNone(self.sentinel.poll(), 'an unrelated process was killed')
        records = self.run / 'units/u000/records.jsonl';size = records.stat().st_size;time.sleep(0.5)
        self.assertEqual(records.stat().st_size, size, 'records still being written after the unit was marked finished')

    def test_a_stop_marker_ends_the_whole_workload_and_nothing_else(self):
        t = self.stop_after_start(lambda: (self.run / 'STOP').write_text(''))
        self.check_stopped(attempt.run_unit(self.run, self.cfg, dict(unit='u000', games=1), 0, threading.Event()), t)

    def test_low_memory_ends_the_whole_workload_and_nothing_else(self):
        t = self.stop_after_start(lambda: setattr(self, 'memory', 1.0))
        self.check_stopped(attempt.run_unit(self.run, self.cfg, dict(unit='u000', games=1), 0, threading.Event()), t)

    def test_survivors_are_named_and_fail_the_lane(self):
        # A process that cannot be stopped must not be reported as a clean stop.
        with mock.patch.object(attempt, 'stop_owned', lambda proc, grace: (os.killpg(proc.pid, signal.SIGKILL), proc.wait(), [4242])[2]):
            t = self.stop_after_start(lambda: (self.run / 'STOP').write_text(''))
            with self.assertRaisesRegex(RuntimeError, 'survived the stop'):
                attempt.run_unit(self.run, self.cfg, dict(unit='u000', games=1), 0, threading.Event())
            t.join()
        self.assertEqual(json.loads((self.run / 'units/u000.json').read_bytes())['ownedSurvivors'], [4242])
        for pid in self.pids.values():
            try:os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:pass


if __name__ == '__main__':
    unittest.main(verbosity=2)
