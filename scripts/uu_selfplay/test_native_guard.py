"""A collector host's native job must stop when the heat watcher can no longer reach the host.

The HOLD marker travels over ssh, so a lost network would leave a hot host running. The guard therefore also needs a
fresh watcher heartbeat, aged by the host's own clock (file mtime), both to admit a job and to keep it running.
These run the guard as the production entry point does (a subprocess on a job file) with a real child process.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import heat_guard

HERE = Path(__file__).resolve().parent
GUARD = os.environ.get('NATIVE_GUARD', str(HERE / 'native_guard.py'))


class Guard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.marker = self.dir / 'STOP-host'
        self.beat = Path(heat_guard.heartbeat_path(self.marker))

    def tearDown(self):
        self.tmp.cleanup()

    def run_guard(self, seconds, trip=None, after=1.5, argv=None, **extra):
        job = dict(receipt=str(self.dir / 'receipt.json'), kit=str(HERE), cwd=str(self.dir), env={}, log=str(self.dir / 'job.log'),
                   argv=argv or [sys.executable, '-c', f'import time; time.sleep({seconds})'], stopMarker=str(self.marker),
                   maximumSeconds=120, hashes={}, startAvailableGiB=0, stopAvailableGiB=0) | extra
        (self.dir / 'job.json').write_text(json.dumps(job))
        timer = threading.Timer(after, trip) if trip else None
        if timer:
            timer.start()
        began = time.monotonic()
        r = subprocess.run([sys.executable, GUARD, '--job', str(self.dir / 'job.json')], capture_output=True, text=True, timeout=90,
                           env=getattr(self, 'session', None), preexec_fn=getattr(self, 'preexec', None))
        if timer:
            timer.cancel()
        receipt = json.loads((self.dir / 'receipt.json').read_text())
        return r.returncode, receipt, time.monotonic() - began

    def fresh_beat(self, content='x'):
        self.beat.write_text(content)

    @unittest.skipIf(os.name == 'nt', 'POSIX nice levels (Windows uses the idle priority class)')
    def test_guard_started_at_the_lowest_priority_still_runs_the_job(self):
        # Why: a launcher may already sit at the lowest priority (zsh's BG_NICE puts a `nice -n 19 ... &` job at 20 on macOS);
        # the guard must only ever lower priority, or it dies before writing a receipt and the stage never runs.
        self.fresh_beat();self.preexec = lambda: os.setpriority(os.PRIO_PROCESS, 0, 20)
        code, receipt, _ = self.run_guard(0.2)
        self.assertEqual((code, receipt['phase']), (0, 'COMPLETED'), receipt)

    def test_stale_heartbeat_stops_a_running_job(self):
        self.fresh_beat()
        old = time.time() - heat_guard.HEARTBEAT_MAX_AGE_S - 30
        code, receipt, elapsed = self.run_guard(60, trip=lambda: os.utime(self.beat, (old, old)))
        self.assertEqual((code, receipt['phase']), (75, 'HEAT_HEARTBEAT'))
        self.assertTrue(receipt['heatStop'].startswith('HEARTBEAT_STALE'))
        self.assertLess(elapsed, 15)                        # the child would have slept 60 s
        self.assertEqual(receipt['ownedProcessesAfter'], 0)

    def test_missing_heartbeat_blocks_admission(self):
        code, receipt, _ = self.run_guard(60)
        self.assertEqual((code, receipt['phase'], receipt['heatStop']), (75, 'HEAT_HEARTBEAT_UNSTARTED', 'HEARTBEAT_MISSING'))
        self.assertNotIn('child', receipt)
        self.assertFalse((self.dir / 'job.log').exists())   # nothing was started

    def test_timestamp_inside_the_file_is_ignored(self):
        # A fresh-looking time written inside a stale file does not admit; an ancient one inside a fresh file does.
        self.fresh_beat(time.strftime('%Y-%m-%dT%H:%M:%S'))
        old = time.time() - 600
        os.utime(self.beat, (old, old))
        code, receipt, _ = self.run_guard(0.2)
        self.assertEqual((code, receipt['phase']), (75, 'HEAT_HEARTBEAT_UNSTARTED'))
        (self.dir / 'receipt.json').unlink()
        self.fresh_beat('2000-01-01T00:00:00+00:00')
        code, receipt, _ = self.run_guard(0.2)
        self.assertEqual((code, receipt['phase']), (0, 'COMPLETED'))

    def test_hold_marker_still_stops_a_running_job(self):
        self.fresh_beat()
        code, receipt, elapsed = self.run_guard(60, trip=self.marker.touch)
        self.assertEqual((code, receipt['phase']), (75, 'STOP_MARKER'))
        self.assertLess(elapsed, 15)

    def test_collector_process_env_carries_no_session_secret(self):
        # Collector jobs once inherited the whole ssh session; in collector mode only OS basics and the recorded stage
        # variables reach the job, so a secret in the launching session never does.
        import collector_env
        self.fresh_beat()
        stage = {k: f'v-{k}' for k in collector_env.STAGE_VARS} | {'PATH': os.environ['PATH']}
        self.session = dict(os.environ, MY_API_KEY='not-for-the-collector', USERNAME='someone')
        dump = [sys.executable, '-c', 'import json,os;print(json.dumps(sorted(os.environ)))']
        code, receipt, _ = self.run_guard(0, argv=dump, env=stage, processEnv='collector')
        self.assertEqual((code, receipt['phase']), (0, 'COMPLETED'))
        names = set(json.loads((self.dir / 'job.log').read_text().strip().splitlines()[-1]))
        self.assertNotIn('MY_API_KEY', names)
        self.assertLessEqual(set(collector_env.STAGE_VARS), names)
        self.assertIn('USERNAME', names)

    def test_unknown_process_env_mode_starts_nothing(self):
        self.fresh_beat()
        code, receipt, _ = self.run_guard(1, processEnv='everything')
        self.assertEqual((code, receipt['phase']), (1, 'GUARD_ERROR_RETAINED'))
        self.assertFalse((self.dir / 'job.log').exists())


if __name__ == '__main__':
    unittest.main()
