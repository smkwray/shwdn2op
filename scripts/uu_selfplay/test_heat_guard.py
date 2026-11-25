"""Heat guard: our load must keep a collector host off its throttle point.

A host can cut its own power after minutes with the CPU pinned at its firmware throttle point
(Tctl ~85 C), and the firmware's own regulation does not prevent it. So our stages must never sit
there. At the 85 C limit no new stage is admitted while the last five minutes touched it, and a
running stage is stopped once the CPU holds it for a minute; one 92 C sample or a silent recorder also stops it. Each test pins
one edge so that deleting, loosening or tightening a rule fails here. The watcher is driven
through main() with a fake ssh and a fake clock: these are the production read, HOLD and
stop-marker code paths.
"""
import datetime as dt
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from zoneinfo import ZoneInfo

import heat_guard as hg

TZ = 'America/New_York'
T0 = dt.datetime(2026, 1, 15, 12, 0, tzinfo=ZoneInfo(TZ))
HEADER = 'time,ac,cpu_pct,cpu_c,fan1_rpm,fan2_rpm'
MARKER = 'C:/work/tmp/STOP-host'


def series(*segments, start=T0, step=15):
    """[(seconds, celsius)] from (count, celsius) segments, one sample per `step` seconds."""
    out, t = [], 0
    for count, c in segments:
        for _ in range(count):
            out.append((t, c))
            t += step
    return out


def samples(points, start=T0):
    return [hg.Sample(start + dt.timedelta(seconds=s), float(c), dict(cpu_c=float(c))) for s, c in points]


def at(seconds, start=T0):
    return start + dt.timedelta(seconds=seconds)


def ev(points, now_s, started_s=-3600, hold_since_s=None):
    return hg.evaluate(samples(points), at(now_s), at(started_s), None if hold_since_s is None else at(hold_since_s))


class Rules(unittest.TestCase):
    def test_limits(self):
        self.assertEqual((hg.WARM_C, hg.WARM_S, hg.SUSTAIN_C, hg.SUSTAIN_S, hg.PEAK_C), (85.0, 300.0, 85.0, 60.0, 92.0))

    def test_pinned_at_throttle_point_holds_long_before_the_power_cut(self):
        # The cut came after ~6 min at 85 C. A stage pinned there must HOLD within the first minute.
        pinned = [(s, 85.0) for s in range(0, 361, 15)]
        held = [t for t in range(0, 361, 15) if ev([p for p in pinned if p[0] <= t], t)['status'] == 'HOLD']
        self.assertEqual(held[0], 60)
        self.assertLess(held[0], 360 / 4)

    def test_warm_blocks_admission_without_hold(self):
        r = ev([(0, 85.0)] + [(s, 70.0) for s in range(15, 300, 15)], 299)
        self.assertEqual((r['status'], r['rule']), ('WARM', 'warm'))
        r = ev([(0, 85.0)] + [(s, 70.0) for s in range(15, 301, 15)], 300)
        self.assertEqual(r['status'], 'OK')            # the 85 C sample is now 5 min old
        self.assertEqual(ev([(s, 84.9) for s in range(0, 601, 15)], 600)['status'], 'OK')

    def test_peak_edge(self):
        self.assertEqual(ev([(0, 60), (15, 91.9), (30, 60)], 30)['status'], 'WARM')
        r = ev([(0, 60), (15, 92.0), (30, 60)], 30)
        self.assertEqual((r['status'], r['rule'], r['peak']['cpu_c']), ('HOLD', 'peak', 92.0))
        self.assertEqual(r['peak']['time'], at(15).isoformat())

    def test_sustained_edge(self):
        hot = lambda end: [(s, 85.0) for s in range(0, 46, 15)] + [(end, 85.0)]
        self.assertEqual(ev(hot(59), 59)['status'], 'WARM')
        r = ev(hot(60), 60)
        self.assertEqual((r['status'], r['rule']), ('HOLD', 'sustained'))
        self.assertEqual(ev([(s, 84.9) for s in range(0, 601, 15)], 600)['status'], 'OK')

    def test_sustained_needs_consecutive_samples(self):
        # Two 45 s runs of 86 C split by one 84.9 C sample: 105 s hot in total, but never 60 s back to back.
        broken = [(s, 84.9 if s == 60 else 86.0) for s in range(0, 106, 15)]
        self.assertEqual(ev(broken, 105)['status'], 'WARM')
        self.assertEqual(ev([(s, 86.0) for s in range(0, 106, 15)], 105)['rule'], 'sustained')

    def test_stale_edge(self):
        self.assertEqual(ev([(0, 50)], 119)['status'], 'OK')
        r = ev([(0, 50)], 120)
        self.assertEqual((r['status'], r['rule']), ('HOLD', 'stale'))

    def test_no_samples_waits_then_holds_stale(self):
        self.assertEqual(ev([], 119, started_s=0)['status'], 'WAIT')
        self.assertEqual(ev([], 120, started_s=0)['rule'], 'stale')

    def test_hold_window_covers_time_since_last_poll(self):
        # A peak 400 s ago is outside the default 300 s window but inside one widened to the last poll.
        pts = [(0, 93.0)] + [(s, 50.0) for s in range(15, 401, 15)]
        self.assertEqual(ev(pts, 400)['status'], 'OK')
        self.assertEqual(ev(pts, 400, hold_since_s=-10)['rule'], 'peak')


class Parsing(unittest.TestCase):
    def test_columns_come_from_header_and_bad_rows_are_counted(self):
        text = '\n'.join(['#file flight-x.csv', 'time,cpu_c,ac', '#tail',
                          'time,cpu_c,ac',
                          f'{at(0).isoformat()},start,boot=x',
                          f'{at(15).isoformat()},61,1',
                          f'{at(30).isoformat()},,1',
                          f'{at(45).isoformat()},999,1',
                          f'{at(60).isoformat()},62',
                          '#marker False', f'#now {at(70).isoformat()}'])
        got, counts, files, now, marker = hg.parse_read(text)
        self.assertEqual([s.cpu_c for s in got], [61.0])
        self.assertEqual(counts, dict(valid=1, invalid=3, starts=1))
        self.assertEqual((files, now, marker), ({'flight-x.csv': 'present'}, at(70), False))

    def test_header_without_cpu_c_yields_no_samples(self):
        text = '#file f.csv\ntime,temp\n#tail\n' + f'{at(0).isoformat()},90\n#marker False\n#now {at(1).isoformat()}'
        got, _, files, _, _ = hg.parse_read(text)
        self.assertEqual((got, files), ([], {'f.csv': 'malformed-header'}))

    def test_missing_clock_line_is_an_error(self):
        with self.assertRaises(ValueError):
            hg.parse_read('#file f.csv\ntime,cpu_c\n#marker False\n')

    def test_rollover_names(self):
        late = dt.datetime(2026, 1, 16, 0, 10, tzinfo=ZoneInfo(TZ))
        self.assertEqual(hg.recorder_names(late, TZ), ['flight-20260115.csv', 'flight-20260116.csv'])
        self.assertEqual(hg.recorder_names(late.astimezone(dt.timezone.utc), TZ),
                         ['flight-20260115.csv', 'flight-20260116.csv'])
        self.assertEqual(hg.recorder_names(T0, TZ), ['flight-20260115.csv'])


class FakeHost:
    """A recorder host: rows land in per-local-date CSVs; ssh reads them and may write the marker."""

    def __init__(self, clock, points, start=T0, fail_reads=False, fail_writes=0, beat_file=None):
        self.clock, self.start = clock, start
        self.points, self.fail_reads, self.fail_writes = points, fail_reads, fail_writes
        self.marker = False
        self.reads, self.writes, self.beats = [], [], []
        self.beat_file = beat_file    # a real file standing in for the host's heartbeat (mtime = host clock)

    def now(self):
        return dt.datetime.fromtimestamp(self.clock.t, ZoneInfo(TZ))

    def files(self):
        out = {}
        for s, c in self.points:
            t = self.start + dt.timedelta(seconds=s)
            if t <= self.now():
                out.setdefault(f'flight-{t:%Y%m%d}.csv', [HEADER]).append(f'{t.isoformat()},1,10,{c},2600,3000')
        return out

    def __call__(self, argv, capture_output, text, timeout):
        assert argv[:5] == ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10'] and argv[5] == 'winbox'
        command = argv[6]
        if hg.heartbeat_path(MARKER) in command:
            if self.fail_reads:      # the host is unreachable: no heartbeat lands
                return subprocess.CompletedProcess(argv, 255, '', 'unreachable')
            self.beats.append(self.clock.t)
            if self.beat_file:
                Path(self.beat_file).touch();os.utime(self.beat_file, (self.clock.t, self.clock.t))
            return subprocess.CompletedProcess(argv, 0, 'BEAT\n', '')
        if 'Set-Content' in command:
            self.writes.append(command)
            assert MARKER in command
            if self.fail_writes:
                self.fail_writes -= 1
                return subprocess.CompletedProcess(argv, 255, '', 'unreachable')
            self.marker = True
            return subprocess.CompletedProcess(argv, 0, 'WROTE\n', '')
        assert 'Set-Content' not in command and 'New-Item' not in command and 'Remove-' not in command
        self.reads.append(command)
        if self.fail_reads:
            return subprocess.CompletedProcess(argv, 255, '', 'timeout')
        files, lines = self.files(), []
        for name in re.findall(r"'#file (flight-\d{8}\.csv)'", command):
            if name in files:
                lines += [f'#file {name}', files[name][0], '#tail'] + files[name][-hg.TAIL_LINES:]
            else:
                lines.append(f'#missing {name}')
        lines += [f'#marker {self.marker}', f'#now {self.now().isoformat()}']
        return subprocess.CompletedProcess(argv, 0, '\n'.join(lines) + '\n', '')


class Clock:
    def __init__(self, start):
        self.t = start.timestamp()

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


class Watcher(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def run_watch(self, points, polls, start_s=0, dry=False, **host):
        clock = Clock(at(start_s))
        fake = FakeHost(clock, points, **host)
        argv = ['watch', '--host', 'winbox', '--recorder-dir', 'C:/recorder', '--host-tz', TZ,
                '--stop-marker', MARKER, '--out-dir', str(self.dir), '--max-polls', str(polls)] + (['--dry-run'] if dry else [])
        code = hg.main(argv, run=fake, clock=clock, mono=clock, sleep=clock.sleep, log=io.StringIO())
        self.assertEqual(code, 0)
        rows = [json.loads(l) for l in (self.dir / hg.STATUS_FILE).read_text().splitlines()]
        return fake, rows, clock

    def hold(self):
        path = self.dir / hg.HOLD_FILE
        return json.loads(path.read_text()) if path.exists() else None

    def test_cool_host_is_admitted(self):
        fake, rows, clock = self.run_watch(series((40, 55.0)), polls=4, start_s=300)
        self.assertEqual([r['status'] for r in rows], ['OK'] * 4)
        self.assertEqual((fake.writes, self.hold()), ([], None))
        self.assertEqual(hg.admission(self.dir, now=clock.t)[0], True)
        self.assertEqual(hg.admission(self.dir, now=clock.t + hg.FRESH_S)[0], False)

    def test_peak_creates_marker_and_hold_file_once(self):
        pts = series((20, 60.0), (1, 92.2), (40, 50.0))
        fake, rows, _ = self.run_watch(pts, polls=30, start_s=240)
        self.assertEqual(len(fake.writes), 1)
        self.assertTrue(fake.marker)
        h = self.hold()
        self.assertEqual((h['rule'], h['peak']['cpu_c'], h['peak']['time']), ('peak', 92.2, at(300).isoformat()))
        self.assertIsNotNone(h['stopMarkerWrittenUtc'])
        self.assertIn(dict(time=at(300).isoformat(), ac='1', cpu_pct='10', cpu_c=92.2, fan1_rpm='2600', fan2_rpm='3000'), h['window'])
        # Latched: the host cools to 50 C, the watcher still reports HOLD and never clears it.
        self.assertEqual(rows[-1]['evaluated'], 'OK')
        self.assertEqual(rows[-1]['status'], 'HOLD')
        self.assertTrue(rows[-1]['stopMarkerPresent'])
        ok, reason = hg.admission(self.dir)
        self.assertEqual((ok, reason), (False, 'HOLD peak peak 92.2'))

    def test_sustained_holds_through_watcher(self):
        fake, rows, _ = self.run_watch(series((20, 60.0), (12, 85.5)), polls=12, start_s=300)
        self.assertEqual(self.hold()['rule'], 'sustained')
        self.assertEqual(len(fake.writes), 1)

    def test_warm_host_is_not_admitted_but_not_held(self):
        # 85.5 C for 15 s inside the last five minutes: below the 60 s HOLD line, but no new stage may
        # start; no marker is written.
        fake, rows, clock = self.run_watch(series((30, 80.0), (2, 85.5), (8, 80.0)), polls=3, start_s=555)
        self.assertEqual([r['status'] for r in rows], ['WARM'] * 3)
        self.assertEqual((fake.writes, self.hold()), ([], None))
        self.assertEqual(hg.admission(self.dir, now=clock.t), (False, 'WARM warm'))

    def test_unreadable_recorder_holds_after_two_minutes(self):
        fake, rows, _ = self.run_watch(series((40, 50.0)), polls=10, start_s=300, fail_reads=True)
        self.assertEqual([r['status'] for r in rows[:8]], ['WAIT'] * 8)
        self.assertEqual(rows[8]['status'], 'HOLD')
        self.assertEqual(self.hold()['rule'], 'stale')
        self.assertEqual(len(fake.writes), 1)

    def test_recorder_that_stops_writing_holds(self):
        # Rows stop at 300 s; the watcher keeps reading successfully and must still HOLD at 420 s.
        fake, rows, _ = self.run_watch(series((21, 50.0)), polls=10, start_s=300)
        self.assertEqual(self.hold()['rule'], 'stale')
        self.assertEqual(rows[7]['status'], 'OK')
        self.assertEqual(rows[8]['status'], 'HOLD')

    def test_failed_marker_write_is_retried_until_written(self):
        fake, rows, _ = self.run_watch(series((20, 60.0), (1, 95.0)), polls=4, start_s=300, fail_writes=2)
        h = self.hold()
        self.assertEqual([a['ok'] for a in h['stopMarkerAttempts']], [False, False, True])
        self.assertEqual(rows[1]['stopMarkerWrittenUtc'], None)
        self.assertIsNotNone(h['stopMarkerWrittenUtc'])

    def test_dry_run_never_writes(self):
        fake, rows, clock = self.run_watch(series((20, 60.0), (1, 95.0)), polls=3, start_s=300, dry=True)
        self.assertEqual(rows[-1]['evaluated'], 'HOLD')
        self.assertEqual((fake.writes, self.hold()), ([], None))
        self.assertFalse(hg.admission(self.dir, now=clock.t)[0])

    def test_rollover_reads_both_days(self):
        midnight = dt.datetime(2026, 1, 16, 0, 0, tzinfo=ZoneInfo(TZ))
        pts = [(s, 85.4) for s in range(-90, 46, 15)]   # one 85+ run, 135 s, split across two files
        clock = Clock(midnight + dt.timedelta(seconds=45))
        fake = FakeHost(clock, pts, start=midnight)
        self.assertEqual(sorted(fake.files()), ['flight-20260115.csv', 'flight-20260116.csv'])
        hg.main(['watch', '--host', 'winbox', '--recorder-dir', 'C:/recorder', '--host-tz', TZ, '--stop-marker', MARKER,
                 '--out-dir', str(self.dir), '--max-polls', '1'], run=fake, clock=clock, mono=clock, sleep=clock.sleep,
                log=io.StringIO())
        self.assertIn("'#file flight-20260115.csv'", fake.reads[0])
        self.assertIn("'#file flight-20260116.csv'", fake.reads[0])
        self.assertEqual(self.hold()['rule'], 'sustained')

    def test_peak_between_far_apart_polls_is_not_missed(self):
        # Polls 400 s apart (e.g. the watcher's machine slept): a peak at 320 s is older than the
        # 300 s default window at the 700 s poll, but newer than the previous poll, so it must HOLD.
        clock = Clock(at(300))
        fake = FakeHost(clock, series((21, 50.0), (1, 93.0), (40, 50.0)))
        hg.main(['watch', '--host', 'winbox', '--recorder-dir', 'C:/recorder', '--host-tz', TZ, '--stop-marker', MARKER,
                 '--out-dir', str(self.dir), '--max-polls', '2', '--interval', '400'],
                run=fake, clock=clock, mono=clock, sleep=clock.sleep, log=io.StringIO())
        self.assertEqual(self.hold()['rule'], 'peak')

    def test_marker_left_on_host_blocks_admission(self):
        clock = Clock(at(300))
        fake = FakeHost(clock, series((40, 50.0)))
        fake.marker = True
        hg.main(['watch', '--host', 'winbox', '--recorder-dir', 'C:/recorder', '--host-tz', TZ, '--stop-marker', MARKER,
                 '--out-dir', str(self.dir), '--max-polls', '1'], run=fake, clock=clock, mono=clock, sleep=clock.sleep)
        self.assertEqual(hg.admission(self.dir, now=clock.t), (False, 'STOP_MARKER_PRESENT True'))


class DeadMan(unittest.TestCase):
    """A HOLD's stop marker reaches the host over ssh. If the network drops while the host is hot, the marker
    never lands, so the host's job guard also stops on a heartbeat the watcher stops refreshing."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def watch(self, points, polls, start_s=300, **host):
        clock = Clock(at(start_s))
        fake = FakeHost(clock, points, **host)
        out = Path(tempfile.mkdtemp(dir=self.dir))   # one watcher run per output folder
        argv = ['watch', '--host', 'winbox', '--recorder-dir', 'C:/recorder', '--host-tz', TZ,
                '--stop-marker', MARKER, '--out-dir', str(out), '--max-polls', str(polls)]
        self.assertEqual(hg.main(argv, run=fake, clock=clock, mono=clock, sleep=clock.sleep, log=io.StringIO()), 0)
        rows = [json.loads(l) for l in (out / hg.STATUS_FILE).read_text().splitlines()]
        return fake, rows, clock

    def test_every_evaluated_poll_beats_including_warm(self):
        # WARM only blocks admission; a running battle must not be stopped by it, so WARM polls beat too.
        fake, rows, _ = self.watch(series((40, 55.0)), polls=4)
        self.assertEqual(len(fake.beats), 4)
        self.assertEqual([r['heartbeatWritten'] for r in rows], [True] * 4)
        fake, rows, _ = self.watch(series((30, 80.0), (2, 85.5), (8, 80.0)), polls=3, start_s=555)
        self.assertEqual([r['status'] for r in rows], ['WARM'] * 3)
        self.assertEqual(len(fake.beats), 3)

    def test_hold_and_unreadable_host_and_dry_run_never_beat(self):
        fake, rows, _ = self.watch(series((20, 60.0), (1, 95.0), (40, 50.0)), polls=6)
        held = [i for i, r in enumerate(rows) if r['status'] == 'HOLD']
        self.assertTrue(held)
        self.assertTrue(all(r['heartbeatWritten'] is None for r in rows[held[0]:]))
        fake, rows, _ = self.watch(series((40, 50.0)), polls=3, fail_reads=True)
        self.assertEqual(fake.beats, [])

    def test_lost_network_stops_the_host_job_within_the_limit(self):
        # The guard on the host sees only its own files: a marker and the heartbeat's age.
        marker = self.dir / 'STOP-host';beat = Path(hg.heartbeat_path(marker))
        fake, rows, clock = self.watch(series((60, 70.0)), polls=4, beat_file=beat)
        self.assertIsNone(hg.stop_reason(str(marker), now=clock.t))
        lost = clock.t                      # the network drops now: no marker, no heartbeat can arrive
        self.assertIsNone(hg.stop_reason(str(marker), now=lost + hg.HEARTBEAT_MAX_AGE_S - 20))
        self.assertTrue(hg.stop_reason(str(marker), now=lost + hg.HEARTBEAT_MAX_AGE_S + 1).startswith('HEARTBEAT_STALE'))

    def test_marker_wins_and_a_missing_heartbeat_stops(self):
        marker = self.dir / 'STOP-host'
        self.assertEqual(hg.stop_reason(str(marker)), 'HEARTBEAT_MISSING')
        Path(hg.heartbeat_path(marker)).touch()
        self.assertIsNone(hg.stop_reason(str(marker)))
        marker.touch()
        self.assertEqual(hg.stop_reason(str(marker)), 'STOP_MARKER')

    def test_unreadable_heartbeat_counts_as_stale(self):
        from unittest import mock
        marker = self.dir / 'STOP-host';Path(hg.heartbeat_path(marker)).touch()
        real = os.stat
        def denied(path, *a, **k):
            if str(path).endswith('.heartbeat'):raise PermissionError(13, 'denied')
            return real(path, *a, **k)
        with mock.patch.object(hg.os, 'stat', denied):
            self.assertEqual(hg.stop_reason(str(marker)), 'HEARTBEAT_UNREADABLE PermissionError')

    def test_one_definition_of_path_and_limit(self):
        self.assertEqual(hg.heartbeat_path('C:/x/STOP-host'), 'C:/x/STOP-host.heartbeat')
        self.assertEqual(hg.HEARTBEAT_MAX_AGE_S, 90.0)
        self.assertIn(hg.heartbeat_path(MARKER), hg.heartbeat_command(MARKER, 'x'))


class Status(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def probe(self, now):
        out = io.StringIO()
        code = hg.main(['status', '--out-dir', str(self.dir)], clock=lambda: now, out=out)
        return code, out.getvalue().strip()

    def test_status_lines(self):
        self.assertEqual(self.probe(0)[0], 1)
        row = dict(utc=at(0).isoformat(), status='OK', rule=None, latest=dict(cpu_c=55.0), sampleAgeSeconds=9.0,
                   stopMarkerPresent=False, dryRun=False)
        (self.dir / hg.STATUS_FILE).write_text(json.dumps(row) + '\n')
        code, line = self.probe(at(12).timestamp())
        self.assertEqual((code, line.split()[:4]), (0, ['OK', 'age', '12s', 'cpu_c']))
        code, line = self.probe(at(90).timestamp())
        self.assertEqual(code, 1)
        self.assertTrue(line.startswith('WARN: heat guard silent'))
        (self.dir / hg.HOLD_FILE).write_text(json.dumps(dict(rule='sustained', peak=dict(cpu_c=89.1, time='t'),
                                                             heldUtc='h', stopMarkerWrittenUtc='w')))
        code, line = self.probe(at(12).timestamp())
        self.assertEqual(code, 2)
        self.assertTrue(line.startswith('CRITICAL: HEAT HOLD sustained peak 89.1'))


if __name__ == '__main__':
    unittest.main()
