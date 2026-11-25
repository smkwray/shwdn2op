"""Hold a remote collector host's stage admission when its recorded CPU temperature runs hot.

The host runs a flight recorder that appends one CSV row every ~15 s to
`<recorder-dir>/flight-YYYYMMDD.csv` (host-local date), with a `time` column (ISO 8601 with
offset) and a `cpu_c` column (CPU degrees C). This module reads those rows read-only over ssh
and classifies them.

A CPU held at its firmware throttle point (Tctl ~85 C) is not treated as a safe steady state:
some hosts cut power after several minutes pinned there, without waiting for the firmware to
regulate. The guard keeps our load off that point: it stops admitting new stages while the CPU is
warm and stops a running stage within a minute of holding the limit.

  HOLD peak         any cpu_c >= PEAK_C in the hold window
  HOLD sustained    cpu_c >= SUSTAIN_C on consecutive samples spanning >= SUSTAIN_S
  HOLD stale        newest valid sample >= 120 s old (file missing, unreadable or malformed counts)
  WARM              some cpu_c >= WARM_C in the last WARM_S seconds (blocks admission, no HOLD)
  WAIT              no sample read yet and < 120 s since the watcher started
  OK                otherwise

A HOLD is latched in a single JSON file (`heat-guard-HOLD.json` in --out-dir) and the plan's
stop marker is created on the host; the watcher never clears either. Only an operator does,
by deleting both. Admission (`admission()`) needs a fresh, non-dry-run OK row, no HOLD file and
no stop marker on the host.

Dead-man stop: the marker reaches the host over ssh, so a lost network could leave a hot host
running. After every poll it evaluates (fresh samples, no HOLD; OK or WARM) the watcher also
touches a heartbeat file beside the marker (`heartbeat_path`). A job guard on the host calls
`stop_reason(marker)` about once a second and stops its job on the marker or on a heartbeat older
than HEARTBEAT_MAX_AGE_S by the host's own clock (file mtime; no clock skew enters).

  heat_guard.py watch  --host H --recorder-dir D --host-tz TZ --stop-marker P --out-dir O
  heat_guard.py status --out-dir O
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

PEAK_C = 92.0              # never seen in normal operation; one sample is enough
SUSTAIN_C, SUSTAIN_S = 85.0, 60.0   # stop a stage within a minute at the 85 C throttle point
WARM_C, WARM_S = 85.0, 300.0        # no new stage while the last 5 min touched the 85 C limit
STALE_S = 120.0
HOLD_WINDOW_S = 300.0      # HOLD rules look back at least this far; polls are ~15 s apart
LOOKBACK_S = 900.0         # covers the hold window and a local-date rollover
TAIL_LINES = 60            # 15 minutes of 15 s rows per file
FRESH_S = 60.0             # admission needs a status row younger than this
HEARTBEAT_MAX_AGE_S = 90.0  # a host job stops when the watcher's heartbeat is older than this (6 polls missed)
HOLD_FILE, STATUS_FILE, LOCK_FILE = 'heat-guard-HOLD.json', 'heat-guard.jsonl', 'heat-guard.lock'
VALID_C = (0.0, 130.0)     # outside this the EC read is treated as invalid, never as a temperature
UTC = dt.timezone.utc


@dataclasses.dataclass(frozen=True)
class Sample:
    time: dt.datetime
    cpu_c: float
    row: dict


def runs(samples, hot):
    """Maximal runs of consecutive samples for which hot(sample) holds, as (first, last)."""
    first = last = None
    for s in samples:
        if hot(s):
            first = first or s
            last = s
        elif first:
            yield first, last
            first = last = None
    if first:
        yield first, last


def span(first, last):
    return (last.time - first.time).total_seconds()


def evaluate(samples, now, started, hold_since=None):
    """Classify recorder samples at `now` (host clock). Pure: no I/O, no state outside the args."""
    samples = sorted(samples, key=lambda s: s.time)
    hold_since = min(hold_since or now, now - dt.timedelta(seconds=HOLD_WINDOW_S))
    latest = samples[-1] if samples else None
    age = (now - (latest.time if latest else started)).total_seconds()
    window = [s for s in samples if s.time >= hold_since]
    peak = max(window, key=lambda s: s.cpu_c) if window else None
    reasons = []
    if peak and peak.cpu_c >= PEAK_C:
        reasons.append('peak')
    if any(span(a, b) >= SUSTAIN_S for a, b in runs(window, lambda s: s.cpu_c >= SUSTAIN_C)):
        reasons.append('sustained')
    if age >= STALE_S:
        reasons.append('stale')
    warm = [s for s in samples if s.time > now - dt.timedelta(seconds=WARM_S) and s.cpu_c >= WARM_C]
    if reasons:
        status = 'HOLD'
    elif not samples:
        status, reasons = 'WAIT', ['no-samples']
    elif warm:
        status, reasons = 'WARM', ['warm']
    else:
        status = 'OK'
    return dict(status=status, rule=reasons[0] if reasons else None, reasons=reasons,
                latest=None if latest is None else dict(time=latest.time.isoformat(), cpu_c=latest.cpu_c),
                sampleAgeSeconds=round(age, 3),
                peak=None if peak is None else dict(cpu_c=peak.cpu_c, time=peak.time.isoformat()),
                holdSince=hold_since.isoformat(), limits=dict(peakC=PEAK_C, sustainC=SUSTAIN_C, sustainS=SUSTAIN_S, warmC=WARM_C, warmS=WARM_S),
                window=[dict(time=s.time.isoformat(), **s.row) for s in window])


def recorder_names(now, tz, lookback_s=LOOKBACK_S):
    """CSV names covering [now - lookback, now] in the host's local dates (handles midnight)."""
    local = now.astimezone(ZoneInfo(tz))
    dates = sorted({(local - dt.timedelta(seconds=lookback_s)).date(), local.date()})
    return [f'flight-{d:%Y%m%d}.csv' for d in dates]


def quote(s):
    return "'" + str(s).replace("'", "''") + "'"


def read_command(directory, names, marker):
    """PowerShell that only reads: each file's header and tail, the marker's presence, the host clock."""
    parts = [f"$d={quote(directory)}"]
    for n in names:
        parts.append(f"$p=Join-Path $d {quote(n)}; if (Test-Path -LiteralPath $p) {{ '#file {n}'; "
                     f"Get-Content -LiteralPath $p -TotalCount 1; '#tail'; Get-Content -LiteralPath $p -Tail {TAIL_LINES} }} "
                     f"else {{ '#missing {n}' }}")
    parts.append(f"'#marker ' + (Test-Path -LiteralPath {quote(marker)})")
    parts.append("'#now ' + (Get-Date).ToString('o')")
    return '; '.join(parts)


def parse_read(text):
    """Parse read_command output into samples and explicit counts; raises if the clock line is absent."""
    samples, counts, files = {}, dict(valid=0, invalid=0, starts=0), {}
    header = name = None
    now = marker = None
    for line in text.splitlines():
        line = line.rstrip('\r')
        if line.startswith('#file '):
            name, header = line[6:], None
            files[name] = 'present'
        elif line.startswith('#missing '):
            files[line[9:]] = 'missing'
            name = None
        elif line.startswith('#marker '):
            marker = {'True': True, 'False': False}.get(line[8:].strip())
        elif line.startswith('#now '):
            now = dt.datetime.fromisoformat(line[5:].strip())
        elif line == '#tail' or name is None or not line.strip():
            continue
        elif header is None:
            header = line.split(',')
            if 'time' not in header or 'cpu_c' not in header:
                files[name] = 'malformed-header'
                name = None
        elif line.split(',')[:1] == ['time']:
            continue
        else:
            cells = line.split(',')
            if len(cells) > 1 and cells[1] == 'start':
                counts['starts'] += 1
                continue
            try:
                assert len(cells) == len(header)
                row = dict(zip(header, cells))
                t = dt.datetime.fromisoformat(row.pop('time'))
                c = float(row['cpu_c'])
                assert t.tzinfo is not None and math.isfinite(c) and VALID_C[0] < c < VALID_C[1]
            except (AssertionError, ValueError, KeyError):
                counts['invalid'] += 1
                continue
            row['cpu_c'] = c
            samples[t] = Sample(t, c, row)
            counts['valid'] += 1
    if now is None or marker is None:
        raise ValueError('read output lacks the #now or #marker line')
    return sorted(samples.values(), key=lambda s: s.time), counts, files, now, marker


def heartbeat_path(marker):
    """The one heartbeat file for a stop marker: the watcher writes it, the host's job guard reads it."""
    return str(marker) + '.heartbeat'


def heartbeat_command(marker, body):
    return (f"$p={quote(heartbeat_path(marker))}; Set-Content -LiteralPath $p -Value {quote(body)}; "
            f"if (Test-Path -LiteralPath $p) {{ 'BEAT' }}")


def stop_reason(marker, now=None, max_age_s=HEARTBEAT_MAX_AGE_S):
    """Run on the host by a job guard about once a second: why the running job must stop now, or None.
    The stop marker (a HOLD) wins; a missing or stale heartbeat means the watcher has lost the host."""
    if os.path.exists(marker):
        return 'STOP_MARKER'
    try:
        age = (time.time() if now is None else now) - os.stat(heartbeat_path(marker)).st_mtime
    except FileNotFoundError:
        return 'HEARTBEAT_MISSING'
    except OSError as e:          # unreadable counts as stale: the guard must never run on an unknown heartbeat
        return f'HEARTBEAT_UNREADABLE {type(e).__name__}'
    return f'HEARTBEAT_STALE {age:.0f}s' if age > max_age_s else None


def marker_command(marker, body):
    return (f"$p={quote(marker)}; New-Item -ItemType Directory -Force -Path (Split-Path -Parent $p) | Out-Null; "
            f"Set-Content -LiteralPath $p -Value {quote(body)}; if (Test-Path -LiteralPath $p) {{ 'WROTE' }}")


def ssh(run, host, command, timeout=25):
    return run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', host, command],
               capture_output=True, text=True, timeout=timeout)


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def utcnow(clock):
    return dt.datetime.fromtimestamp(clock(), UTC)


def watch(a, run=subprocess.run, clock=time.time, mono=time.monotonic, sleep=time.sleep, log=sys.stderr):
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hold_path, status_path = out / HOLD_FILE, out / STATUS_FILE
    lock = None
    if not a.dry_run:
        import fcntl
        lock = (out / LOCK_FILE).open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # raises if another watcher holds it
    started = utcnow(clock)
    anchor = None                       # (host clock, monotonic) at the last successful read
    samples, counts, files, marker_present = [], None, {}, None
    previous_now = None
    polls = 0
    while a.max_polls is None or polls < a.max_polls:
        polls += 1
        wall = utcnow(clock)
        error = skew = None
        try:
            result = ssh(run, a.host, read_command(a.recorder_dir, recorder_names(wall, a.host_tz), a.stop_marker))
            result.check_returncode()
            samples, counts, files, host_now, marker_present = parse_read(result.stdout)
            anchor = (host_now, mono())
            skew = (host_now - utcnow(clock)).total_seconds()
        except (subprocess.SubprocessError, OSError, ValueError) as e:
            error = f'{type(e).__name__}: {str(e)[:300]}'
        now = anchor[0] + dt.timedelta(seconds=mono() - anchor[1]) if anchor else wall
        verdict = evaluate(samples, now, started, previous_now - dt.timedelta(seconds=HOLD_WINDOW_S) if previous_now else None)
        previous_now = now
        held = json.loads(hold_path.read_text()) if hold_path.exists() else None
        if verdict['status'] == 'HOLD' and held is None and not a.dry_run:
            held = dict(heldUtc=wall.isoformat(), rule=verdict['rule'], reasons=verdict['reasons'],
                        peak=verdict['peak'], latest=verdict['latest'], sampleAgeSeconds=verdict['sampleAgeSeconds'],
                        windowSince=verdict['holdSince'], window=verdict['window'], readError=error,
                        host=a.host, stopMarker=a.stop_marker, stopMarkerWrittenUtc=None, stopMarkerAttempts=[])
            write_json(hold_path, held)
            print(f'CRITICAL: HEAT HOLD {held["rule"]} peak {(held["peak"] or {}).get("cpu_c")}', file=log, flush=True)
        if held is not None and held['stopMarkerWrittenUtc'] is None and not a.dry_run:
            body = json.dumps(dict(heatGuard='HOLD', rule=held['rule'], heldUtc=held['heldUtc']))
            try:
                r = ssh(run, a.host, marker_command(a.stop_marker, body))
                ok = r.returncode == 0 and 'WROTE' in r.stdout
                attempt = dict(utc=utcnow(clock).isoformat(), ok=ok, returncode=r.returncode, stderr=r.stderr[-300:])
            except (subprocess.SubprocessError, OSError) as e:
                ok, attempt = False, dict(utc=utcnow(clock).isoformat(), ok=False, error=f'{type(e).__name__}: {e}')
            held['stopMarkerAttempts'].append(attempt)
            if ok:
                held['stopMarkerWrittenUtc'] = attempt['utc']
                marker_present = True
            write_json(hold_path, held)
        beat = None
        if error is None and held is None and verdict['status'] in ('OK', 'WARM') and not a.dry_run:
            try:
                r = ssh(run, a.host, heartbeat_command(a.stop_marker, utcnow(clock).isoformat()))
                beat = r.returncode == 0 and 'BEAT' in r.stdout
            except (subprocess.SubprocessError, OSError):
                beat = False
        row = dict(utc=utcnow(clock).isoformat(), status='HOLD' if held else verdict['status'],
                   evaluated=verdict['status'], rule=held['rule'] if held else verdict['rule'], reasons=verdict['reasons'],
                   latest=verdict['latest'], sampleAgeSeconds=verdict['sampleAgeSeconds'], peak=verdict['peak'],
                   limits=verdict['limits'], counts=counts, files=files, readError=error, hostSkewSeconds=skew,
                   stopMarkerPresent=marker_present, holdFile=held is not None,
                   stopMarkerWrittenUtc=held and held['stopMarkerWrittenUtc'], heartbeatWritten=beat, dryRun=a.dry_run)
        with status_path.open('a') as stream:
            stream.write(json.dumps(row) + '\n')
        if a.max_polls is None or polls < a.max_polls:
            sleep(a.interval)
    if lock:
        lock.close()


def admission(out_dir, now=None, fresh_s=FRESH_S):
    """(ok, reason): ok only on a fresh, real OK row with no HOLD file and no stop marker on the host."""
    out = Path(out_dir)
    hold = out / HOLD_FILE
    if hold.exists():
        h = json.loads(hold.read_text())
        return False, f'HOLD {h.get("rule")} peak {(h.get("peak") or {}).get("cpu_c")}'
    try:
        row = json.loads((out / STATUS_FILE).read_text().splitlines()[-1])
    except (OSError, IndexError, json.JSONDecodeError) as e:
        return False, f'NO_STATUS {type(e).__name__}'
    age = (now or time.time()) - dt.datetime.fromisoformat(row['utc']).timestamp()
    if row.get('dryRun') or not 0 <= age < fresh_s:
        return False, f'STALE_STATUS age {age:.0f}s dryRun {row.get("dryRun")}'
    if row.get('stopMarkerPresent') is not False:
        return False, f'STOP_MARKER_PRESENT {row.get("stopMarkerPresent")}'
    if row['status'] != 'OK':
        return False, f'{row["status"]} {row.get("rule")}'
    return True, f'OK cpu_c {(row.get("latest") or {}).get("cpu_c")} age {age:.0f}s'


def status(a, clock=time.time, out=sys.stdout):
    """Print one line for a probe. Exit 2 on a HOLD file, 0 on a fresh OK, 1 otherwise."""
    d = Path(a.out_dir)
    if (d / HOLD_FILE).exists():
        h = json.loads((d / HOLD_FILE).read_text())
        print(f'CRITICAL: HEAT HOLD {h["rule"]} peak {(h.get("peak") or {}).get("cpu_c")} '
              f'at {(h.get("peak") or {}).get("time")} held {h["heldUtc"]} '
              f'stopMarkerWritten {h["stopMarkerWrittenUtc"]} file {d / HOLD_FILE}', file=out)
        return 2
    try:
        row = json.loads((d / STATUS_FILE).read_text().splitlines()[-1])
    except (OSError, IndexError, json.JSONDecodeError) as e:
        print(f'WARN: no heat-guard status ({type(e).__name__})', file=out)
        return 1
    age = clock() - dt.datetime.fromisoformat(row['utc']).timestamp()
    latest = row.get('latest') or {}
    line = (f'{row["status"]} age {age:.0f}s cpu_c {latest.get("cpu_c")} sample age {row.get("sampleAgeSeconds")}s '
            f'rule {row.get("rule")} stopMarkerPresent {row.get("stopMarkerPresent")}' + (' DRY-RUN' if row.get('dryRun') else ''))
    if age >= FRESH_S:
        print(f'WARN: heat guard silent; last {line}', file=out)
        return 1
    print(line, file=out)
    return 0 if row['status'] == 'OK' and not row.get('dryRun') else 1


def main(argv=None, **io):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    w = sub.add_parser('watch')
    w.add_argument('--host', required=True)
    w.add_argument('--recorder-dir', required=True)
    w.add_argument('--host-tz', required=True)
    w.add_argument('--stop-marker', required=True)
    w.add_argument('--out-dir', required=True)
    w.add_argument('--interval', type=float, default=15.0)
    w.add_argument('--max-polls', type=int)
    w.add_argument('--dry-run', action='store_true', help='never write a HOLD file or the stop marker')
    s = sub.add_parser('status')
    s.add_argument('--out-dir', required=True)
    a = p.parse_args(argv)
    if a.command == 'watch':
        assert a.interval >= 5
        return watch(a, **io) or 0
    return status(a, **io)


if __name__ == '__main__':
    sys.exit(main())
