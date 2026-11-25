"""Run one owned native job on a collector host under its memory gates and the host's heat guard.

The job runs in its own container (block_portable: a Windows Job Object, or a POSIX process group), so a stop ends
the whole tree: CTRL_BREAK, a grace period, then TerminateJobObject. The guard polls about once a second and stops
the job on
  - available memory under the stop gate (MEMORY_GUARD);
  - the heat watcher's stop marker, a latched HOLD (STOP_MARKER);
  - a missing, unreadable or stale watcher heartbeat (HEAT_HEARTBEAT): the watcher can no longer reach this host,
    so a HOLD could not arrive either. Age is this host's clock minus the file's mtime here (heat_guard.stop_reason);
    whatever the file contains is never read;
  - its time limit (TIMEOUT).
Nothing starts unless memory clears the start gate and stop_reason() is None at that moment.

  native_guard.py --job JOB.json

JOB: receipt (written here, must not exist), kit (directory holding block_portable.py, setup_run_portable.py, which it
imports, and heat_guard.py), argv, cwd,
env, log, stopMarker, maximumSeconds, hashes ({path: sha256} checked before anything starts); optional
startAvailableGiB (8), stopAvailableGiB (4) and processEnv: 'inherit' (default: this process's environment plus env) or
'collector' (collector_env: OS basics plus exactly the recorded stage variables; nothing else from the session, so no
secret reaches the collector; collector_env.py must be in the kit). Exit 0 on a completed job, 75 on a stop
or an unstarted refusal, 1 otherwise; the receipt says which.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import psutil


def run(job_path, sleep=time.sleep, available=lambda: psutil.virtual_memory().available / 2**30, grace=3):
    job_path = Path(job_path)
    job = json.loads(job_path.read_bytes())
    out = Path(job['receipt'])
    assert not out.exists(), f'{out} exists'
    for name, digest in job['hashes'].items():
        with open(name, 'rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == digest, name
    sys.path.insert(0, job['kit'])
    from block_portable import Container, lowest_priority, stop
    import heat_guard
    me = psutil.Process()
    lowest_priority()
    start_gib, stop_gib = job.get('startAvailableGiB', 8), job.get('stopAvailableGiB', 4)
    report = dict(phase='WAIT_ADMISSION', gate=dict(startAvailableGiB=start_gib, stopAvailableGiB=stop_gib, heat='heat_guard.stop_reason',
                  heartbeatMaxAgeSeconds=heat_guard.HEARTBEAT_MAX_AGE_S), jobSha256=hashlib.sha256(job_path.read_bytes()).hexdigest(),
                  pid=os.getpid(), birth=me.create_time())

    def save():
        report['updatedUnix'] = time.time()
        temp = out.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2) + '\n')
        temp.replace(out)

    child, minimum, reason, began = None, float('inf'), None, time.monotonic()
    save()
    try:
        free = available()
        if free < start_gib:
            report['phase'] = 'WAIT_RESOURCE_UNSTARTED'
            raise SystemExit(75)
        why = heat_guard.stop_reason(job['stopMarker'])
        if why:
            report.update(phase='STOP_MARKER_UNSTARTED' if why == 'STOP_MARKER' else 'HEAT_HEARTBEAT_UNSTARTED', heatStop=why)
            raise SystemExit(75)
        mode = job.get('processEnv', 'inherit')
        if mode == 'collector':
            import collector_env
            env = collector_env.process_env(collector_env.stage_env(job['env']), os.environ)
        elif mode == 'inherit':
            env = {**os.environ, **job['env']}
        else:
            raise ValueError(f'unknown processEnv {mode!r}')
        child = Container('native-job', job['argv'], job['cwd'], job['log'], env)
        report.update(phase='RUNNING', child=child.pid)
        save()
        while child.proc.poll() is None:
            free = available()
            minimum = min(minimum, free)
            report.update(availableGiB=free, minimumAvailableGiB=minimum, activeProcesses=child.active())
            save()
            if free < stop_gib:
                reason = 'MEMORY_GUARD'
                break
            why = heat_guard.stop_reason(job['stopMarker'])
            if why:
                reason = 'STOP_MARKER' if why == 'STOP_MARKER' else 'HEAT_HEARTBEAT'
                report['heatStop'] = why
                break
            if time.monotonic() - began > job['maximumSeconds']:
                reason = 'TIMEOUT'
                break
            sleep(1)
        if reason:
            report['phase'] = reason
        else:
            report.update(returncode=child.proc.wait(), phase='COMPLETED' if child.proc.returncode == 0 else 'FAILED_RETAINED')
    except BaseException as error:
        if not isinstance(error, SystemExit) or report['phase'] in ('WAIT_ADMISSION', 'RUNNING'):
            report.update(phase='GUARD_ERROR_RETAINED', error=repr(error))
        raise
    finally:
        if child:
            report['peakJobCommitMiB'] = child.peak_commit_mb()
            report['survivingContainers'] = stop([child], grace)
            report['ownedProcessesAfter'] = child.active()
            child.close()
            if report['survivingContainers'] or report['ownedProcessesAfter']:
                report['phase'] = 'CLEANUP_UNPROVED'
        report['wallSeconds'] = time.monotonic() - began
        save()
    if report['phase'] != 'COMPLETED':
        raise SystemExit(75 if reason else 1)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--job', type=Path, required=True)
    run(p.parse_args(argv).job)
    return 0


if __name__ == '__main__':
    sys.exit(main())
