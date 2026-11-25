"""Recover an exposed distillation screen with per-game admission and canonical resume."""
import argparse
import copy
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil
from distill import dump, load_plan, sha
from block_portable import lowest_priority
from gpu_job import capture_tree, live_owned, stop_owned


def split_pending(cfg, slots_by_unit, reports, started_ids):
    """Only repartition untouched units. Existing unit membership and every slot remain exact."""
    units, additions = [], {}
    before, after = [], []
    for unit in cfg['units']:
        name = unit['unit']
        rows = slots_by_unit[name]
        if len(rows) != unit['games']:
            raise ValueError('Unit count mismatch')
        before.extend(rows)
        if reports.get(name, {}).get('phase', 'PENDING') != 'PENDING':
            units.append(unit)
            after.extend(rows)
            continue
        if any(r['id'] in started_ids for r in rows):
            raise ValueError('Pending unit contains an already started/recorded game')
        for i, row in enumerate(rows):
            key = f'{name}-g{i:03d}'
            units.append({'unit': key, 'games': 1})
            additions[key] = [row]
            after.append(row)
    if before != after or len({r['id'] for r in before}) != len(before):
        raise ValueError('Schedule changed or duplicate game')
    result = copy.deepcopy(cfg)
    result['units'] = units
    return result, additions


def external_alarm(run, receipt, attempt):
    """Reconcile only birth-bound dead descendants; preserve records and original receipts."""
    proof = json.loads(receipt.read_bytes())
    captured = {int(p): born for p, born in proof['capturedProcesses'].items()}
    if live_owned(captured):
        raise RuntimeError('Owned dispatcher/descendants are still alive')
    if proof['status'] not in ('YIELDED', 'FAILED'):
        raise ValueError('An external interruption receipt is required')
    cfg = json.loads((run / 'config.json').read_bytes())
    archive = run.parent.parent / 'recovery' / 'prior-status'
    archive.mkdir(parents=True, exist_ok=True)
    changed = []
    for unit in cfg['units']:
        path = run / 'units' / f'{unit["unit"]}.json'
        if not path.exists():
            continue
        old = json.loads(path.read_bytes())
        if old['phase'] != 'RUNNING':
            continue
        backup = archive / f'{unit["unit"]}-{sha(path)}.json'
        if not backup.exists():
            backup.write_bytes(path.read_bytes())
        attempt.dump(path, old | {'phase': 'FAILED_RETAINED', 'endedUtc': attempt.now(),
            'returncode': proof['returncode'], 'externalStopReceiptSha256': sha(receipt),
            'reason': proof['reasons'], 'previousReceiptSha256': sha(backup)})
        changed.append(unit['unit'])
    monitor = attempt.monitor(run)
    alarms = run / 'alarms'
    alarms.mkdir(exist_ok=True)
    alarm = alarms / f'alarm-{len(attempt.receipts(run, "alarms")) + 1:02d}.json'
    attempt.dump(alarm, {'schema': 'uu-certification-alarm@1', 'firedUtc': attempt.now(),
        'fires': [{'atFire': monitor, 'reasons': proof['reasons']}], 'atPause': monitor,
        'laneErrors': [], 'rule': 'external owned-process stop; retained missingness',
        'externalReceipt': str(receipt), 'externalReceiptSha256': sha(receipt), 'reconciledUnits': changed,
        'next': 'record-fix then canonical resume; never rerun started units'}, exclusive=True)
    attempt.dump(run / 'status.json', monitor | {'phase': 'PAUSED_ALARM', 'pid': None,
                 'alarmReceiptSha256': sha(alarm)})
    return alarm


def unit_counts(unit, seen):
    """Planned, started, recorded and unstarted game counts of one unit, from game IDs only (never outcomes)."""
    begun = seen.get('games-started.jsonl', set()) | seen.get('games.jsonl', set())
    return {'unit': unit['unit'], 'planned': unit['games'], 'started': len(begun),
            'recorded': len(seen.get('games.jsonl', ())), 'unstarted': unit['games'] - len(begun)}


def prepare(out, root, receipt, commit, authorization=None):
    """Reconcile an externally stopped screen and write its recovery amendment. The amendment's interrupted units,
    their counts and the stop cause come from the run and the stop receipt; it carries an authorization only when
    one is supplied."""
    sys.path.insert(0, str(root / 'scripts/uu_eval'))
    import attempt
    plan, _, _ = load_plan(out, root)
    run, recovery = out / 'screen/run', out / 'recovery'
    recovery.mkdir(exist_ok=True)
    if (recovery / 'amendment.json').exists() or (recovery / 'original-config.json').exists():
        raise FileExistsError('Recovery already prepared or partial preparation retained')
    if attempt.integrity(run):
        raise ValueError('Original run integrity failure')
    original = run / 'config.json'
    (recovery / 'original-config.json').write_bytes(original.read_bytes())
    (recovery / 'original-status.json').write_bytes((run / 'status.json').read_bytes())
    cfg = json.loads(original.read_bytes())
    # Collect IDs only, never scores or arm outcomes. Hash full files for preservation.
    started, evidence, seen = set(), {}, {}
    for unit in cfg['units']:
        for name in ('games-started.jsonl', 'games.jsonl'):
            path = run / 'units' / unit['unit'] / 'worker-0' / name
            if path.exists():
                evidence[str(path)] = sha(path)
                ids = {r['id'] for r in attempt.read_jsonl(path)}
                seen.setdefault(unit['unit'], {})[name] = ids
                started |= ids
    alarm = external_alarm(run, receipt, attempt)
    proof = json.loads(receipt.read_bytes())
    stop = {'status': proof['status'], 'reasons': proof['reasons'], 'returncode': proof['returncode']}
    reconciled = json.loads(alarm.read_bytes())['reconciledUnits']
    interrupted = [unit_counts(u, seen.get(u['unit'], {})) for u in cfg['units'] if u['unit'] in reconciled]
    rows = {u['unit']: json.loads((run / 'unit-slots' / f'{u["unit"]}.json').read_bytes()) for u in cfg['units']}
    reports = {u['unit']: attempt.unit_report(run, u) for u in cfg['units']}
    for u in cfg['units']:
        if reports[u['unit']]['phase'] == 'PENDING' and (run / 'units' / u['unit']).exists():
            raise ValueError('Pending unit has an output directory')
    revised, additions = split_pending(cfg, rows, reports, started)
    repartitioned = [u['unit'] for u in cfg['units'] if reports[u['unit']]['phase'] == 'PENDING']
    if [r for u in cfg['units'] for r in rows[u['unit']]] != json.loads((run / 'slots.json').read_bytes()):
        raise ValueError('Unit partition differs from original slots')
    for name, values in additions.items():
        attempt.dump(run / 'unit-slots' / f'{name}.json', values, exclusive=True)
    attempt.dump(original, revised)
    declared = json.loads((recovery / 'producer-commit.json').read_bytes())
    if declared['commit'] != commit:
        raise ValueError('Recovery commit identity mismatch')
    producer = recovery / 'producer'
    producer.mkdir()
    paths = ['scripts/uu_selfplay/distill_resume.py', 'scripts/uu_selfplay/test_distill_resume.py',
             'scripts/uu_selfplay/ensemble_v2b.py', 'scripts/uu_selfplay/ensemble_v2.py']
    bindings = {}
    for name in paths:
        path = root / name
        # New source must arrive via sync, or be supplied as an exact committed copy in recovery/staged.
        staged = recovery / 'staged' / path.name
        if staged.exists():
            path = staged
        if sha(path) != declared['files'][name]:
            raise ValueError('Recovery source differs from committed bytes: ' + name)
        target = producer / path.name
        target.write_bytes(path.read_bytes())
        bindings[str(target)] = sha(target)
    bindings[str(root / 'scripts/uu_eval/attempt.py')] = sha(root / 'scripts/uu_eval/attempt.py')
    amendment = {'schema': 'uu-distillation-recovery@1', 'createdUtc': attempt.now(), 'producerCommit': commit,
        'parentPreregSha256': sha(out / 'prereg.json'), 'originalConfigSha256': sha(recovery / 'original-config.json'),
        'configSha256': sha(original), 'bindings': bindings, 'retainedGameFiles': evidence,
        'newSingleGameUnits': len(additions), 'alarm': str(alarm), 'stopReceipt': str(receipt),
        'stopCause': stop, 'interruptedUnits': interrupted, 'repartitionedUnits': repartitioned,
        'rule': 'CPU >=85% or TTS gates NEW game starts only. No SIGSTOP and no CPU-triggered in-flight termination. '
                'Existing in-flight games finish naturally. Admission and emergency memory floor 40 GiB. '
                'A STOP file or the drain deadline stops owned processes, retains records, and reconciles status. '
                'Interrupted units keep their recorded games and are never rerun; their unrecorded games remain '
                'planned missing. Only untouched pending units are repartitioned to one-game units; exact '
                'IDs/order/seeds/teams/policies unchanged.',
        'resources': {'minimumAvailableGiB': 40, 'maximumCpuBusyPercent': 85, 'stopBelowAvailableGiB': 40,
            'ttsJobs': cfg['resources']['ttsJobs'], 'noNewStartsAfter': plan['drainBy']}}
    if authorization:
        amendment['authorization'] = authorization
    attempt.dump(recovery / 'amendment.json', amendment, exclusive=True)
    attempt.record_fix(run, alarm, f"External stop ({stop['status']}, returncode {stop['returncode']}): "
        f"{', '.join(map(str, stop['reasons'])) or 'no reason recorded'}; interrupted units "
        f"{', '.join(reconciled) or 'none'} were not finalized.",
        'Reconcile interrupted units without retry; canonical resume with single-game admission; resource gates '
        'admit new games only and never interrupt active ones.',
        [receipt, recovery / 'amendment.json'])
    prereg = json.loads((out / 'screen/prereg.json').read_bytes())
    prereg['run']['configSha256'] = sha(original)
    prereg['binds'].append({'path': str((recovery / 'amendment.json').relative_to(root)), 'sha256': sha(recovery / 'amendment.json')})
    attempt.dump(recovery / 'screen-prereg.json', prereg, exclusive=True)
    dump(out / 'job-status.json', {'status': 'READY_RESUME', 'stage': 'run', 'amendmentSha256': sha(recovery / 'amendment.json')})
    return amendment


def controller(out, root):
    """Run the controller's actual resume CLI with the proven single-game adapter."""
    sys.path.insert(0, str(root / 'scripts/uu_eval'))
    import attempt
    import ensemble_v2b
    from distill_headroom import install
    overrides = install(out, root)
    amendment = json.loads((out / 'recovery/amendment.json').read_bytes())
    amendment['resources'].update(overrides)
    for path, expected in amendment['bindings'].items():
        if sha(path) != expected:
            raise ValueError('Recovery producer changed')
    attempt.run_unit = lambda run, cfg, unit, lane, stop: ensemble_v2b.dispatch_unit(
        run, cfg, unit, lane, stop, amendment['resources'])
    sys.argv = ['attempt.py', 'resume', str(out / 'screen/run')]
    return attempt.main()


def stop_reasons(out, run, deadline, resources):
    reasons = []
    if time.time() >= deadline:
        reasons.append('deadline')
    if (out / 'STOP').exists() or (run / 'STOP').exists():
        reasons.append('stop_event')
    floor = resources['stopBelowAvailableGiB']
    if psutil.virtual_memory().available < floor * 2**30:
        reasons.append(f'memory_below_{floor}GiB')
    return reasons


def supervise(out, root):
    sys.path.insert(0, str(root / 'scripts/uu_eval'))
    import attempt
    from distill_headroom import install
    overrides = install(out, root)
    recovery, run = out / 'recovery', out / 'screen/run'
    amendment = json.loads((recovery / 'amendment.json').read_bytes())
    amendment['resources'].update(overrides)
    deadline = datetime.fromisoformat(amendment['resources']['noNewStartsAfter']).timestamp()
    plan, _, _ = load_plan(out, root)
    if sha(run / 'config.json') != amendment['configSha256']:
        raise ValueError('Amended config drift')
    # Never launch two dispatchers for this run.
    import fcntl
    with (recovery / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (run / 'terminal-receipt.json').exists():
            raise RuntimeError('Screen already terminal')
        command = [sys.executable, str(Path(__file__).resolve()), 'controller', '--out', str(out), '--root', str(root)]
        receipt = recovery / f'dispatch-{time.time_ns()}.json'
        captured, reasons = {}, []
        started = time.time()
        proc = None
        code = None
        def interrupt(signum, frame):
            raise InterruptedError('Supervisor stop signal')
        signal.signal(signal.SIGTERM, interrupt)
        signal.signal(signal.SIGINT, interrupt)
        try:
            with receipt.with_suffix('.log').open('x') as log:
                proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                captured[proc.pid] = psutil.Process(proc.pid).create_time()
                dump(out / 'job-status.json', {'status': 'RUNNING', 'stage': 'run', 'pid': proc.pid,
                     'supervisorPid': os.getpid(), 'resumeEpoch': started})
                while proc.poll() is None:
                    capture_tree(captured, ())
                    # CPU and TTS gate only the adapter's next single-game start.
                    reasons.extend(stop_reasons(out, run, deadline, amendment['resources']))
                    if reasons:
                        stop_owned(captured)
                        break
                    time.sleep(2)
                code = proc.wait()
        except BaseException as error:
            reasons.append(type(error).__name__ + ': ' + str(error))
        finally:
            if live_owned(captured):
                stop_owned(captured)
            if proc is not None:
                code = proc.wait()
            dump(receipt, {'status': 'YIELDED' if reasons else 'COMPLETED' if code == 0 else 'FAILED',
                 'reasons': reasons, 'started': started, 'ended': time.time(), 'returncode': code,
                 'capturedProcesses': captured})
            if not (run / 'terminal-receipt.json').exists():
                stale = any(attempt.unit_report(run, u)['phase'] == 'RUNNING'
                            for u in json.loads((run / 'config.json').read_bytes())['units'])
                if stale:
                    external_alarm(run, receipt, attempt)
                else:
                    status = attempt.monitor(run)
                    attempt.dump(run / 'status.json', status | {'phase': 'PAUSED_DIAGNOSIS', 'pid': None})
                dump(out / 'job-status.json', {'status': 'STOPPED_RETAINED', 'stage': 'run', 'returncode': code,
                     'receipt': str(receipt), 'reasons': reasons})
        if not (run / 'terminal-receipt.json').exists():
            return 75 if reasons else code or 1
        # Qualification closure is attempt.terminal; attempt.close is production-ledger only.
        import attempt_qualify
        result = attempt_qualify.renomination_score(run, recovery / 'screen-prereg.json', root)
        dump(out / 'screen/score.json', result)
        dump(out / 'job-status.json', {'status': 'RUNNING', 'stage': 'agreement', 'screenTerminal': True})
        sys.path.insert(0, str(out / 'producer'))
        import distill_screen
        cfg = json.loads((out / 'job-config.json').read_bytes())
        original_pov = attempt_qualify.Advisor.pov
        def admitted_pov(advisor, *args, **kwargs):
            import ensemble_v2b
            while True:
                if time.time() >= deadline or (out / 'STOP').exists():
                    raise InterruptedError('Agreement deadline or stop')
                if ensemble_v2b.admission(amendment['resources'])['allowed']:
                    break
                dump(out / 'job-status.json', {'status': 'WAIT_RESOURCE', 'stage': 'agreement'})
                time.sleep(30)
            return original_pov(advisor, *args, **kwargs)
        attempt_qualify.Advisor.pov = admitted_pov
        try:
            distill_screen.agreement(out, root, Path(cfg['settings']))
        except BaseException as error:
            dump(out / 'job-status.json', {'status': 'STOPPED_RETAINED', 'stage': 'agreement',
                 'error': type(error).__name__ + ': ' + str(error), 'screenTerminal': True})
            raise
        finally:
            attempt_qualify.Advisor.pov = original_pov
        dump(out / 'job-status.json', {'status': 'COMPLETED', 'developmentOnly': True})
        return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'controller', 'supervise'])
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--receipt', type=Path)
    p.add_argument('--commit')
    p.add_argument('--authorization', help='prepare: provenance of the go-ahead for this recovery, recorded verbatim')
    a = p.parse_args()
    if a.action == 'prepare':
        print(json.dumps(prepare(a.out.resolve(), a.root.resolve(), a.receipt.resolve(), a.commit, a.authorization),
                         indent=2))
        return 0
    lowest_priority()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    return globals()[a.action](a.out.resolve(), a.root.resolve())


if __name__ == '__main__':
    raise SystemExit(main())
