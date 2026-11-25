"""One-candidate exposed development continuation; never retry an exposed game."""
import argparse
import copy
import datetime as dt
import os
from pathlib import Path
import shutil
import subprocess
import time

import ensemble_v2 as v2
from ensemble_v2 import attempt, load, save, sha


def unstarted(prior):
    """Select by the sealed disposition, checking raw records independently."""
    rows = load(prior / 'slots.json')
    receipt = load(prior / 'terminal-receipt.json')
    if receipt['configSha256'] != sha(prior / 'config.json') or receipt['integrityProblems']:
        raise ValueError('Prior terminal integrity failure')
    states = {r['id']: r['state'] for r in receipt['rows']}
    if len(states) != len(rows) or set(states) != {r['id'] for r in rows}:
        raise ValueError('Prior disposition must cover the exact schedule')
    touched, evidence = set(), []
    for u in load(prior / 'config.json')['units']:
        for name in ('games-started.jsonl', 'games.jsonl'):
            p = prior / 'units' / u['unit'] / 'worker-0' / name
            if p.exists():
                evidence.append(p)
                touched.update(g['id'] for g in attempt.read_jsonl(p))
    selected = [r for r in rows if states[r['id']] == 'UNSTARTED']
    if any(r['id'] in touched for r in selected):
        raise ValueError('UNSTARTED slot has a raw start or game record')
    if touched - set(states):
        raise ValueError('Unknown prior game')
    return selected, evidence


def prepare(out, prior, producer_commit):
    out, prior = out.resolve(), prior.resolve()
    reg0 = v2.verify(prior)
    if load(prior / 'status.json')['phase'] != 'CLOSED':
        raise ValueError('Prior screen must remain closed')
    old = prior / 'g2n32'
    rows, evidence = unstarted(old)
    states = load(old / 'terminal-receipt.json')['statesByArm']['B1']
    if states != {'TERMINAL': 48, 'STARTED_NO_RECORD': 6, 'UNSTARTED': 322}:
        raise ValueError('Unexpected prior dispositions')
    out.mkdir(exist_ok=False)
    cfg0 = load(old / 'config.json')
    settings = load(load(prior / 'prepare-config.json')['settings'])
    settings['resources'] = dict(minimumAvailableGiB=40, stopBelowAvailableGiB=12,
                                 ttsJobs=reg0['resources']['priorityJobs'][0])
    cfg = attempt.write_run(out, 'run', rows, [[r] for r in rows], load(old / 'policies.json'),
                            settings, 'g2n32', prior, cfg0['paths']['pool'], cfg0['paths']['block'], 1)
    project = Path(__file__).resolve().parents[2]
    sources = ['scripts/uu_selfplay/ensemble_v2b.py', 'scripts/uu_selfplay/ensemble_v2.py',
               'scripts/uu_selfplay/actor_ensemble.py', 'scripts/uu_eval/attempt.py',
               'scripts/uu_eval/analyze.py', 'scripts/uu_eval/spec.py', 'scripts/uu_eval/campaign.py']
    bound = dict(reg0['bindings'])
    for rel in sources:
        p = out / 'producer' / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project / rel, p)
        bound[str(p)] = sha(p)
    paths = [prior / 'prereg.json', prior / 'prereg.sha256', prior / 'terminal.json', prior / 'status.json',
             old / 'terminal-receipt.json', old / 'slots.json', old / 'policies.json',
             out / 'run/config.json', out / 'run/slots.json', out / 'run/policies.json'] + evidence
    paths += list((out / 'run/unit-slots').glob('*.json'))
    bound.update({str(p): sha(p) for p in paths})
    reg = dict(schema='uu-ensemble-v2b-development@1', createdUtc=attempt.now(), producerCommit=producer_commit,
               candidate='g2n32', mixture=str(prior / 'g2n32-mixture.json'),
               combination='equal-weight-arithmetic-probability-mean@1',
               members=['N32e42', 'N1e19', 'G2-own-N32e19'], prior=str(prior), reference=reg0['reference'],
               run=str(out / 'run'), plannedNewGames=322, priorTerminal=48, permanentlyMissing=6,
               plannedAnalysisSlots=376, homeFamilies=reg0['homeFamilies'],
               scope='Development only; exposed re-nomination families, both seats unchanged. No strength claim, '
                     'training, fresh-family access, attempt ledger, or live change.',
               disclosure='Prior complete-case g2n32 results were seen: +0.018 vs e34 over 14 families; '
                          '0.000 vs v1. g1n1 dropped after -0.280 vs v1, CI95 [-0.538,-0.023], '
                          '11 families, 2 up and 8 down, permutation p=0.086. This is adaptive development.',
               layout='Exact original paired slots, teams, seeds, home seats and sampled e34 opponent; '
                      'sealed B0 and v1 controls. Only the 322 raw-verified UNSTARTED g2n32 games may start. '
                      'Old terminal games remain unchanged; six STARTED_NO_RECORD remain missing forever.',
               selection='Single candidate, no Bonferroni. On all 376 slots, missing candidate=0 and missing control=1. '
                         'Nominate iff mean vs e34 >=0.04 AND mean vs v1 >0 AND its family-bootstrap CI95 lower >0 '
                         'AND exact two-sided family sign-flip p<0.05. Otherwise NO_NOMINATION. '
                         'No interim score; every failure/censored/unstarted game retained, never replaced or rerun.',
               estimator=dict(seed=2026110503, method='analyze.paired_inference; equal home-family means, '
                              '10000 family bootstrap resamples; also report complete-case and optimistic bounds'),
               resources=dict(minimumAvailableGiB=40, maximumCpuBusyPercent=85, stopBelowAvailableGiB=12,
                              ttsJobs=settings['resources']['ttsJobs'], lanes=1, nice=19, cpuOnly=True,
                              noNewStartsAfter='2026-11-16T23:59:00-05:00',
                              rule='Admission before each single-game unit. Normal CPU/memory/TTS pressure only '
                                   'waits. Below 12 GiB in flight terminates only our process group, records an '
                                   'emergency receipt and retained failure, then controller pauses for diagnosis. '
                                   'Deadline sets dispatch stop event, never STOP marker; active game drains. '
                                   'Real failure requires diagnosis and record-fix before attempt.run(resume=True).'),
               queue=dict(screen=str(prior.parent / 'uu-ensemble-distill-v1/screen/run'),
                          processMarkers=['uu-ensemble-distill-v1', 'distill_screen.py', 'distill_job.py'],
                          rule='Require valid terminal receipt, TERMINAL status, and no matching live process; '
                               'wait even during downstream distillation work. Poll every 30 seconds.'), bindings=bound)
    save(out / 'prereg.json', reg, True)
    (out / 'prereg.sha256').write_text(sha(out / 'prereg.json') + '\n')
    return dict(preregSha256=sha(out / 'prereg.json'), games=len(rows))


def verify(out):
    if sha(out / 'prereg.json') != (out / 'prereg.sha256').read_text().strip():
        raise ValueError('Prereg drift')
    reg = load(out / 'prereg.json')
    for p, digest in reg['bindings'].items():
        if sha(p) != digest:
            raise ValueError('Bound input drift: ' + p)
    if attempt.integrity(out / 'run'):
        raise ValueError('Runtime integrity failure')
    return reg


def active_processes(markers):
    import psutil
    found = []
    for p in psutil.process_iter(['pid', 'cmdline', 'status']):
        try:
            if p.pid != os.getpid() and p.info['status'] != psutil.STATUS_ZOMBIE and any(
                    marker in ' '.join(p.info['cmdline'] or []) for marker in markers):
                found.append(p.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def predecessor_ready(queue):
    run = Path(queue['screen'])
    receipt, status = run / 'terminal-receipt.json', run / 'status.json'
    pids = active_processes(queue['processMarkers'])
    if not receipt.exists() or not status.exists():
        return False, pids
    r, s = load(receipt), load(status)
    valid = (s['phase'] == 'TERMINAL' and not r['integrityProblems']
             and r['configSha256'] == sha(run / 'config.json')
             and s['terminalReceiptSha256'] == sha(receipt))
    return valid and not pids, pids


def admission(resources):
    import psutil
    memory = attempt.available_gib()
    cpu = psutil.cpu_percent(interval=1)
    tts = attempt.tts_busy(resources['ttsJobs'])
    return dict(availableGiB=memory, cpuBusyPercent=cpu, ttsBusy=bool(tts),
                allowed=memory >= resources['minimumAvailableGiB'] and cpu < resources['maximumCpuBusyPercent'] and not tts)


def dispatch_unit(run, cfg, unit, lane, stop, resources):
    """Adapter for attempt.run: gate starts; emergency floor is the sole in-flight resource kill."""
    path, target = run / 'units' / (unit['unit'] + '.json'), run / 'units' / unit['unit']
    if target.exists() or (path.exists() and load(path)['phase'] != 'UNSTARTED_STOPPED'):
        raise RuntimeError('Started unit retained; never rerun')
    report = dict(unit=unit['unit'], lane=lane, games=unit['games'])
    deadline = dt.datetime.fromisoformat(resources['noNewStartsAfter']).timestamp()
    while True:
        if stop.is_set() or time.time() >= deadline:
            stop.set()
            save(path, report | dict(phase='UNSTARTED_STOPPED'))
            return None
        gate = admission(resources)
        if gate['allowed'] and time.time() < deadline:
            break
        save(run.parent / 'admission.json', dict(unit=unit['unit'], gate=gate, observedUtc=attempt.now()))
        time.sleep(30)
    started = attempt.now()
    save(path, report | dict(phase='RUNNING', startedUtc=started))
    emergency = None
    with (run / 'units' / (unit['unit'] + '.log')).open('x') as log:
        proc = subprocess.Popen(attempt.unit_command(cfg, unit, target), cwd=cfg['nativeRoot'],
                                env=os.environ | cfg['environment'], stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        while proc.poll() is None:
            available = attempt.available_gib()
            if available < resources['stopBelowAvailableGiB']:
                emergency = dict(unit=unit['unit'], pid=proc.pid, availableGiB=available,
                                 thresholdGiB=resources['stopBelowAvailableGiB'], observedUtc=attempt.now(),
                                 action='Terminate only own process group; retain failure; pause; never rerun')
                save(run / 'units' / (unit['unit'] + '-emergency.json'), emergency, True)
                v2.stop_group(proc)
                break
            time.sleep(5)
    done = report | dict(phase='COMPLETE' if proc.returncode == 0 and emergency is None else 'FAILED_RETAINED',
                         returncode=proc.returncode, startedUtc=started, endedUtc=attempt.now(), emergency=emergency)
    save(path, done)
    return done


def combined(prior, new):
    old = v2.results(prior)
    additions = v2.results(new)
    eligible = {(r['slot'], r['arm']) for r in unstarted(prior)[0]}
    if set(additions) != eligible or not eligible <= set(old):
        raise ValueError('New schedule must be exactly the previously unstarted slots')
    if any(old[k][1] is not None or old[k][0] != additions[k][0] for k in additions):
        raise ValueError('Cannot replace an old outcome or change its family')
    return old | additions


def score(out):
    if not (out / 'closed.json').exists():
        raise RuntimeError('No interim score')
    reg = verify(out)
    candidate = {k: v for (k, arm), v in combined(Path(reg['prior']) / 'g2n32', out / 'run').items() if arm == 'B1'}
    control = v2.results(reg['reference'])
    comparisons = {arm: v2.comparison(candidate, {k: v for (k, a), v in control.items() if a == arm},
                                      reg['estimator']['seed']) for arm in ('B0', 'B1')}
    nominee = v2.eligible(comparisons['B0'], comparisons['B1'], 1, True)
    result = dict(schema='uu-ensemble-v2b-result@1', developmentOnly=True, strengthClaim=False,
                  preregSha256=sha(out / 'prereg.json'), vsE34=comparisons['B0'], vsV1=comparisons['B1'],
                  decision='NOMINATE_FOR_FUTURE_TEST' if nominee else 'NO_NOMINATION')
    save(out / 'score.json', result, True)
    return result


def queue(out, resume=False):
    import fcntl
    with (out / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reg = verify(out)
        attempt.require_cpu_only()
        if (out / 'closed.json').exists():
            raise RuntimeError('Closed continuation cannot reopen')
        deadline = dt.datetime.fromisoformat(reg['resources']['noNewStartsAfter']).timestamp()
        while time.time() < deadline:
            ready, pids = predecessor_ready(reg['queue'])
            if ready:
                break
            save(out / 'queue-status.json', dict(phase='WAIT_DISTILLATION', pid=os.getpid(), blockingPids=pids,
                                                observedUtc=attempt.now()))
            time.sleep(30)
        else:
            save(out / 'closed.json', dict(reason='DEADLINE_BEFORE_DISPATCH', closedUtc=attempt.now()), True)
            score(out)
            return 0
        verify(out)
        save(out / 'queue-status.json', dict(phase='DISPATCHING', pid=os.getpid(), observedUtc=attempt.now()))
        original = attempt.run_unit
        attempt.run_unit = lambda run, cfg, unit, lane, stop: dispatch_unit(run, cfg, unit, lane, stop, reg['resources'])
        try:
            code = attempt.run(out / 'run', resume=resume)
        finally:
            attempt.run_unit = original
        if code == 0 or (code == 1 and time.time() >= deadline):
            save(out / 'closed.json', dict(reason='TERMINAL' if code == 0 else 'DEADLINE_DRAINED',
                                          closedUtc=attempt.now(), controllerExitCode=code), True)
            score(out)
        save(out / 'queue-status.json', dict(phase='CLOSED' if (out / 'closed.json').exists() else 'PAUSED_DIAGNOSIS',
                                            pid=os.getpid(), controllerExitCode=code, observedUtc=attempt.now()))
        return code


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'verify', 'queue', 'resume', 'score'])
    p.add_argument('out', type=Path)
    p.add_argument('--prior', type=Path)
    p.add_argument('--producer-commit')
    args = p.parse_args()
    if args.action == 'prepare':
        print(prepare(args.out, args.prior, args.producer_commit))
    elif args.action in ('queue', 'resume'):
        raise SystemExit(queue(args.out.resolve(), resume=args.action == 'resume'))
    elif args.action == 'verify':
        verify(args.out)
        print('Verified')
    else:
        print(score(args.out))
