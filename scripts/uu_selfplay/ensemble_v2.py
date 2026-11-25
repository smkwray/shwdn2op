"""Fixed, exposed-family ensemble screen using the registered collector and sealed controls.

No training, ledger, fresh-family discovery or live advisor access. Prepare seals every
input before results can be read. Run is one CPU lane; started units are never retried.
"""
import argparse
import copy
import datetime as dt
import glob
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'uu_eval'))
import attempt
from actor_ensemble import policy_id


def load(path):
    return json.loads(Path(path).read_bytes())


def save(path, value, exclusive=False):
    path = Path(path)
    if exclusive:
        with path.open('x') as stream:
            stream.write(json.dumps(value, indent=2) + '\n')
    else:
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(value, indent=2) + '\n')
        temp.replace(path)


def sha(path):
    return attempt.sha(path)


def candidate_slots(reference, name):
    """Keep the exact teams, seeds, seats and order; only the home policy changes."""
    pairs = {}
    for row in reference:
        if row['arm'] in pairs.setdefault(row['slot'], {}):
            raise ValueError('Duplicate slot arm')
        pairs[row['slot']][row['arm']] = row
    result = []
    for arms in pairs.values():
        if set(arms) != {'B0', 'B1'}:
            raise ValueError('Both sealed control arms required')
        a, b = arms['B0'], arms['B1']
        if any(a[k] != b[k] for k in ('home', 'homeFamily', 'families', 'policySeed', 'slot', 'pair')):
            raise ValueError('Control slot mismatch')
        row = copy.deepcopy(b)
        row['id'] = name + '-' + b['id']
        row['models'][row['home']] = name
        result.append(row)
    return result


def prepare(config_path):
    c = load(config_path)
    out, reference = Path(c['out']).resolve(), Path(c['reference']).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'prereg.json').exists():
        raise RuntimeError('Already registered; no overwrites')
    cfg = load(reference / 'config.json')
    if cfg['mode'] != 'qualification' or cfg['ledger'] is not None:
        raise ValueError('Exposed qualification controls only')
    block = load(cfg['paths']['block'])
    if block['certification'] or block['exposure'] != 'EXPOSED_DEVELOPMENT':
        raise ValueError('Fresh families forbidden')
    prior_reg = load(c['referencePrereg'])
    if sha(reference / 'config.json') != prior_reg['run']['configSha256']:
        raise ValueError('Reference config is not its preregistered config')
    if not (reference / 'terminal-receipt.json').exists():
        raise ValueError('Sealed controls required')
    if attempt.integrity(reference):
        raise ValueError('Reference integrity failure')
    rows = load(reference / 'slots.json')
    bindings = load(c['bindings'])
    source = Path(cfg['paths']['source'])
    source_files = sorted(p for p in (source / 'metamon').rglob('*')
                          if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
    listing = ''.join(f'{sha(p)}  {p.relative_to(source).as_posix()}\n' for p in source_files)
    if hashlib.sha256(listing.encode()).hexdigest() != bindings['observationBackend']['metamonFork']['treeSha256']:
        raise ValueError('Registered live source tree required')
    if sha(cfg['paths']['runtimeManifest']) != bindings['controller']['runtime']['manifestSha256']:
        raise ValueError('Registered qualified runtime required')
    homes = set(prior_reg['families']['homeFamilies'])
    if {r['homeFamily'] for r in rows} != homes or len(homes) != 95 or len(rows) != 752:
        raise ValueError('Expected the exposed 95-family, 376-slot layout')
    # Freeze our producer plus its small direct dependencies, and the qualified runtime.
    producer = out / 'producer'
    (producer / 'scripts/uu_selfplay').mkdir(parents=True)
    (producer / 'scripts/uu_eval').mkdir()
    project = Path(__file__).resolve().parents[2]
    for rel in ['scripts/uu_selfplay/ensemble_v2.py', 'scripts/uu_selfplay/actor_ensemble.py',
                'scripts/uu_eval/attempt.py', 'scripts/uu_eval/analyze.py', 'scripts/uu_eval/spec.py',
                'scripts/uu_eval/campaign.py']:
        shutil.copyfile(project / rel, producer / rel)
    shutil.copytree(cfg['paths']['runtime'], out / 'runtime', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copyfile(cfg['paths']['runtimeManifest'], out / 'runtime-manifest.json')
    inventory = []
    for p in sorted(Path(c['exports']).glob('*/ckpts/policy_weights/policy_epoch_*.pt')):
        inventory.append(dict(path=str(p), series=p.parents[2].name,
                              epoch=int(p.stem.split('_')[-1]), bytes=p.stat().st_size))
    save(out / 'inventory.json', inventory, True)
    policies = load(reference / 'policies.json')
    base = next(p for p in policies if p['name'] == 'CAND')
    settings = load(c['settings'])
    settings['resources'] = c['resources']
    candidates = []
    if not 1 <= len(c['candidates']) <= 4 or len({x['name'] for x in c['candidates']}) != len(c['candidates']):
        raise ValueError('One to four distinct candidates required')
    for item in c['candidates']:
        p = Path(item['path'])
        if str(p) not in {i['path'] for i in inventory}:
            raise ValueError('Candidate is not an existing export')
        epoch = int(p.stem.split('_')[-1])
        third = dict(name=item['name'] + '-member', path=str(p), epoch=epoch, sha256=sha(p),
                     policyId=f'metamon:UUFinetuned:{p.parents[2].name}:{epoch}')
        members = copy.deepcopy(base['actorEnsemble']['members']) + [third]
        pol = copy.deepcopy(base)
        pol.update(name=item['name'], policyId=policy_id(members), actorEnsemble={'members': members})
        manifest = out / (item['name'] + '-mixture.json')
        save(manifest, dict(schema='uu-policy-mixture@1', combination='equal-weight-arithmetic-probability-mean@1',
                            members=[{k: v for k, v in m.items() if k != 'policyId'} for m in members]), True)
        slots = candidate_slots(rows, item['name'])
        family_order = list(dict.fromkeys(r['homeFamily'] for r in slots))
        chunks = [[r for r in slots if r['homeFamily'] == f] for f in family_order]
        new_cfg = attempt.write_run(out, item['name'], slots, chunks,
                                    [p for p in policies if p['name'] in ('H34', 'O34')] + [pol],
                                    settings, item['name'], out, cfg['paths']['pool'], cfg['paths']['block'], 1)
        candidates.append(dict(name=item['name'], manifest=str(manifest), run=str(out / item['name']),
                               units=len(new_cfg['units']), games=len(slots), thirdMember=third))
    # Hash sealed control outcomes without parsing or displaying their contents.
    bound = [Path(config_path).resolve(), Path(c['referencePrereg']), reference / 'config.json',
             reference / 'slots.json', reference / 'policies.json', reference / 'terminal-receipt.json',
             Path(c['bindings']), out / 'inventory.json', out / 'runtime-manifest.json']
    for unit in cfg['units']:
        bound += [reference / 'units' / unit['unit'] / 'worker-0/games.jsonl']
    for candidate in candidates:
        bound += [Path(candidate['manifest']), Path(candidate['run']) / 'config.json']
        bound += list((Path(candidate['run']) / 'unit-slots').glob('*.json'))
    bound += [p for p in producer.rglob('*') if p.is_file()]
    # The source tree and simulator are read-only shared assets, but every byte is bound.
    for root, pattern in [(Path(cfg['paths']['source']) / 'metamon', '*'),
                          (Path(cfg['paths']['nodeModules']) / 'pokemon-showdown', '*')]:
        bound += [p for p in root.rglob(pattern) if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc']
    for f in block['families']:
        p = Path(cfg['paths']['pool']) / f['source']
        if sha(p) != f['sha256']:
            raise ValueError('Exposed team drift')
        bound.append(p)
    for p in policies:
        bound.append(Path(p['path']))
    bound += [Path(cfg['paths']['lead'])]
    for candidate in candidates:
        bound += [Path(m['path']) for m in load(candidate['manifest'])['members']]
    reg = dict(schema='uu-ensemble-v2-development@1', createdUtc=attempt.now(), candidates=candidates,
               producerCommit=c['producerCommit'], producer=str(producer), reference=str(reference),
               scope='Development only; exposed families; no strength claim, no promotion, no attempt ledger.',
               preexistingKnowledge=c['preexistingKnowledge'],
               candidateRationale=c['candidateRationale'], resources=c['resources'],
               layout='Exact re-nomination teams/seeds/seats; same home-family clusters; sealed B0 and v1 reused, never rerun.',
               homeFamilies=sorted(homes), plannedSlots=376, plannedNewGames=sum(x['games'] for x in candidates),
               schedule='One lane; home-family order from reference, candidate order alternates per family.',
               selection=dict(triageMean=.04, familywiseP=.05, correction='Bonferroni over fixed candidate count',
                              rule='All units must close. Pessimistic all-slot mean vs e34 >= .04, vs v1 > 0, '
                                   'vs v1 CI95 lower > 0, two-sided exact family sign-flip p < .05/K. '
                                   'Select largest pessimistic vs-v1 mean; ties use candidate order. Otherwise no nomination.',
                              failure='Keep every scheduled slot. Missing candidate=0, missing comparator=1 for selection; '
                                      'also report complete cases and optimistic bounds. No retries, replacement or interim results. '
                                      'Resource trip stops the current unit; wait before next unstarted unit. '
                                      'Non-resource process error or deadline closes remaining units unstarted; no nomination.'),
               estimator=dict(method='analyze.paired_inference: equal home-family mean, 10000 family bootstrap resamples',
                              seed=2026110502),
               bindings={str(p): sha(p) for p in sorted(set(bound))})
    save(out / 'prereg.json', reg, True)
    (out / 'prereg.sha256').write_text(sha(out / 'prereg.json') + '\n')
    return dict(preregSha256=sha(out / 'prereg.json'), games=reg['plannedNewGames'])


def verify(out):
    out = Path(out)
    if sha(out / 'prereg.json') != (out / 'prereg.sha256').read_text().strip():
        raise ValueError('Preregistration changed')
    reg = load(out / 'prereg.json')
    for p, digest in reg['bindings'].items():
        if sha(p) != digest:
            raise ValueError('Bound input changed: ' + p)
    for c in reg['candidates']:
        if attempt.integrity(Path(c['run'])):
            raise ValueError('Candidate runtime/config integrity failure')
    return reg


def gate(resources):
    import psutil
    available = psutil.virtual_memory().available / 2**30
    cpu = psutil.cpu_percent(interval=1)
    reasons = []
    if available < resources['minimumAvailableGiB']:
        reasons.append('memory')
    if cpu >= resources['maximumCpuBusyPercent']:
        reasons.append('cpu')
    for pattern in resources['priorityJobs']:
        reasons.extend(attempt.tts_busy(pattern))
    # Priority compute processes receive exclusive admission; never signal them.
    for proc in psutil.process_iter(['pid', 'cmdline']):
        argv = proc.info['cmdline'] or []
        line = ' '.join(argv)
        worker = bool(argv) and Path(argv[0]).name.startswith(('python', 'node'))
        if worker and proc.info['pid'] != os.getpid() and any(s in line for s in resources['priorityProcessMarkers']):
            reasons.append('priority process')
    return dict(availableGiB=available, cpuBusyPercent=cpu, reasons=sorted(set(reasons)))


def stop_group(proc):
    """Only our own new-session process group; no other job is signalled."""
    try:
        os.killpg(proc.pid, signal.SIGCONT)
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def run(out):
    import fcntl
    out = Path(out).resolve()
    with (out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reg = verify(out)
        attempt.require_cpu_only()
        deadline = dt.datetime.fromisoformat(reg['resources']['stopByUtc']).timestamp()
        if (out / 'status.json').exists():
            raise RuntimeError('Already dispatched; no restart or rerun')
        save(out / 'status.json', dict(phase='WAIT_ADMISSION', preregSha256=sha(out / 'prereg.json')))
        while True:
            if time.time() >= deadline or (out / 'STOP').exists():
                save(out / 'status.json', dict(phase='DEADLINE_OR_STOP_UNSTARTED'))
                return
            g = gate(reg['resources'])
            if not g['reasons']:
                break
            save(out / 'status.json', dict(phase='WAIT_ADMISSION', gate=g, observedUtc=attempt.now()))
            time.sleep(30)
        # Typed identities are verified once before the first game, using the frozen campaign producer.
        import campaign
        identities = {c['name']: campaign.policy_identity('ensemble', c['manifest'], sha(c['manifest']))
                      for c in reg['candidates']}
        save(out / 'identities.json', identities, True)
        configs = {c['name']: load(Path(c['run']) / 'config.json') for c in reg['candidates']}
        for c in reg['candidates']:
            (Path(c['run']) / 'units').mkdir()
        total = sum(len(cfg['units']) for cfg in configs.values())
        completed = 0
        halted = False
        for index in range(max(len(cfg['units']) for cfg in configs.values())):
            for c in reg['candidates'][::1 if index % 2 == 0 else -1]:
                cfg, run_dir = configs[c['name']], Path(c['run'])
                if index >= len(cfg['units']):
                    continue
                unit = cfg['units'][index]
                receipt = run_dir / 'units' / (unit['unit'] + '.json')
                target = run_dir / 'units' / unit['unit']
                if receipt.exists() or target.exists():
                    raise RuntimeError('Started unit retained; never retry')
                while not halted:
                    halted = time.time() >= deadline or (out / 'STOP').exists()
                    g = gate(reg['resources'])
                    if halted or not g['reasons']:
                        break
                    save(out / 'status.json', dict(phase='WAIT_ADMISSION', unitsClosed=completed, totalUnits=total,
                                                   gate=g, observedUtc=attempt.now()))
                    time.sleep(30)
                if halted:
                    save(receipt, dict(phase='FAILED_RETAINED', reason='unstarted deadline/stop; no replacement'))
                    continue
                save(receipt, dict(phase='RUNNING', startedUtc=attempt.now()), True)
                proc = None
                yielded = False
                try:
                    with (run_dir / 'units' / (unit['unit'] + '.log')).open('x') as log:
                        proc = subprocess.Popen(attempt.unit_command(cfg, unit, target), cwd=cfg['nativeRoot'],
                                                env=os.environ | cfg['environment'], stdout=log,
                                                stderr=subprocess.STDOUT, start_new_session=True)
                        while proc.poll() is None:
                            g = gate(reg['resources'])
                            halted = time.time() >= deadline or (out / 'STOP').exists()
                            if halted or g['reasons']:
                                # Yield without a resumed game or changed timing semantics: retain this unit as failed.
                                stop_group(proc)
                                yielded = bool(g['reasons'])
                                break
                            save(out / 'status.json', dict(phase='RUNNING', candidate=c['name'], unit=unit['unit'],
                                                           unitsClosed=completed, totalUnits=total, gate=g,
                                                           observedUtc=attempt.now()))
                            time.sleep(5)
                finally:
                    if proc is not None:
                        stop_group(proc)
                    save(receipt, dict(phase='COMPLETE' if proc is not None and proc.returncode == 0 and not halted
                                       else 'FAILED_RETAINED', returncode=None if proc is None else proc.returncode,
                                       endedUtc=attempt.now(), resourceYield=yielded, guard=g))
                if proc.returncode != 0 and not yielded:
                    halted = True
                completed += 1
        for c in reg['candidates']:
            attempt.terminal(c['run'])
        save(out / 'terminal.json', dict(phase='CLOSED', stopped=halted, closedUtc=attempt.now(),
                                        preregSha256=sha(out / 'prereg.json')), True)
        score(out)


def results(run_dir):
    run_dir = Path(run_dir)
    cfg = load(run_dir / 'config.json')
    expected = {r['id']: r for r in load(run_dir / 'slots.json')}
    scores = {}
    for u in cfg['units']:
        for g in attempt.read_jsonl(run_dir / 'units' / u['unit'] / 'worker-0/games.jsonl'):
            if g['id'] not in expected or g['id'] in scores:
                raise ValueError('Duplicate or unscheduled result')
            r = expected[g['id']]
            if any(g['slot'].get(k) != r[k] for k in ('slot', 'home', 'families', 'models', 'policySeed')):
                raise ValueError('Result slot mismatch')
            scores[g['id']] = attempt.home_score(g, r)
    return {(r['slot'], r['arm']): (r['homeFamily'], scores.get(r['id'])) for r in expected.values()}


def comparison(candidate, control, seed):
    from analyze import paired_inference
    if set(candidate) != set(control) or any(candidate[k][0] != control[k][0] for k in candidate):
        raise ValueError('Paired slot/family mismatch')
    groups = {'complete': [], 'pessimistic': [], 'optimistic': []}
    missing = dict(candidate=0, control=0)
    for k in candidate:
        family, a = candidate[k]
        b = control[k][1]
        missing['candidate'] += a is None
        missing['control'] += b is None
        row = dict(family=family, slotID=k)
        if a is not None and b is not None:
            groups['complete'].append(dict(row, score=a - b))
        groups['pessimistic'].append(dict(row, score=(0 if a is None else a) - (1 if b is None else b)))
        groups['optimistic'].append(dict(row, score=(1 if a is None else a) - (0 if b is None else b)))
    return dict(missing=missing, **{k: paired_inference(v, 'score', seed=seed) for k, v in groups.items()})


def eligible(vs_base, vs_v1, count, complete):
    a, b = vs_base['pessimistic'], vs_v1['pessimistic']
    return bool(complete and a['mean'] is not None and a['mean'] >= .04 and b['mean'] is not None
                and b['mean'] > 0 and b['ci95'] and b['ci95'][0] > 0 and b['permutationP'] < .05 / count)


def score(out):
    out = Path(out)
    if not (out / 'terminal.json').exists():
        raise RuntimeError('NO_INTERIM_LOOK: whole screen must close')
    reg = verify(out)
    control = results(reg['reference'])
    controls = {arm: {k: v for (k, a), v in control.items() if a == arm} for arm in ('B0', 'B1')}
    report = []
    complete = not load(out / 'terminal.json')['stopped']
    for c in reg['candidates']:
        terminal = load(Path(c['run']) / 'terminal-receipt.json')
        if terminal['integrityProblems'] or terminal['configSha256'] != sha(Path(c['run']) / 'config.json'):
            raise ValueError('Terminal receipt integrity failure')
        candidate = {k: v for (k, a), v in results(c['run']).items() if a == 'B1'}
        comparisons = {a: comparison(candidate, b, reg['estimator']['seed']) for a, b in controls.items()}
        report.append(dict(name=c['name'], vsE34=comparisons['B0'], vsV1=comparisons['B1'],
                           states=terminal['statesByArm'], eligible=eligible(comparisons['B0'], comparisons['B1'],
                                                                          len(reg['candidates']), complete)))
    winners = [r for r in report if r['eligible']]
    winner = max(winners, key=lambda r: r['vsV1']['pessimistic']['mean'])['name'] if winners else None
    result = dict(schema='uu-ensemble-v2-development-result@1', developmentOnly=True, strengthClaim=False,
                  preregSha256=sha(out / 'prereg.json'), candidates=report, selected=winner,
                  decision='NOMINATE_FOR_FUTURE_TEST' if winner else 'NO_NOMINATION',
                  complete=complete, noAttemptLedgerOrLiveChange=True)
    save(out / 'score.json', result, True)
    save(out / 'status.json', dict(phase='CLOSED', decision=result['decision'], selected=winner))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'verify', 'run', 'score'])
    p.add_argument('path', type=Path)
    args = p.parse_args()
    result = globals()[args.action](args.path)
    if args.action in ('prepare', 'score'):
        print(json.dumps(result, indent=2))
