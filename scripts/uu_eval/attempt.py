"""Certification attempt controller: paired-slot layout, frozen runtime, local dispatch, ledger, blind monitor, close.

Registered design (the attempt registration, a private input): arms B0 = e34 vs e34 and B1 = candidate vs e34. Each
family pair gets 64 paired slots: 2 home rosters x 2 server seats x 16 replicates. A slot's two arms share teams, seat
and one policySeed, from which the simulator seed and both sides' policy streams derive (batch_collect.mts,
metamon-worker side_seed); slots have independent seeds. Pair order is sha256("SEED:pair-order:A|B") under the
registered seed. The home seat executes the advisor's displayed pick (displayed_pick.py; lead model at preview); the
opponent is e34 as every screen ran it (temperature-1 sample, lead-model lead).

Games run through the existing self-play runtime (batch_collect.py, purpose `certification`), frozen once by `runtime`
from a qualified base plus the anchored EDITS and the live advisor's worker/fork pin (ADDED); the source on PYTHONPATH
must be the live fork's tree. A started unit is never rerun; a failed or censored game stays
missing. `monitor` reports job health, missingness and manifest integrity and never reads a winner. `score` refuses
until the terminal receipt reconciles every scheduled game (no interim look). In production the ledger exposure is
recorded before the first game and the terminal event after reconciliation; qualification runs never touch a ledger.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

SEED = 2026110401
REPLICATES = 16  # x 2 home rosters x 2 seats = 64 slots per pair
SEATS = ('p1', 'p2')
ARMS = ('B0', 'B1')
HOME_B0, HOME_B1, OPPONENT = 'H34', 'CAND', 'O34'
# Canonical layout under a base directory (the project root for the real attempt, a scratch base for a rehearsal). The
# ledger is one global writer for every attempt (k is global); the ledger requires its imported history beside it.
LAYOUT = dict(rule='do/certification/attempt-01/campaign-rule.json', ledger='do/certification/attempts',
              history='do/certification/historical-uses-with-tensors.json')
TERMINAL_EVENTS = ('completed', 'failed', 'censored', 'withdrawn')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(path, value, exclusive=False):
    path = Path(path)
    if exclusive:
        with path.open('x') as stream:
            json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
        return path
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n'); tmp.replace(path)
    return path


def u31(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], 'big') >> 1


def pair_key(pair):
    a, b = sorted(pair)
    if a == b or '|' in a + b:
        raise ValueError('Two distinct family keys required')
    return f'{a}|{b}'


def order(pairs, seed=SEED):
    keys = [pair_key(p) for p in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate family pair')
    families = [f for k in keys for f in k.split('|')]
    if len(set(families)) != len(families):
        raise ValueError('Family pairs must be roster-disjoint')
    return sorted(keys, key=lambda k: hashlib.sha256(f'{seed}:pair-order:{k}'.encode()).hexdigest())


def layout(pairs, seed=SEED, replicates=REPLICATES, max_pairs=256, home_b1=HOME_B1):
    """Scheduled games in execution order: one pair at a time, both arms of a slot adjacent, first arm alternating."""
    if type(replicates) is not int or replicates < 1:
        raise ValueError('Positive replicate count required')
    rows = []
    for index, key in enumerate(order(pairs, seed)[:max_pairs]):
        a, b = key.split('|')
        for h, (home, away) in enumerate(((a, b), (b, a))):
            for seat in SEATS:
                other = 'p2' if seat == 'p1' else 'p1'
                for r in range(replicates):
                    slot = f'q{index:03d}-h{h}-{seat}-r{r:02d}'
                    policy_seed = u31(f'{seed}:slot:{key}:{home}:{seat}:{r}')
                    arms = ARMS if (h * 2 * replicates + SEATS.index(seat) * replicates + r) % 2 == 0 else ARMS[::-1]
                    for arm in arms:
                        rows.append(dict(id=f'{slot}-{arm}', slot=slot, arm=arm, pair=key, pairIndex=index, home=seat,
                                         homeFamily=home, policySeed=policy_seed,
                                         families={seat: home, other: away},
                                         models={seat: HOME_B0 if arm == 'B0' else home_b1, other: OPPONENT}))
    return rows


def units(rows, size, arms=ARMS):
    """Contiguous units of whole slots (every arm of a slot always in one unit)."""
    if size < len(arms) or size % len(arms):
        raise ValueError('Unit size must be a multiple of the arm count')
    out = [rows[i:i + size] for i in range(0, len(rows), size)]
    for unit in out:
        slots = {}
        for row in unit:
            slots.setdefault(row['slot'], []).append(row['arm'])
        if any(sorted(v) != sorted(arms) for v in slots.values()):
            raise ValueError('A unit must hold every arm of each slot exactly once')
    return out


def home_score(game, slot):
    """Home terminal score W/T/L = 1/0.5/0 from the official winner; None = missing (failed or censored)."""
    if game['id'] != slot['id']:
        raise ValueError('Game/slot mismatch')
    if (game['status'] != 'completed' or game['errors'] or game['fallbacks'] or game.get('censored')
            or game['winner'] not in ('p1', 'p2', None)):
        return None
    return .5 if game['winner'] is None else float(game['winner'] == slot['home'])


def slot_scores(rows, scores):
    """{pair: [(B0, B1), ...]} of exact home scores in schedule order; None marks a missing arm."""
    exact = lambda v: None if v is None else Fraction(v).limit_denominator(2)
    slots = {}
    for row in rows:
        slots.setdefault(row['pair'], {}).setdefault(row['slot'], {})[row['arm']] = exact(scores.get(row['id']))
    return {pair: [(s['B0'], s['B1']) for s in by.values()] for pair, by in slots.items()}


# ---- frozen runtime -------------------------------------------------------------------------------------------------

EDITS = {
    'scripts/uu_selfplay/candidate_worker.py': [
        ('WORKER_SHA = "0c93ba2bcdf7e7f8a9d32800ed87adf48a6d1ad50a5e53c307a7e6910f63f2ad"',
         'WORKER_SHA = json.loads((WORKER.parent / "uu_selfplay/source-pins.json").read_text())["worker"]["sha256"]')],
    'scripts/uu_selfplay/batch_server.py': [
        ('        if purpose not in ("selfplay","progress"):raise ValueError("Unknown replay purpose")',
         '        if purpose not in ("selfplay","progress","certification"):raise ValueError("Unknown replay purpose")'),
        ('        if trace is not None:\n            from format_alias import install_trace',
         '        if spec is not None and spec.get("pick") is not None:\n'
         '            if spec["pick"]!="displayed":raise ValueError("Unknown pick rule")\n'
         '            from displayed_pick import install as install_pick\n'
         '            install_pick(self.policy)\n'
         '        if trace is not None:\n            from format_alias import install_trace'),
        ('("piles" if self.purpose=="selfplay" else "progress-replays")',
         '{"selfplay":"piles","progress":"progress-replays","certification":"certification-replays"}[self.purpose]'),
        ('    p.add_argument("--purpose",choices=["selfplay","progress"],default="selfplay")',
         '    p.add_argument("--purpose",choices=["selfplay","progress","certification"],default="selfplay")')],
    'scripts/uu_selfplay/batch_collect.py': [
        ('"scripts/uu_selfplay/actor_ensemble.py",', '"scripts/uu_selfplay/actor_ensemble.py","scripts/uu_selfplay/displayed_pick.py",'),
        ('    p.add_argument("--purpose",choices=["selfplay","progress"],default="selfplay")',
         '    p.add_argument("--purpose",choices=["selfplay","progress","certification"],default="selfplay")\n'
         '    p.add_argument("--certification-slots",type=Path,help="explicit paired certification slots of the block")\n'
         '    p.add_argument("--server-max-batch",type=int,help="shared-policy batch bound (1: sequential forwards)")'),
        ('    if collection_slots is not None:\n        validate_collection_slots(collection_slots,',
         '    certification_slots = certification_bytes = None\n'
         '    if a.purpose=="certification":\n'
         '        block = json.loads(a.panel.read_bytes())\n'
         '        if (block.get("schema")!="uu-certification-block@1" or not a.certification_slots or collection_slots is not None\n'
         '                or a.progress_slots or a.temperatures!=[1.] or a.progress_censor_max_fraction is not None):\n'
         '            raise ValueError("Certification needs its block, explicit slots and temperature 1")\n'
         '        certification_bytes = a.certification_slots.read_bytes()\n'
         '        certification_slots = validate_collection_slots(json.loads(certification_bytes),\n'
         '            {r["family"] for r in block["families"]}, set(names))\n'
         '        a.games = len(certification_slots)\n'
         '    elif a.certification_slots:raise ValueError("Certification slots need the certification purpose")\n'
         '    if a.server_max_batch is not None and not 1<=a.server_max_batch<=64:raise ValueError("Server batch 1..64")\n'
         '    if collection_slots is not None:\n        validate_collection_slots(collection_slots,'),
        ('        retained.append(out/"collection-slots.json")\n',
         '        retained.append(out/"collection-slots.json")\n'
         '    if certification_bytes is not None:\n'
         '        (out/"certification-slots.json").write_bytes(certification_bytes)\n'
         '        retained.append(out/"certification-slots.json")\n'),
        ('    job["matchTimeoutMs"] = a.match_timeout_ms\n',
         '    if certification_slots is not None:\n'
         '        job.update(certificationSlots=certification_slots,\n'
         '                   certificationSlotsSha256=hashlib.sha256(certification_bytes).hexdigest())\n'
         '    job["matchTimeoutMs"] = a.match_timeout_ms\n'),
        ('"--max-batch",str(min(64,total_concurrency*2))', '"--max-batch",str(a.server_max_batch or min(64,total_concurrency*2))'),
        ('                    elif closed.get("failedPOVs",0):raise RuntimeError("Shared worker rejected a completed game POV")',
         '                    elif a.purpose=="certification":\n'
         '                        # Failed games are recorded data (missing arms); every started session must have closed.\n'
         '                        drained = (len(shard_statistics)==len(shards) and closed.get("active",1)==0\n'
         '                                   and closed.get("connections")==closed.get("completedPOVs",0)+closed.get("failedPOVs",0))\n'
         '                    elif closed.get("failedPOVs",0):raise RuntimeError("Shared worker rejected a completed game POV")')],
    'scripts/uu_selfplay/batch_collect.mts': [
        ("if (panel.schema !== 'uu-progress-panel@1' || panel.certification !== false) throw new Error('Progress panel required');\n"
         "const forbidden = new Set([...panel.progress.map((f: any) => f.family), ...panel.excludedCertificationFamilies]);\n"
         "if (panel.collection.some((f: any) => forbidden.has(f.family))) throw new Error('Training family leakage');\n"
         "if (!['selfplay','progress'].includes(job.purpose)) throw new Error('Explicit replay purpose required');",
         "const certification = job.purpose === 'certification';\n"
         "if (certification ? panel.schema !== 'uu-certification-block@1' || !Array.isArray(panel.families) || typeof panel.teamRoot !== 'string'\n"
         "    : panel.schema !== 'uu-progress-panel@1' || panel.certification !== false) throw new Error('Progress panel or certification block required');\n"
         "if (!certification) {\n"
         "  const forbidden = new Set([...panel.progress.map((f: any) => f.family), ...panel.excludedCertificationFamilies]);\n"
         "  if (panel.collection.some((f: any) => forbidden.has(f.family))) throw new Error('Training family leakage');\n"
         "}\n"
         "if (!['selfplay','progress','certification'].includes(job.purpose)) throw new Error('Explicit replay purpose required');"),
        ("const explicitSlots = job.purpose === 'progress' ? job.progressSlots : job.collectionSlots;",
         "const explicitSlots = job.purpose === 'progress' ? job.progressSlots : certification ? job.certificationSlots : job.collectionSlots;\n"
         "if (certification && !explicitSlots) throw new Error('Certification slots required');"),
        ("const records = job.purpose==='progress' ? panel.progress : panel.collection;",
         "const records = certification ? panel.families : job.purpose==='progress' ? panel.progress : panel.collection;\n"
         "const teamRoot = path.resolve(job.pool, certification ? panel.teamRoot : 'teams/uu_train_v1');\n"
         "if (!teamRoot.startsWith(path.resolve(job.pool) + path.sep)) throw new Error('Team root outside the pool');"),
        ("  if (!file.startsWith(path.resolve(job.pool, 'teams/uu_train_v1') + path.sep)) throw new Error('Public train teams only');",
         "  if (!file.startsWith(teamRoot + path.sep)) throw new Error(certification ? 'Declared block teams only' : 'Public train teams only');"),
        ("let next = 0, completed = 0, failed = 0, censored = 0;", "let next = 0, completed = 0, failed = 0, censored = 0, consecutive = 0;"),
        ("    const censor = Boolean(job.progressCensoring && result.status==='truncated'",
         "    const censor = Boolean((job.progressCensoring || certification) && result.status==='truncated'"),
        ("    if (!ok && !censor) abort.abort(new Error('Retained failed game; stop pilot for diagnosis'));",
         "    if (certification) {\n"
         "      // A failed game is a missing arm, never replaced; three in a row is an infrastructure stop.\n"
         "      consecutive = ok || censor ? 0 : consecutive + 1;\n"
         "      if (consecutive >= 3) abort.abort(new Error('Three consecutive failed games; unstarted games stay missing'));\n"
         "    } else if (!ok && !censor) abort.abort(new Error('Retained failed game; stop pilot for diagnosis'));"),
        ("process.exitCode = failed ? 1 : 0;", "process.exitCode = failed && (!certification || abort.signal.aborted) ? 1 : 0;")]}
# The live advisor's worker, its fork pin and the shared observation module replace the base runtime's copies, so every
# seat decodes, observes (including Kakuna's reward in the rl2 input) and checks legality exactly as the advisor does.
ADDED = ['scripts/uu_selfplay/displayed_pick.py', 'scripts/metamon-worker.py', 'scripts/metamon_port/common.py',
         'scripts/metamon_port/lead_model.py', 'scripts/uu_selfplay/source-pins.json']


def build_runtime(base, base_manifest, target, project):
    """Copy a qualified runtime byte-checked against its manifest, apply EDITS once each, add ADDED files."""
    target = Path(target)
    if target.exists():
        raise FileExistsError('A frozen runtime is never rebuilt in place')
    manifest = json.loads(Path(base_manifest).read_bytes())
    for rel, digest in manifest.items():
        if sha(Path(base) / rel) != digest:
            raise ValueError(f'Base runtime drift: {rel}')
        (target / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(base) / rel, target / rel)
    for rel, edits in EDITS.items():
        text = (target / rel).read_text()
        for old, new in edits:
            if text.count(old) != 1:
                raise ValueError(f'Edit anchor not unique in {rel}: {old[:60]!r}')
            text = text.replace(old, new)
        (target / rel).write_text(text)
    for rel in ADDED:
        shutil.copyfile(Path(project) / rel, target / rel)
    result = {str(p.relative_to(target)): sha(p) for p in sorted(target.rglob('*')) if p.is_file() and not p.is_symlink()}
    dump(target.parent / 'runtime-manifest.json', result)
    return result


# ---- dispatch, monitor, close ---------------------------------------------------------------------------------------

def read_jsonl(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def integrity(run):
    cfg = json.loads((run / 'config.json').read_bytes())
    problems = [name for name, digest in cfg['manifests'].items() if sha(Path(cfg['paths'][name])) != digest]
    bound = cfg['unitSlots']  # the executable per-unit schedules, each byte-bound at configuration
    if set(bound) != {u['unit'] for u in cfg['units']}:
        problems.append('unitSlots:set')
    problems += [f'unitSlots:{u}' for u, digest in sorted(bound.items())
                 if sha(Path(cfg['paths']['unitSlots']) / f'{u}.json') != digest]
    runtime = json.loads(Path(cfg['paths']['runtimeManifest']).read_bytes())
    root = Path(cfg['paths']['runtime'])
    problems += [f'runtime:{rel}' for rel, digest in runtime.items() if sha(root / rel) != digest]
    return problems


MISSING_ALARM = 0.0025  # combined failed + censored over games scheduled to date


def game_states(path):
    """Status-only projection of one unit's game records: (ok, censored) per game. No id, arm, winner or score."""
    for g in read_jsonl(path):
        yield (g['status'] == 'completed' and not g['errors'] and not g['fallbacks'] and not g.get('censored'),
               bool(g.get('censored')))


def unit_report(run, unit):
    path = Path(run) / 'units' / f"{unit['unit']}.json"
    return json.loads(path.read_bytes()) if path.exists() else {'phase': 'PENDING'}


FINISHED = ('COMPLETE', 'FAILED_RETAINED')


def monitor(run):
    """Job health, combined missingness and manifest integrity. It never loads arm labels, game ids or outcomes, so it
    cannot split missingness by arm or read a score."""
    run = Path(run)
    cfg = json.loads((run / 'config.json').read_bytes())
    phases, scheduled_to_date, completed, missing = {}, 0, 0, 0
    for unit in cfg['units']:
        report = unit_report(run, unit)
        phases[report['phase']] = phases.get(report['phase'], 0) + 1
        states = list(game_states(run / 'units' / unit['unit'] / 'worker-0/games.jsonl'))
        ok = sum(s[0] for s in states)
        if report['phase'] in FINISHED:  # every scheduled game of a finished unit is either terminal or missing
            scheduled_to_date += unit['games']; completed += ok; missing += unit['games'] - ok
        else:  # a running unit counts the games recorded so far
            scheduled_to_date += len(states); completed += ok; missing += len(states) - ok
    rate = missing / scheduled_to_date if scheduled_to_date else 0.
    return dict(schema='uu-certification-monitor@2', observedUtc=now(), outcomeBlind=True, armBlind=True,
                scheduled=sum(u['games'] for u in cfg['units']), scheduledToDate=scheduled_to_date, completed=completed,
                missing=missing, missingRate=rate, alarmThreshold=MISSING_ALARM, overThreshold=rate > MISSING_ALARM,
                unitPhases=phases, integrityProblems=integrity(run))


def unit_command(cfg, unit, out):
    p = cfg['paths']
    return [cfg['python'], str(Path(p['runtime']) / 'scripts/uu_selfplay/batch_collect.py'), '--out', str(out),
            '--checkpoint', p['e34'], '--source', p['source'], '--panel', p['block'], '--pool', p['pool'],
            '--policies', p['policies'], '--focal', cfg['focal'], '--baseline', HOME_B0, '--purpose', 'certification',
            '--certification-slots', str(Path(p['unitSlots']) / f"{unit['unit']}.json"), '--decision-trace',
            '--temperatures', '1', '--concurrency', '1', '--simulator-workers', '1', '--backend', 'torch-cpu',
            '--node-modules', p['nodeModules'], '--retain-all-traces', '--cleanup-deadline-ms', '5000',
            '--match-timeout-ms', str(cfg['matchTimeoutMs']), '--lead-checkpoint', p['lead'],
            '--lead-sha256', cfg['manifests']['lead'], '--server-max-batch', '1']


TTS_TERMINAL = {'succeeded', 'failed', 'cancelled', 'canceled', 'expired', 'rejected'}


def tts_busy(pattern):
    """Read-aloud job files that are not terminal. Kept for the screens that bind this job-file glob; the attempt
    controller gates on broker_busy."""
    import glob
    busy = []
    for path in glob.glob(pattern or ''):
        try:
            state = json.loads(Path(path).read_bytes()).get('state')
        except (OSError, ValueError):
            state = 'unreadable'
        if state not in TTS_TERMINAL:
            busy.append(f'{Path(path).name}:{state}')
    return busy


BROKER_ACTIVE = {'starting', 'loading', 'busy', 'cancelling'}


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, TypeError, ValueError):
        return False
    return True


def processes(proc_root='/proc'):
    """(pid, argv list) for every readable process (Linux /proc)."""
    for d in Path(proc_root).iterdir():
        if d.name.isdigit():
            try:
                yield int(d.name), (d / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            except OSError:
                continue


def gpu_compute_pids():
    """PIDs holding a GPU compute context; a failed query is reported, never read as idle."""
    try:
        r = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode:
        return None
    return [int(x) for x in r.stdout.split() if x.strip().isdigit()]


def broker_busy(resources, proc_root='/proc', gpu=gpu_compute_pids):
    """Why the device's own broker work has priority over a unit start (TTS first).
    Read-aloud worker: its published lifecycle state (`readaloudStatus`). Host-side broker runtimes (STT, text
    prep, OCR, music): any process whose argv names a `brokerRuntimeMarkers` entry. Containerized heavy runtimes:
    any GPU compute process in a docker cgroup (attempt 1 has no GPU work). A broker runtime is a process whose program
    (argv[0] or argv[1]) starts with a marker, so a shell that merely mentions a path is not one. Unreadable evidence
    holds the start."""
    reasons = []
    status = resources.get('readaloudStatus')
    if status and Path(status).exists():
        try:
            s = json.loads(Path(status).read_bytes())
            if s.get('state') in BROKER_ACTIVE and pid_alive(s.get('pid')):
                reasons.append(f"read-aloud {s['state']}")
        except (OSError, ValueError, AttributeError):
            reasons.append('read-aloud status unreadable')
    markers = resources.get('brokerRuntimeMarkers', [])
    if markers:
        reasons += [f'broker runtime {pid}' for pid, argv in processes(proc_root)
                    if any(a.startswith(m) for a in argv[:2] for m in markers)]
    if resources.get('containerGpuYield'):
        pids = gpu()
        if pids is None:
            reasons.append('GPU query failed')
        else:
            for pid in pids:
                try:
                    if 'docker' in (Path(proc_root) / str(pid) / 'cgroup').read_text():
                        reasons.append(f'container GPU runtime {pid}')
                except OSError:
                    continue
    return reasons


def exclusive_jobs(resources, proc_root='/proc'):
    """Live processes of jobs registered as exclusive of the attempt (`exclusiveOf` argv markers)."""
    markers = resources.get('exclusiveOf', [])
    if not markers:
        return []
    found = []
    for pid, argv in processes(proc_root):
        cmd = ' '.join(argv)
        if any(m in cmd for m in markers):  # anywhere in argv: wrappers and children count, a false hit only refuses
            found.append(f'{pid}:{cmd[:120]}')
    return found


def admission_floor(cfg):
    """MemAvailable a unit start needs. A map keyed by lane count follows the run's locked lanes, so the
    lane decision is made once, at configure; a lane count the map lacks is refused."""
    floor = cfg['resources']['minimumAvailableGiB']
    if not isinstance(floor, dict):
        return floor
    if str(cfg['lanes']) not in floor:
        raise ValueError(f"No admission floor for {cfg['lanes']} lanes")
    return floor[str(cfg['lanes'])]


def stop_owned(proc, grace):
    """Stop a unit's whole workload, not just its supervisor: the collector's process group and every descendant it
    started (a detached client has its own group), SIGTERM first, SIGKILL after `grace` seconds. Descendants are
    snapshotted while the tree is still intact. Returns the owned processes still alive afterwards (empty on success)."""
    import signal
    import psutil
    def tree(roots):
        found = []
        for r in roots:
            try:found += [r] + r.children(recursive=True)
            except psutil.NoSuchProcess:pass
        return list({q.pid: q for q in found}.values())
    try:owned = tree([psutil.Process(proc.pid)])
    except psutil.NoSuchProcess:owned = []
    for sig, method in ((signal.SIGTERM, 'terminate'), (signal.SIGKILL, 'kill')):
        try:os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):pass
        for q in owned:
            try:getattr(q, method)()
            except psutil.NoSuchProcess:pass
        try:proc.wait(grace if sig == signal.SIGTERM else 10)
        except subprocess.TimeoutExpired:pass
        _, alive = psutil.wait_procs(owned, timeout=grace if sig == signal.SIGTERM else 10)
        if not alive:return []
        owned = tree(alive)  # anything the survivors started during teardown
    return [q.pid for q in owned if q.is_running()]


def run_unit(run, cfg, unit, lane, stop):
    path = run / 'units' / f"{unit['unit']}.json"
    out = run / 'units' / unit['unit']
    if out.exists() or (path.exists() and json.loads(path.read_bytes())['phase'] != 'UNSTARTED_STOPPED'):
        raise RuntimeError(f"{unit['unit']}: started unit retained; never rerun")
    floor = admission_floor(cfg)
    report = dict(unit=unit['unit'], lane=lane, phase='WAIT_MEMORY', games=unit['games'])
    dump(path, report)
    while True:
        if stop.is_set() or (run / 'STOP').exists():
            dump(path, report | dict(phase='UNSTARTED_STOPPED'))
            return None
        busy = broker_busy(cfg['resources']) + exclusive_jobs(cfg['resources'])
        if available_gib() >= floor and not busy:
            break
        dump(path, report | dict(phase='WAIT_MEMORY_OR_BROKER', availableGiB=round(available_gib(), 2), busy=busy[:5]))
        time.sleep(30)
    slot_file = Path(cfg['paths']['unitSlots']) / f"{unit['unit']}.json"
    if sha(slot_file) != cfg['unitSlots'][unit['unit']]:
        dump(path, report | dict(phase='UNSTARTED_STOPPED', refused='unit-slot file differs from its configured binding'))
        raise RuntimeError(f"{unit['unit']}: unit-slot file differs from its configured binding; not launched")
    started = time.time()
    dump(path, report | dict(phase='RUNNING', startedUtc=now()))
    survivors, poll = None, cfg['resources'].get('pollSeconds', 5)
    with (run / 'units' / f"{unit['unit']}.log").open('x') as log:
        proc = subprocess.Popen(unit_command(cfg, unit, out), cwd=cfg['nativeRoot'], stdout=log, stderr=subprocess.STDOUT,
                                env=os.environ | cfg['environment'], start_new_session=True)
        try:
            while proc.poll() is None:
                if available_gib() < cfg['resources']['stopBelowAvailableGiB'] or (run / 'STOP').exists():
                    survivors = stop_owned(proc, cfg['resources'].get('stopGraceSeconds', 60))
                    break
                time.sleep(poll)
        except BaseException:
            if proc.poll() is None:stop_owned(proc, cfg['resources'].get('stopGraceSeconds', 60))
            raise
    # The unit's phase is written only after its workload is gone (or the survivors are named and the lane fails).
    done = dict(phase='COMPLETE' if proc.returncode == 0 else 'FAILED_RETAINED', returncode=proc.returncode,
                startedUtc=datetime.datetime.fromtimestamp(started, datetime.timezone.utc).isoformat(), endedUtc=now(),
                seconds=time.time() - started, loadAverage=os.getloadavg())
    if survivors:done['ownedSurvivors'] = survivors
    dump(path, report | done)
    if survivors:raise RuntimeError(f"{unit['unit']}: {len(survivors)} owned process(es) survived the stop: {survivors[:5]}")
    return done


def available_gib():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) / 2**20
    raise RuntimeError('MemAvailable unavailable')


def require_cpu_only():
    if os.nice(0) < 19 or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU-only at nice 19 required')


def receipts(run_dir, kind):
    return sorted((Path(run_dir) / kind).glob({'alarms': 'alarm', 'fixes': 'fix'}[kind] + '-*.json'))


def acknowledged(run_dir):
    """Missing games already covered by a recorded fix; every alarm must have its fix before a resume."""
    alarms, fixes = receipts(run_dir, 'alarms'), receipts(run_dir, 'fixes')
    bound = {json.loads(f.read_bytes())['alarmSha256'] for f in fixes}
    if any(sha(a) not in bound for a in alarms):
        raise RuntimeError('An alarm has no recorded fix: record-fix before resume')
    return max([json.loads(a.read_bytes())['atPause']['missing'] for a in alarms], default=0)


def execution_identities(cfg):
    """The source tree and simulator digest of the inputs this host will execute, by the preview gate's own rules."""
    import importlib.util
    def rule(path, name):
        spec = importlib.util.spec_from_file_location(f'attempt_identity_{name}', path);module = importlib.util.module_from_spec(spec)
        saved = list(sys.path);spec.loader.exec_module(module);sys.path[:] = saved
        return getattr(module, name)
    here = Path(__file__).resolve().parent
    tree = rule(here.parents[1] / 'vendor/metamon/assemble.py', 'tree')(Path(cfg['paths']['source']))[0]
    simulator = rule(here.parent / 'uu_selfplay/cert_supply.py', 'package_digest')(Path(cfg['paths']['nodeModules']) / 'pokemon-showdown')
    return dict(sourceTreeSha256=tree, simulatorDigest=simulator)


def run(run_dir, resume=False):
    """Dispatch units in registered order. At every unit boundary the combined missingness alarm and the
    unit's own result are checked; a fire pauses dispatch (lanes finish their started unit), writes an alarm receipt
    and returns without a terminal receipt. Only `resume`, after `record-fix`, continues the same schedule."""
    run_dir = Path(run_dir).resolve()
    cfg = json.loads((run_dir / 'config.json').read_bytes())
    require_cpu_only()
    problems = integrity(run_dir)
    if problems:
        raise RuntimeError(f'Manifest integrity: {problems[:5]}')
    live = exclusive_jobs(cfg['resources'])
    if live:
        raise RuntimeError(f'Exclusive jobs still live; dispatch refused: {live[:3]}')
    if cfg['mode'] == 'production' or cfg.get('identities') is not None:
        found = execution_identities(cfg)
        if found != cfg['identities']:
            raise RuntimeError(f"Execution inputs differ from the preview-gated ones: {found} != {cfg['identities']}")
    if cfg['mode'] == 'production':
        require_exposure(cfg)  # before any candidate game
    elif cfg['mode'] != 'qualification' or cfg.get('ledger') is not None:
        raise ValueError('Qualification runs never touch a ledger')
    (run_dir / 'units').mkdir(exist_ok=True)
    reports = {u['unit']: unit_report(run_dir, u) for u in cfg['units']}
    started = [u for u, r in reports.items() if r['phase'] not in ('PENDING', 'UNSTARTED_STOPPED')]
    if (run_dir / 'terminal-receipt.json').exists():
        raise RuntimeError('Run is terminal')
    if resume:
        if not receipts(run_dir, 'alarms'):
            raise RuntimeError('Nothing to resume: no alarm receipt')
        baseline = acknowledged(run_dir)
    else:
        if started or receipts(run_dir, 'alarms'):
            raise RuntimeError('Run already started: use record-fix and resume, never a fresh dispatch')
        baseline = 0
    # The same registered schedule in its registered order; a started unit (and every game in it) is never redone.
    queue = [u for u in cfg['units'] if u['unit'] not in started and not (run_dir / 'units' / u['unit']).exists()]
    lock, stop, fired = threading.Lock(), threading.Event(), []
    status = lambda **kw: dump(run_dir / 'status.json', monitor(run_dir) | dict(pid=os.getpid()) | kw)
    status(phase='RUNNING')

    def lane(index):
        while not stop.is_set():
            with lock:
                if not queue:
                    return
                unit = queue.pop(0)
            try:
                result = run_unit(run_dir, cfg, unit, index, stop)
            except BaseException:
                stop.set(); raise
            with lock:
                m = monitor(run_dir)
                reasons = ([f"unit {unit['unit']} {result['phase']}"] if result is not None and result['phase'] != 'COMPLETE' else [])
                if m['overThreshold'] and m['missing'] > baseline:
                    reasons.append(f"combined missing rate {m['missing']}/{m['scheduledToDate']} > {MISSING_ALARM}")
                if reasons:
                    fired.append(dict(atFire=m, reasons=reasons)); stop.set()  # pause at the unit boundary
                status(phase='PAUSING' if fired else 'RUNNING')
    with ThreadPoolExecutor(cfg['lanes']) as pool:
        futures = [pool.submit(lane, i) for i in range(cfg['lanes'])]
        errors = [f.exception() for f in futures]
    if fired or any(errors):
        (run_dir / 'alarms').mkdir(exist_ok=True)
        path = run_dir / 'alarms' / f'alarm-{len(receipts(run_dir, "alarms")) + 1:02d}.json'
        dump(path, dict(schema='uu-certification-alarm@1', firedUtc=now(), fires=fired, atPause=monitor(run_dir),
                        laneErrors=[repr(e) for e in errors if e], rule='missingnessAlarm',
                        next='diagnose from logs, guards and receipts only; then record-fix; then resume'), exclusive=True)
        status(phase='PAUSED_ALARM', alarmReceiptSha256=sha(path))
        return 3
    if any(unit_report(run_dir, u)['phase'] not in FINISHED for u in cfg['units']):
        status(phase='STOPPED_UNSCHEDULED_UNITS_REMAIN')  # e.g. a STOP marker before a unit started
        return 1
    receipt = terminal(run_dir)
    status(phase='TERMINAL', terminalReceiptSha256=sha(receipt))
    return 0


def record_fix(run_dir, alarm, cause, fix, evidence):
    """Bind one alarm to its infrastructure cause, the fix and evidence files (never outcomes)."""
    run_dir, alarm = Path(run_dir), Path(alarm)
    if alarm.resolve() not in [a.resolve() for a in receipts(run_dir, 'alarms')] or not cause or not fix:
        raise ValueError('An existing alarm receipt, a cause and a fix are required')
    if sha(alarm) in {json.loads(f.read_bytes())['alarmSha256'] for f in receipts(run_dir, 'fixes')}:
        raise ValueError('This alarm already has a recorded fix')
    (run_dir / 'fixes').mkdir(exist_ok=True)
    path = run_dir / 'fixes' / f'fix-{len(receipts(run_dir, "fixes")) + 1:02d}.json'
    return dump(path, dict(schema='uu-certification-fix@1', recordedUtc=now(), alarm=str(alarm), alarmSha256=sha(alarm),
                           cause=cause, fix=fix, evidence={str(e): sha(e) for e in evidence}), exclusive=True)


def final_missingness(receipt):
    """Decision-report line: the final combined missing rate and whether the <= 0.25% power condition held."""
    rows = json.loads(Path(receipt).read_bytes())['rows']
    missing = sum(r['state'] != 'TERMINAL' for r in rows)
    rate = missing / len(rows)
    held = rate <= MISSING_ALARM
    return dict(missing=missing, scheduled=len(rows), rate=rate, threshold=MISSING_ALARM, powerConditionHeld=held,
                statement=f"Final combined missing rate {missing}/{len(rows)} = {rate:.4%}; the <=0.25% power condition "
                          + ('held.' if held else 'did not hold: report the qualified power at this rate from the inference '
                                              'table; the validity bound is unaffected.'))


def execution_mismatches(record, slot, policies):
    """Fields of a started or finished game record that differ from its declared slot: the slot row itself (started
    records carry it), the policy seed, both seats' families, and each seat's actor name and weights."""
    bad = []
    if 'slot' in record and record['slot'] != slot:bad.append('slot')
    if record.get('policySeed') != slot['policySeed']:bad.append('policySeed')
    if record.get('families') != slot['families']:bad.append('families')
    actors = record.get('actors') or {}
    for side, name in slot['models'].items():
        actor = actors.get(side) or {}
        if actor.get('name') != name or actor.get('sha256') != policies.get(name):bad.append(f'actor:{side}')
    return bad


def terminal(run_dir):
    """Reconcile every scheduled game against a terminal record or an explicit missing state."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / 'config.json').read_bytes())
    if any(unit_report(run_dir, u)['phase'] not in FINISHED for u in cfg['units']):
        raise RuntimeError('Every unit must have finished: a paused or running attempt has no terminal receipt')
    schedule = json.loads(Path(cfg['paths']['slots']).read_bytes())
    policies = {m['name']: m['sha256'] for m in json.loads(Path(cfg['paths']['policies']).read_bytes())}
    declared = {r['id']: r for r in schedule}
    records, starts, mismatched = {}, set(), []
    for unit in cfg['units']:
        for kind in ('games.jsonl', 'games-started.jsonl'):
            for g in read_jsonl(run_dir / 'units' / unit['unit'] / 'worker-0' / kind):
                if g['id'] in declared:
                    mismatched += [f"execution:{g['id']}:{kind.split('.')[0]}:{f}" for f in execution_mismatches(g, declared[g['id']], policies)]
        for g in read_jsonl(run_dir / 'units' / unit['unit'] / 'worker-0/games.jsonl'):
            if g['id'] in records:
                raise ValueError('Duplicate terminal record')
            records[g['id']] = g
        starts |= {g['id'] for g in read_jsonl(run_dir / 'units' / unit['unit'] / 'worker-0/games-started.jsonl')}
    rows = []
    for slot in schedule:
        g = records.get(slot['id'])
        state = ('UNSTARTED' if slot['id'] not in starts else 'STARTED_NO_RECORD' if g is None
                 else 'CENSORED' if g.get('censored') else 'TERMINAL' if home_score(g, slot) is not None else 'FAILED')
        rows.append(dict(id=slot['id'], arm=slot['arm'], state=state))
    if set(records) - {r['id'] for r in schedule}:
        raise ValueError('Unscheduled game record')
    states = {}
    for r in rows:
        states.setdefault(r['arm'], {}).setdefault(r['state'], 0)
        states[r['arm']][r['state']] += 1
    path = run_dir / 'terminal-receipt.json'
    dump(path, dict(schema='uu-certification-terminal@2', closedUtc=now(), scheduled=len(schedule), statesByArm=states,
                    rows=rows, configSha256=sha(run_dir / 'config.json'), scheduleSha256=sha(cfg['paths']['slots']),
                    files=outcome_files(run_dir, cfg), integrityProblems=integrity(run_dir) + mismatched),
         exclusive=True)
    return path


def outcome_files(run_dir, cfg):
    """The hash of every per-unit record file the terminal receipt closes over; scoring reads only these bytes."""
    files = {}
    for unit in cfg['units']:
        for name in ('games.jsonl', 'games-started.jsonl'):
            rel = f"units/{unit['unit']}/worker-0/{name}"
            if (run_dir / rel).exists():
                files[rel] = sha(run_dir / rel)
    return files


def locked_critical(run_dir, cfg, critical, lock_receipt):
    """Qualification runs take an explicit critical; a production run scores only at its own locked rule's value."""
    if cfg.get('mode') != 'production':
        if critical is None or lock_receipt is not None:
            raise ValueError('A qualification run is scored at an explicit critical value')
        return critical
    if critical is not None or lock_receipt is None:
        raise ValueError('A production run is scored only at its lock receipt\'s critical value; no override')
    lock_ = json.loads(Path(lock_receipt).read_bytes())
    rule_path = Path(lock_['rule']['path'])
    if (lock_['result'] != 'LOCKED' or str(rule_path) != cfg['ledger']['rule'] or sha(rule_path) != lock_['rule']['sha256']
            or (Path(lock_['block']['path']).parent / 'run').resolve() != run_dir.resolve()):
        raise ValueError('The lock receipt does not belong to this run')
    value = json.loads(rule_path.read_bytes())['criticalValue']
    if value != lock_['criticalValue']:
        raise ValueError('The lock receipt and its rule disagree on the critical value')
    return Fraction(value)


def score(run_dir, critical=None, lock_receipt=None):
    """The registered estimate; only after the terminal receipt reconciles every scheduled game and still binds its bytes."""
    run_dir = Path(run_dir)
    if not (run_dir / 'terminal-receipt.json').exists():
        raise RuntimeError('NO_INTERIM_LOOK: terminal receipt required before any outcome is read')
    cfg = json.loads((run_dir / 'config.json').read_bytes())
    critical = locked_critical(run_dir, cfg, critical, lock_receipt)
    schedule, scores, receipt = scored(run_dir)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import campaign_inference  # the registered estimator; this controller only supplies the scored slots
    pairs = slot_scores(schedule, scores)
    size = len(next(iter(pairs.values())))
    return dict(inference=campaign_inference.bounds(pairs, critical, slots_per_pair=size),
                missingness=final_missingness(receipt), terminalReceiptSha256=sha(receipt))


def scored(run_dir):
    """(schedule, {game id: home score or None}, terminal receipt path), read only after the terminal receipt reconciles
    every scheduled game and still binds the config, schedule and every per-unit record file."""
    run_dir = Path(run_dir)
    receipt = run_dir / 'terminal-receipt.json'
    if not receipt.exists():
        raise RuntimeError('NO_INTERIM_LOOK: terminal receipt required before any outcome is read')
    cfg = json.loads((run_dir / 'config.json').read_bytes())
    closed = json.loads(receipt.read_bytes())
    if (closed.get('configSha256') != sha(run_dir / 'config.json') or closed.get('scheduleSha256') != sha(cfg['paths']['slots'])
            or closed.get('files') != outcome_files(run_dir, cfg)):
        raise RuntimeError('Run files changed after the terminal receipt')
    schedule = json.loads(Path(cfg['paths']['slots']).read_bytes())
    if [r['id'] for r in closed['rows']] != [r['id'] for r in schedule] or closed['integrityProblems']:
        raise RuntimeError('Terminal receipt does not reconcile the schedule')
    slots = {r['id']: r for r in schedule}
    scores = {}
    for unit in cfg['units']:
        for g in read_jsonl(run_dir / 'units' / unit['unit'] / 'worker-0/games.jsonl'):
            if g['id'] in scores or g['id'] not in slots:
                raise RuntimeError('Duplicate or unscheduled game record')
            scores[g['id']] = home_score(g, slots[g['id']])
    return schedule, scores, receipt


# ---- ledger ---------------------------------------------------------------------------------------------------------

def ledger_for(cfg):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from campaign import Ledger
    spec = cfg['ledger']
    return Ledger(spec['root'], json.loads(Path(spec['rule']).read_bytes()), spec.get('controller'))


def expose(ledger, candidate, receipt):
    """Seal the exposure receipt and record exposure before the first fresh-candidate game."""
    return ledger.record('heldout', candidate, 'exposed', sha(receipt))


def close(ledger, candidate, receipt, event):
    if event not in TERMINAL_EVENTS:
        raise ValueError('Terminal campaign event required')
    return ledger.record('heldout', candidate, event, sha(receipt))


def require_exposure(cfg):
    ledger = ledger_for(cfg)
    ledger.require_qualification()
    rows = [r for r in json.loads((Path(cfg['ledger']['root']) / 'ledger.json').read_bytes())['reservations']
            if (r['candidateSha256'], r['stage']) == (cfg['candidateSha256'], 'heldout')]
    if len(rows) != 1 or [e['event'] for e in rows[0]['events']] != ['exposed']:
        raise RuntimeError('Production dispatch needs exactly one reservation with exposure recorded and no outcome')
    if rows[0]['events'][0]['evidenceSha256'] != sha(cfg['paths']['exposureReceipt']):
        raise RuntimeError('Exposure receipt changed after it was recorded')


def attempt_rule(root, history, controller, alpha=.05):
    """The attempt-1 campaign rule in the ledger's schema: one canonical writer, imported historical uses, k global."""
    return dict(schema='uu-certification-campaign-rule@1', status='QUALIFIED_CAMPAIGN', familywiseAlpha=alpha,
                canonicalLedger=dict(path=str(Path(root).resolve()),
                                     historicalUses=dict(path=str(Path(history).resolve()), sha256=sha(history)),
                                     singleControllerBinding=hashlib.sha256(controller.encode()).hexdigest(),
                                     ledgerProducer=sha(Path(__file__).resolve().parent / 'campaign.py')))


def expose_run(run_dir):
    """Seal the exposure receipt and record the heldout exposure; refuses once any unit has started."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / 'config.json').read_bytes())
    receipt = Path(cfg['paths']['exposureReceipt'])
    if cfg['mode'] != 'production' or receipt.resolve() != (run_dir / 'exposure-receipt.json').resolve():
        raise ValueError('Production run with its own exposure receipt required')
    if (run_dir / 'units').exists() and any((run_dir / 'units').iterdir()):
        raise RuntimeError('A unit already started: exposure must precede the first candidate game')
    live = exclusive_jobs(cfg['resources'])
    if live:
        raise RuntimeError(f'Exclusive jobs still live; exposure refused: {live[:3]}')
    problems = integrity(run_dir)
    if problems:
        raise RuntimeError(f'Manifest integrity: {problems[:5]}')
    schedule = json.loads(Path(cfg['paths']['slots']).read_bytes())
    dump(receipt, dict(schema='uu-certification-exposure@1', sealedUtc=now(), candidateSha256=cfg['candidateSha256'],
                       configSha256=sha(run_dir / 'config.json'), manifests=cfg['manifests'],
                       scheduledGames=len(schedule), scheduledPairs=len({r['pair'] for r in schedule})), exclusive=True)
    return expose(ledger_for(cfg), cfg['candidateSha256'], receipt)


def close_run(run_dir):
    """One terminal ledger event bound to the terminal receipt: completed only if every unit completed cleanly."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / 'config.json').read_bytes())
    receipt = run_dir / 'terminal-receipt.json'
    closed = json.loads(receipt.read_bytes())
    phases = [json.loads((run_dir / 'units' / f"{u['unit']}.json").read_bytes())['phase']
              if (run_dir / 'units' / f"{u['unit']}.json").exists() else 'UNSTARTED' for u in cfg['units']]
    clean = not closed['integrityProblems'] and all(p == 'COMPLETE' for p in phases)
    return close(ledger_for(cfg), cfg['candidateSha256'], receipt, 'completed' if clean else 'failed')


def write_run(out, name, rows, chunks, policy_rows, settings, focal, base, pool, block, lanes=None, production=None,
              identities=None):
    """One run directory and its config. base holds runtime/ and runtime-manifest.json; pool holds manifest.json and the
    teams. production = {'ledger': {'root', 'rule'}, 'candidateSha256'} makes a production run (exposure receipt path
    included); otherwise a qualification run that never touches a ledger. A qualification run given `identities`
    (source tree and simulator digest) has them re-derived and checked before dispatch, as a production run does."""
    run = Path(out) / name
    base, pool, block = Path(base), Path(pool), Path(block)
    (run / 'unit-slots').mkdir(parents=True)
    dump(run / 'slots.json', rows)
    dump(run / 'policies.json', policy_rows)
    if [r for c in chunks for r in c] != rows:
        raise ValueError('Units must partition the schedule in order, row for row')
    units_ = []
    for i, chunk in enumerate(chunks):
        dump(run / 'unit-slots' / f'u{i:03d}.json', chunk)
        units_.append(dict(unit=f'u{i:03d}', games=len(chunk)))
    root = Path(settings['projectRoot']).resolve()
    native = lambda p: f"{settings['nativeRoot']}/{Path(p).resolve().relative_to(root).as_posix()}"
    paths = dict(runtime=native(base / 'runtime'), runtimeManifest=native(base / 'runtime-manifest.json'),
                 e34=settings['e34']['path'], source=settings['source'], block=native(block), pool=native(pool),
                 poolManifest=native(pool / 'manifest.json'), policies=native(run / 'policies.json'),
                 slots=native(run / 'slots.json'), unitSlots=native(run / 'unit-slots'), nodeModules=settings['nodeModules'],
                 lead=settings['lead']['path'])
    local = dict(block=block, poolManifest=pool / 'manifest.json', policies=run / 'policies.json',
                 slots=run / 'slots.json', runtimeManifest=base / 'runtime-manifest.json')
    manifests = {k: sha(v) for k, v in local.items()} | {'lead': settings['lead']['sha256']}
    env = dict(settings['environment'], PYTHONPATH=':'.join([paths['runtime'] + '/scripts/uu_selfplay', settings['source'],
               paths['runtime'] + '/scripts/metamon_port', paths['runtime'] + '/scripts/uu_eval']),
               LOCAL_INTEL_STORE_PATH=native(run) + '/FORBIDDEN-history.json',
               EXTERNAL_CURATED_STORE_PATH=native(run) + '/FORBIDDEN-curated.json')
    unit_slots = {u['unit']: sha(run / 'unit-slots' / f"{u['unit']}.json") for u in units_}
    cfg = dict(schema='uu-certification-run@1', mode='qualification', ledger=None, focal=focal, unitSlots=unit_slots,
               nativeRoot=settings['nativeRoot'], python=settings['python'], environment=env, paths=paths,
               manifests=manifests, units=units_, lanes=lanes or settings['lanes'], matchTimeoutMs=7200000,
               resources=settings['resources'])
    admission_floor(cfg)  # a lane count without a floor is refused before the run config exists
    if identities is not None:
        if production is not None:
            raise ValueError('A production run takes its identities from its lock')
        cfg['identities'] = identities
    if production is not None:
        cfg.update(mode='production', ledger=production['ledger'], candidateSha256=production['candidateSha256'],
                   identities=production['identities'])
        paths['exposureReceipt'] = native(run / 'exposure-receipt.json')
    dump(run / 'config.json', cfg)
    return cfg


def reservation_bindings(run_dir, supply_manifest, power_status, model_weights):
    """The ledger's frozen bindings for this run: runtime, block schema, lead preview, seeds, family block, power, weights."""
    cfg = json.loads((Path(run_dir) / 'config.json').read_bytes())
    m = cfg['manifests']
    return dict(source=m['runtimeManifest'], schema=m['block'], preview=m['lead'], seeds=m['slots'],
                familyBlocks=sha(supply_manifest), powerDesign=sha(power_status), modelWeights=model_weights)


def reserve_run(run_dir, supply_manifest, power_status, model_weights):
    cfg = json.loads((Path(run_dir) / 'config.json').read_bytes())
    if cfg.get('mode') != 'production':
        raise ValueError('Only a production run reserves')
    return ledger_for(cfg).reserve('heldout', cfg['candidateSha256'],
                                   reservation_bindings(run_dir, supply_manifest, power_status, model_weights))


# ---- lock (after the supply's --final run, before day 15) --------------------------------------------------------------

PROJECT = Path(__file__).resolve().parents[2]
ATTEMPT = 'do/certification/attempt-01'
ATTEMPT_RUN = 'tmp/flywheel-20261025/cert-a1-attempt'
DRY_RUN_WAIVABLE = ('timeGate', 'pairCountInRange', 'criticalRow')


def cutoff_et(registration):
    """The registered outcome-blind cutoff (supply.window.toEt) as an aware datetime in US Eastern time."""
    from zoneinfo import ZoneInfo
    text = registration['supply']['window']['toEt'].split(' ET')[0]
    return datetime.datetime.fromisoformat(text).replace(tzinfo=ZoneInfo('America/New_York'))


def critical_row(inference_status, n):
    """The inference qualification's locked cutoff for exactly n pairs (gate PASS, critical >= 12/5)."""
    s = json.loads(Path(inference_status).read_bytes())
    rows = [r for r in s.get('table', []) if r.get('pairs') == n]
    if s.get('schema') != 'uu-cert-a1-inference-qualification@1' or s.get('allPairCountsPass') is not True:
        raise ValueError('Qualified inference table required')
    if len(rows) != 1 or rows[0].get('gate') != 'PASS' or Fraction(rows[0]['critical']) < Fraction(12, 5):
        raise ValueError(f'No passing inference row for {n} pairs')
    return rows[0]


def policies(settings, names):
    """Seat policies: home e34 and the candidate execute the displayed pick; the opponent e34 samples."""
    e34 = settings['e34']
    base = dict(path=e34['path'], epoch=34, sha256=e34['sha256'])
    rows = {'H34': dict(name='H34', **base, policyId='metamon:Kakuna:epoch34', pick='displayed'),
            'N34': dict(name='N34', **base, policyId='metamon:Kakuna:epoch34', pick='displayed'),
            'O34': dict(name='O34', **base, policyId='metamon:Kakuna:epoch34'),
            'CAND': dict(name='CAND', **base, policyId=settings['candidatePolicyId'],
                         actorEnsemble={'members': settings['members']}, pick='displayed')}
    return [rows[n] for n in names]


def lock(supply_dir, inference_status, bindings, preview_gate, base=PROJECT, dry_run=False, now_et=None, controller=None):
    """Verify the final supply and its lead-preview gate receipt (preview_gate.py), look up the cutoff for n, write the attempt-1 rule and its controller binding, seal the
    block, then write one lock receipt. Every check runs; any failure refuses before the first write. A dry run writes
    only under a scratch base and may waive only the time gate and the n-dependent checks (fixture blocks are small)."""
    import platform
    from zoneinfo import ZoneInfo
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from campaign import alpha
    base, supply_dir = Path(base).resolve(), Path(supply_dir)
    if dry_run == (base == PROJECT.resolve()):
        raise ValueError('A dry run writes only under a scratch base; a real lock writes only under the project')
    reg_path = PROJECT / ATTEMPT / 'registration.json'
    reg = json.loads(reg_path.read_bytes())
    checks, waived = {}, []
    def check(name, ok, detail=''):
        checks[name] = dict(ok=bool(ok), detail=detail)
    now = now_et or datetime.datetime.now(ZoneInfo('America/New_York'))
    check('timeGate', now > cutoff_et(reg), f'now {now.isoformat()} vs cutoff {cutoff_et(reg).isoformat()}')
    status_path, manifest_path = supply_dir / 'status.json', supply_dir / 'manifest-final.json'
    cache_path = supply_dir / 'validate-cache.jsonl'
    status, manifest = json.loads(status_path.read_bytes()), json.loads(manifest_path.read_bytes())
    pin = simulator_pin(bindings)
    sim = status.get('inputs', {}).get('simulator', {})
    n = len(manifest.get('pairs', []))
    check('supplyFinal', status.get('schema') == 'cert-a1-supply-status@1' and status.get('phase') == 'FINAL_AT_CUTOFF'
          and manifest.get('schema') == 'cert-a1-supply-manifest@1' and manifest.get('phase') == 'FINAL_AT_CUTOFF'
          and manifest.get('seedOrderApplied') is True)
    check('manifestBound', status.get('manifest', {}).get('sha256') == sha(manifest_path)
          and status['manifest'].get('pairs') == n)
    check('registrationBound', status.get('inputs', {}).get('registrationSha256') == sha(reg_path))
    check('simulatorPinned', sim.get('pinnedDigest') == sim.get('verifiedDigest') == pin)
    check('receiptsBound', status.get('outputs', {}).get('validate-cache.jsonl') == sha(cache_path))
    # A team the lead model refuses fails every game of its pair (e.g. a cosmetic forme), so every team must pass
    # under the runtime that will run; configure then accepts only that runtime.
    gate = json.loads(Path(preview_gate).read_bytes()) if Path(preview_gate).is_file() else {}
    families = {s['familySha256'] for p in manifest.get('pairs', []) for s in p.get('seats', [])}
    check('leadPreviewGate', gate.get('schema') == 'uu-lead-preview-gate@1' and gate.get('ok') is True and gate.get('bad') == {}
          and gate.get('manifestSha256') == sha(manifest_path) and gate.get('teams') == len(families)
          and bool(gate.get('runtimeManifestSha256')) and gate.get('runtimeVerified') is True and bool(gate.get('sourceTreeSha256'))
          and gate.get('simulatorDigest') == pin,
          f"{gate.get('teams')} of {len(families)} teams checked, {len(gate.get('bad') or {})} refused, simulator {gate.get('simulatorDigest')}")
    floor, cap = reg['design']['pairs']['floor'], reg['design']['pairs']['max']
    check('pairCountInRange', floor <= n <= cap and n == min(cap, status.get('qualifiedIndependentPairs', -1)),
          f'n={n}, floor={floor}, max={cap}, qualified={status.get("qualifiedIndependentPairs")}')
    try:
        row = critical_row(inference_status, n)
        check('criticalRow', True, f'critical {row["critical"]} for {n} pairs')
    except ValueError as error:
        check('criticalRow', False, str(error)); row = None
    history = base / LAYOUT['history']
    expected = reg['supersedes']['historicalUses'][LAYOUT['history']]
    if dry_run and not history.exists():
        history.parent.mkdir(parents=True, exist_ok=True)
        history.write_bytes((PROJECT / LAYOUT['history']).read_bytes())
    check('historyBound', history.exists() and sha(history) == expected)
    rule_path, ledger, block_dir = base / LAYOUT['rule'], base / LAYOUT['ledger'], base / ATTEMPT_RUN / 'block'
    check('freshTargets', not rule_path.exists() and not (ledger / 'ledger.json').exists() and not block_dir.exists())
    failed = [k for k, v in checks.items() if not v['ok']]
    waived = [k for k in failed if dry_run and k in DRY_RUN_WAIVABLE]
    receipt = dict(schema='uu-certification-lock@1', attempt=1, dryRun=dry_run, observedEt=now.isoformat(), checks=checks,
                   waived=waived, base=str(base))
    if set(failed) - set(waived):
        if dry_run:
            (base / ATTEMPT).mkdir(parents=True, exist_ok=True)
            dump(base / ATTEMPT / 'lock-refused.json', receipt | dict(result='REFUSED', failed=failed))
        raise RuntimeError(f'LOCK_REFUSED: {sorted(set(failed) - set(waived))}')
    if row is None:  # dry run only: no table row exists for a fixture-sized block
        row = critical_row(inference_status, floor)
        receipt['criticalSubstitute'] = f'dry run: the {floor}-pair row stands in for n={n}'
    controller = controller or platform.node()
    rule = attempt_rule(ledger, history, controller)
    addenda = {p.name: sha(p) for p in sorted((PROJECT / ATTEMPT).glob('addendum-*.json'))}
    rule.update(attempt=1, registration=dict(path=str(reg_path.relative_to(PROJECT)), sha256=sha(reg_path)), addenda=addenda,
                pairs=n, criticalValue=row['critical'], alpha=str(alpha(1)), cutoffEt=cutoff_et(reg).isoformat(),
                supply=dict(manifestSha256=sha(manifest_path), statusSha256=sha(status_path), validateCacheSha256=sha(cache_path)),
                inferenceStatusSha256=sha(inference_status), bindingsSha256=sha(bindings), lockedEt=now.isoformat())
    rule_path.parent.mkdir(parents=True, exist_ok=True)
    dump(rule_path, rule, exclusive=True)
    binding = dump(base / ATTEMPT / 'controller-binding.json', dict(
        schema='uu-certification-controller@1', singleControllerBinding=rule['canonicalLedger']['singleControllerBinding'],
        method='sha256 of the controller host name (platform.node) that dispatches, exposes and closes',
        ruleSha256=sha(rule_path)), exclusive=True)
    block = build_block(manifest_path, block_dir, status_path, cache_path, pin)
    receipt.update(result='LOCKED' if not dry_run else 'DRY_RUN_LOCKED', pairs=n, criticalValue=row['critical'],
                   previewGate=dict(path=str(preview_gate), sha256=sha(preview_gate), runtimeManifestSha256=gate['runtimeManifestSha256'],
                                    sourceTreeSha256=gate['sourceTreeSha256'], simulatorDigest=gate['simulatorDigest']),
                   rule=dict(path=str(rule_path), sha256=sha(rule_path)), controllerBinding=dict(path=str(binding), sha256=sha(binding)),
                   ledger=str(ledger), block=dict(path=str(block_dir), **block), registrationSha256=sha(reg_path), addenda=addenda)
    return dump(base / ATTEMPT / 'lock-receipt.json', receipt, exclusive=True)


def configure(lock_receipt, settings, base_runtime, lanes):
    """The production run config from a lock receipt: one-pair units in registered order, the locked rule and ledger."""
    lock_ = json.loads(Path(lock_receipt).read_bytes())
    if lock_['result'] not in ('LOCKED', 'DRY_RUN_LOCKED'):
        raise ValueError('A lock receipt is required')
    reg = json.loads((PROJECT / ATTEMPT / 'registration.json').read_bytes())
    if (sha(PROJECT / ATTEMPT / 'registration.json') != lock_['registrationSha256']
            or settings['e34']['sha256'] != reg['arms']['e34Sha256']
            or {m['name']: m['sha256'] for m in settings['members']} != reg['candidate']['members']):
        raise ValueError('Settings do not match the registration')
    if sha(Path(base_runtime) / 'runtime-manifest.json') != lock_['previewGate']['runtimeManifestSha256']:
        raise ValueError('This runtime is not the one the lead-preview gate checked')
    block = Path(lock_['block']['path'])
    if sha(block / 'block.json') != lock_['block']['blockSha256'] or sha(block / 'slots.json') != lock_['block']['slotsSha256']:
        raise ValueError('The block differs from the one the lock sealed')
    rows = json.loads((block / 'slots.json').read_bytes())
    chunks = [json.loads(p.read_bytes()) for p in sorted((block / 'unit-slots').glob('u*.json'))]
    out = block.parent
    write_run(out, 'run', rows, chunks, policies(settings, [HOME_B0, OPPONENT, HOME_B1]), settings, HOME_B1, base_runtime,
              block / 'pool', block / 'block.json', lanes,
              production=dict(ledger=dict(root=lock_['ledger'], rule=lock_['rule']['path']),
                              candidateSha256=reg['candidate']['manifestSha256'],
                              identities={k: lock_['previewGate'][k] for k in ('sourceTreeSha256', 'simulatorDigest')}))
    return out / 'run'


# ---- certification block from the supply manifest -------------------------------------------------------------------

def simulator_pin(bindings):
    """The controller's pinned simulator digest (bindings.json), the one the supply's validate-team must have used."""
    return json.loads(Path(bindings).read_bytes())['simulator']['nativeDistDataConfigDigest']['sha256']


def legality(teams, supply_status, validate_cache, manifest, pin):
    """Every team needs a validate-team pass receipt from the final supply run under the pinned simulator,
    and each receipt row must itself carry that simulator digest. Returns per-family receipts; raises (and nothing is
    sealed) if any team lacks one."""
    status = json.loads(Path(supply_status).read_bytes())
    if (status.get('schema') != 'cert-a1-supply-status@1' or status.get('phase') != 'FINAL_AT_CUTOFF'
            or status['manifest']['sha256'] != sha(manifest)):
        raise ValueError('Final supply status bound to this manifest required')
    sim = status['inputs']['simulator']
    if not sim.get('pinnedDigest') == sim.get('verifiedDigest') == pin:
        raise ValueError('Supply validate-team did not run under the pinned simulator')
    rows = {}
    for row in read_jsonl(validate_cache):
        if row.get('simulatorDigest') == pin:  # a receipt counts only under the pinned simulator, row by row
            rows.setdefault(row['teamSha256'], []).append(row)
    receipts, refused = {}, []
    for family, s in teams.items():
        team = hashlib.sha256(s['packed'].encode()).hexdigest()
        found = rows.get(team, [])
        if not found or any(r['exit'] != 0 for r in found):
            refused.append(family); continue
        receipts[family] = dict(teamSha256=team, exit=0, receiptSha256=hashlib.sha256(
            json.dumps(found[-1], sort_keys=True).encode()).hexdigest())
    if refused:
        raise ValueError(f'Team legality: {len(refused)} team(s) without a validate-team pass receipt; block not sealed')
    return receipts, dict(supplyStatusSha256=sha(supply_status), validateCacheSha256=sha(validate_cache), simulatorDigest=pin)


def build_block(manifest, out, supply_status, validate_cache, pin, seed=SEED, max_pairs=256):
    """cert-a1-supply-manifest@1 (scripts/uu_selfplay/cert_supply.py) -> block, team pool, schedule and units.

    Refuses an interim or unordered manifest, a pair order other than `order` under the registered seed, more than
    max_pairs pairs, a family in two pairs, any team carrying Revival Blessing and any team without a
    validate-team pass receipt under the pinned simulator. Nothing is written until every check passes."""
    m = json.loads(Path(manifest).read_bytes())
    if (m.get('schema') != 'cert-a1-supply-manifest@1' or m.get('phase') != 'FINAL_AT_CUTOFF'
            or m.get('seedOrderApplied') is not True):
        raise ValueError('Final, seed-ordered supply manifest required')
    pairs, teams = [], {}
    for p in m['pairs']:
        seats = p['seats']
        families = tuple(s['familySha256'] for s in seats)
        if len(seats) != 2 or p['pairKey'] != pair_key(families):
            raise ValueError('Pair key does not match its seats')
        for s in seats:
            if 'revivalblessing' in s['packed'].replace(' ', '').lower():
                raise ValueError('Revival Blessing team in supply')
            if teams.setdefault(s['familySha256'], s)['packed'] != s['packed']:
                raise ValueError('One family, two teams')
        pairs.append(families)
    keys = [p['pairKey'] for p in m['pairs']]
    if len(keys) > max_pairs or keys != order(pairs, seed)[:len(keys)]:
        raise ValueError('Manifest pair order is not the registered seeded order')
    receipts, legal = legality(teams, supply_status, validate_cache, manifest, pin)
    out = Path(out)
    (out / 'pool/teams/fresh').mkdir(parents=True)
    records = []
    for family, s in teams.items():
        path = out / 'pool/teams/fresh' / f'{family}.gen9uu_team'
        path.write_text(s['packed'])
        records.append(dict(family=family, source=f'teams/fresh/{path.name}', sha256=sha(path), species=s['species'],
                            imputed=s['imputed'], illusionRisk=s['illusionRisk'], validateTeam=receipts[family]))
    dump(out / 'pool/manifest.json', dict(schema='uu-certification-pool@1', families=[
        {k: r[k] for k in ('family', 'source', 'sha256')} for r in records]))
    dump(out / 'block.json', dict(schema='uu-certification-block@1', certification=True,
                                  supplyManifestSha256=sha(manifest), poolManifestSha256=sha(out / 'pool/manifest.json'),
                                  legality=legal, teamRoot='teams/fresh', families=records))
    rows = layout(pairs, seed, max_pairs=max_pairs)
    if [r['pair'] for r in rows[::2 * 2 * 2 * REPLICATES]] != keys:
        raise ValueError('Schedule pair order drifted from the manifest')
    cells = {}
    for r in rows:
        cells[(r['pair'], r['homeFamily'], r['home'], r['arm'])] = cells.get((r['pair'], r['homeFamily'], r['home'], r['arm']), 0) + 1
    if set(cells.values()) != {REPLICATES} or len(cells) != len(keys) * 8:
        raise ValueError('Home roster x seat balance broken')
    dump(out / 'slots.json', rows)
    (out / 'unit-slots').mkdir()
    chunks = units(rows, 2 * len(SEATS) * REPLICATES * len(ARMS))  # one pair: 128 games
    for i, chunk in enumerate(chunks):
        if len({r['pair'] for r in chunk}) != 1:
            raise ValueError('A unit must hold exactly one pair')
        dump(out / 'unit-slots' / f'u{i:03d}.json', chunk)
    return dict(pairs=len(keys), games=len(rows), units=len(chunks), families=len(records),
                blockSha256=sha(out / 'block.json'), slotsSha256=sha(out / 'slots.json'))


# ---- inputs: one hash manifest of every device-local input, generated on the authoring host, verified on the controller

INPUT_IGNORE = ('__pycache__', '.DS_Store')


def input_files(root, entry):
    """Project-relative files under one manifest entry (a file, a glob or a directory; links followed). Caches ignored."""
    root, pattern = Path(root), entry['path']
    paths = sorted(root.glob(pattern)) if any(c in pattern for c in '*?[') else [root / pattern]
    files = []
    for p in paths:
        if p.is_dir():
            for d, dirs, names in os.walk(p, followlinks=True):
                dirs[:] = sorted(x for x in dirs if x not in INPUT_IGNORE)
                files += [Path(d) / n for n in names if n not in INPUT_IGNORE and not n.endswith('.pyc')]
        elif p.exists():
            files.append(p)
    return sorted(str(f.relative_to(root)) for f in files)


def input_manifest(spec, root=PROJECT, out=None):
    """Hash every file the spec names. A spec entry that matches nothing is an error, never an empty pin."""
    import platform
    files = {}
    for entry in spec['entries']:
        found = input_files(root, entry)
        if not found:
            raise FileNotFoundError(f"Input missing at generation: {entry['path']}")
        files |= {rel: sha(Path(root) / rel) for rel in found}
    manifest = dict(schema='uu-cert-a1-inputs@1', generatedOn=platform.node(), generatedUtc=now(), spec=spec,
                    fileCount=len(files), files=files)
    return dump(out, manifest) if out else manifest


def verify_inputs(manifest_path, expected_sha, root=PROJECT):
    """Problems (empty = verified): a manifest other than the expected one, one generated on this host (the controller
    never regenerates its own reference), and any missing, changed or, under an exact entry, extra file."""
    import platform
    if sha(manifest_path) != expected_sha:
        return [f'manifest sha256 {sha(manifest_path)} is not the expected {expected_sha}']
    m = json.loads(Path(manifest_path).read_bytes())
    if m['generatedOn'] == platform.node():
        return ['manifest was generated on this host; regenerate it on the authoring host only']
    problems = []
    for rel, digest in m['files'].items():
        path = Path(root) / rel
        if not path.is_file():
            problems.append(f'missing {rel}')
        elif sha(path) != digest:
            problems.append(f'changed {rel}')
    for entry in m['spec']['entries']:
        if entry.get('exact'):
            problems += [f'extra {rel}' for rel in input_files(root, entry) if rel not in m['files']]
    return problems


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    s = sub.add_parser('runtime'); s.add_argument('--base', required=True); s.add_argument('--base-manifest', required=True)
    s.add_argument('--out', required=True)
    s = sub.add_parser('lock'); s.add_argument('--supply-dir', required=True); s.add_argument('--inference-status', required=True)
    s.add_argument('--bindings', required=True); s.add_argument('--dry-run', action='store_true')
    s.add_argument('--preview-gate', required=True, help='passing preview_gate.py receipt for this manifest-final.json')
    s.add_argument('--scratch-base', help='dry run only: the base the rule, ledger and block are written under')
    s = sub.add_parser('configure'); s.add_argument('--lock-receipt', required=True); s.add_argument('--settings', required=True)
    s.add_argument('--base-runtime', required=True); s.add_argument('--lanes', type=int, default=3)
    s = sub.add_parser('reserve'); s.add_argument('run_dir'); s.add_argument('--supply-manifest', required=True)
    s.add_argument('--power-status', required=True); s.add_argument('--model-weights', required=True)
    for name in ('run', 'resume', 'monitor', 'terminal', 'expose', 'close'):
        sub.add_parser(name).add_argument('run_dir')
    s = sub.add_parser('record-fix'); s.add_argument('run_dir'); s.add_argument('--alarm', required=True)
    s.add_argument('--cause', required=True); s.add_argument('--fix', required=True); s.add_argument('--evidence', nargs='*', default=[])
    s = sub.add_parser('block'); s.add_argument('--manifest', required=True); s.add_argument('--out', required=True)
    s.add_argument('--supply-status', required=True); s.add_argument('--validate-cache', required=True)
    s.add_argument('--bindings', required=True, help='controller bindings.json (simulator pin)')
    s = sub.add_parser('score'); s.add_argument('run_dir')
    s.add_argument('--critical', help='qualification runs only: exact, e.g. 12/5')
    s.add_argument('--lock-receipt', help='production runs: score at this run\'s locked critical value')
    s = sub.add_parser('inputs-generate'); s.add_argument('--spec', required=True); s.add_argument('--out', required=True)
    s = sub.add_parser('inputs-verify'); s.add_argument('manifest'); s.add_argument('--sha256', required=True)
    a = p.parse_args()
    if a.action == 'runtime':
        print(json.dumps({'files': len(build_runtime(a.base, a.base_manifest, a.out, Path(__file__).resolve().parents[2]))}))
    elif a.action == 'inputs-generate':
        m = input_manifest(json.loads(Path(a.spec).read_bytes()), PROJECT, Path(a.out))
        print(json.dumps(dict(manifest=str(m), sha256=sha(m), files=json.loads(m.read_bytes())['fileCount'])))
    elif a.action == 'inputs-verify':
        problems = verify_inputs(a.manifest, a.sha256)
        print(json.dumps(dict(verified=not problems, problems=len(problems), first=problems[:20])))
        return 1 if problems else 0
    elif a.action == 'run':
        return run(a.run_dir)
    elif a.action == 'lock':
        if a.dry_run != bool(a.scratch_base):
            p.error('--dry-run needs --scratch-base, and only a dry run takes one')
        print(lock(a.supply_dir, a.inference_status, a.bindings, a.preview_gate, Path(a.scratch_base) if a.dry_run else PROJECT, a.dry_run))
    elif a.action == 'configure':
        print(configure(a.lock_receipt, json.loads(Path(a.settings).read_bytes()), a.base_runtime, a.lanes))
    elif a.action == 'reserve':
        print(json.dumps(reserve_run(a.run_dir, a.supply_manifest, a.power_status, a.model_weights), indent=2))
    elif a.action == 'resume':
        return run(a.run_dir, resume=True)
    elif a.action == 'record-fix':
        print(record_fix(a.run_dir, a.alarm, a.cause, a.fix, a.evidence))
    elif a.action == 'monitor':
        print(json.dumps(monitor(Path(a.run_dir)), indent=2))
    elif a.action == 'terminal':
        print(terminal(Path(a.run_dir)))
    elif a.action == 'expose':
        print(json.dumps(expose_run(a.run_dir), indent=2))
    elif a.action == 'close':
        print(json.dumps(close_run(a.run_dir), indent=2))
    elif a.action == 'block':
        print(json.dumps(build_block(a.manifest, a.out, a.supply_status, a.validate_cache, simulator_pin(a.bindings)), indent=2))
    else:
        print(json.dumps(score(Path(a.run_dir), Fraction(a.critical) if a.critical else None, a.lock_receipt), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
