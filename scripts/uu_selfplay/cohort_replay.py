"""Exactly replay every closed block of a production cohort; never replace, rerun or drop a game.

Whole-cohort extension of the first-block exact replay: the same recorded-choice native verifier,
receipt and pass criterion, with a bounded pool, a resource gate checked before every game start,
an append-only verdict ledger, and a resume that turns a started game without a verdict into a
retained failure. Blocks already replayed by a bound earlier closure are verified, not replayed.

    cohort_replay.py preflight REG   check bindings and layout; write nothing
    cohort_replay.py run REG         replay (resumes unstarted games only)
    cohort_replay.py close REG       independent closure from the ledger and files on disk

Runs natively on POSIX and Windows (collectors replay their own stages): the namespace lock, process-tree kill,
evidence flush and low-priority check have one implementation per platform; everything else is shared.
"""
import argparse
from collections import deque
import concurrent.futures
import datetime
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time

import psutil

WINDOWS = os.name == 'nt'
if WINDOWS:import msvcrt
else:import fcntl

ORIGINALS = ['summary.json', 'replay-inputs.json', 'trajectory.jsonl', 'replay.log', 'p1-private.jsonl', 'p2-private.jsonl']
ADDED = {'native-replay.json', 'native-replay-failure-r2.json'}
EXACT = 'PASS_EXACT_RECORDED_CHOICE_NATIVE_REPLAY'


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):digest.update(chunk)
    return digest.hexdigest()


def now():return datetime.datetime.now(datetime.timezone.utc)


def load(path):return json.loads(Path(path).read_bytes())


def save(path, value):
    temp = Path(str(path) + '.tmp');temp.write_text(json.dumps(value, indent=1) + '\n');temp.replace(path)


def stage(block):return f'production-{block:04d}'


def games_root(reg, block):
    if 'sources' in reg['cohort']:return Path(reg['cohort']['sources'][block]['gamesRoot'])
    return Path(reg['cohort']['gamesRoot'].format(stage=stage(block)))


def block_runtime(reg, block):
    if 'sources' in reg['cohort']:
        return reg['runtimeProfiles'][reg['cohort']['sources'][block]['runtime']]
    return reg['runtime']


def block_slots(reg, block):
    if 'sources' in reg['cohort']:return reg['cohort']['sources'][block]['slots']
    size = reg['cohort']['blockSize']
    return load(reg['cohort']['slots'])[block * size:(block + 1) * size]


def check_bindings(reg):
    for path, digest in reg['bindings'].items():
        assert sha(path) == digest, 'Binding drift: ' + path
    for runtime in [reg['runtime'], *reg.get('runtimeProfiles', {}).values()]:
        for name, base in runtime.get('manifests', {}).items():
            for path, digest in load(name).items():assert sha(Path(base) / path) == digest, 'Runtime drift: ' + path


def check_block(reg, block, replay):
    """Layout of one closed block: fixed slot order, all completed, bound engine, receipts as expected."""
    slots = block_slots(reg, block);root = games_root(reg, block)   # the last block may be short
    starts = [json.loads(line) for line in (root / 'games-started.jsonl').read_text().splitlines()]
    ends = [json.loads(line) for line in (root / 'games.jsonl').read_text().splitlines()]
    if 'sources' in reg['cohort']:
        # Closed source journals retain censors, failures and non-training slots. Only the
        # prospectively selected completed subset is replayed; journals remain byte-bound.
        source = reg['cohort']['sources'][block]
        for name in ['games-started.jsonl', 'games.jsonl']:
            assert sha(root / name) == source['journals'][name], 'Closed journal drift: ' + str(root / name)
        ids = [s['id'] for s in slots];start_ids = [r['id'] for r in starts];end_ids = [r['id'] for r in ends]
        assert len(set(start_ids)) == len(start_ids) and len(set(end_ids)) == len(end_ids), 'Duplicate journal ID'
        assert set(end_ids) <= set(start_ids), 'Terminal without start'
        assert slots and [r['slot'] for r in starts if r['id'] in set(ids)] == slots, 'Selected slot order'
        assert set(ids) <= {r['id'] for r in ends if r['status'] == 'completed'}, 'Selected game not completed'
    else:
        assert len(starts) == len(slots) > 0 and all(r['slot'] == s for r, s in zip(starts, slots)), stage(block) + ' slot order'
        assert len(ends) == len(slots) and {r['id'] for r in ends if r['status'] == 'completed'} == {s['id'] for s in slots}, stage(block) + ' closure'
    files = {str(root / name):sha(root / name) for name in ['games-started.jsonl', 'games.jsonl']};cases = []
    for slot in slots:
        game = root / slot['id'];summary = load(game / 'summary.json')
        assert summary['status'] == 'completed' and sorted(set(summary['versions']['engines'])) == block_runtime(reg, block)['engineVersions'], slot['id']
        if replay:assert not (game / 'native-replay.json').exists(), 'Receipt already exists before replay; no retry: ' + slot['id']
        for name in ORIGINALS:files[str(game / name)] = sha(game / name)
        cases.append(dict(block=block, id=slot['id'], game=str(game)))
    return files, cases


def check_prior(reg):
    """Blocks closed by an earlier bound exact replay: verify its receipts and originals, replay nothing."""
    verified = {}
    for prior in reg.get('priorExact', []):
        result = load(prior['result']);manifest = load(prior['inputManifest'])
        assert sha(prior['result']) == prior['resultSha256'] and sha(prior['inputManifest']) == prior['inputManifestSha256']
        assert result['pass_'] and result['originalFilesUnchanged']
        for path, digest in manifest.items():assert sha(path) == digest, 'Prior original changed: ' + path
        proofs = {p['id']:p for p in result['proofs']}
        for block in prior['blocks']:
            ids = [s['id'] for s in block_slots(reg, block)];assert set(ids) <= set(proofs), stage(block)
            for identifier in ids:
                receipt = Path(proofs[identifier]['receipt']);assert sha(receipt) == proofs[identifier]['sha256'], identifier
                assert receipt.parent == games_root(reg, block) / identifier
                value = load(receipt)
                assert value['status'] == EXACT and value['modelOrNNCalls'] == 0 and value['publicAndBothPrivateTracesEqualExceptWallclock'] is True
            verified[block] = dict(stage=stage(block), exact=len(ids), source=prior['result'], resultSha256=prior['resultSha256'])
    return verified


def replay_blocks(reg):
    if 'sources' in reg['cohort']:
        assert len(reg['cohort']['sources']) == reg['cohort']['blocks'], 'Source block count'
        ids = [s['id'] for b in range(reg['cohort']['blocks']) for s in block_slots(reg, b)]
        assert len(ids) == len(set(ids)), 'Duplicate selected game across sources'
    prior = {b for p in reg.get('priorExact', []) for b in p['blocks']}
    blocks = [b for b in range(reg['cohort']['blocks']) if b not in prior]
    assert blocks == reg['replayBlocks'] and len(prior) + len(blocks) == reg['cohort']['blocks']
    return blocks


def scan_processes():
    """Live python/node processes as (pid, command line). Read per process, so one failure cannot end the scan:
    a process that exited mid-scan is skipped; AccessDenied (another user's process, e.g. a root daemon) is skipped,
    as the attrs scan's None default always did; any other failure (macOS once raised SystemError from proc_cmdline)
    on a process that still exists yields (pid, None): the caller blocks on it this poll (fail closed)."""
    rows = []
    for proc in psutil.process_iter():
        try:
            if proc.pid == os.getpid() or not (proc.name() or '').startswith(('python', 'node')):continue
            rows.append((proc.pid, ' '.join(proc.cmdline() or [])))
        except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied):
            continue
        except (SystemError, psutil.Error):
            if psutil.pid_exists(proc.pid):rows.append((proc.pid, None))
    return rows


def gate(res):
    """Reasons not to start a game now; empty means the gate is open."""
    available = psutil.virtual_memory().available / 2**30;busy = psutil.cpu_percent(interval=1);reasons = []
    if available < res['minimumAvailableGiB']:reasons.append(f'available {available:.1f} GiB < {res["minimumAvailableGiB"]}')
    if busy >= res['maximumCpuBusyPercent']:reasons.append(f'CPU {busy:.0f}% >= {res["maximumCpuBusyPercent"]}')
    for path in glob.glob(res.get('ttsJobs') or '/nonexistent/*'):
        try:state = load(path).get('state')
        except (OSError, ValueError):state = 'unreadable'
        if state not in res['ttsTerminal']:reasons.append(f'TTS job {Path(path).name} {state}')
    patterns = res.get('yieldToProcesses', [])   # regexes over live python/node command lines (processes, not status files)
    excluded = res.get('yieldExcludeSubstrings', [])   # e.g. observe wrappers, which only wrap a controller
    rows = scan_processes() if patterns or res.get('yieldToPhases') else []
    for pid, line in rows if patterns else []:
        if line is None:
            reasons.append(f'unreadable process {pid}');continue
        hit = next((p for p in patterns if re.search(p, line)), None)
        if hit and not any(x in line for x in excluded):
            reasons.append(f'priority process {pid} ({hit})')
    reasons += phase_yields(res.get('yieldToPhases', []), excluded, rows=rows)
    return reasons, dict(availableGiB=round(available, 2), cpuBusyPercent=busy)


def phase_yields(rules, excluded=(), clock=None, rows=None):
    """Yield to a whole run phase of another job (admission waits included): its own status file is in a run
    phase AND a live process of that job matches, and it has no terminal receipt. A status file alone never yields;
    a live run process whose status cannot be read yields (fail closed). A rule with releaseUtc stops yielding at
    that registered time, so a long higher-priority job cannot starve this one past its own deadline."""
    reasons = [];moment = (clock or now)()
    if rules and rows is None:rows = scan_processes()
    for rule in rules:
        if Path(rule['terminalReceipt']).exists():continue
        if rule.get('releaseUtc') and moment >= datetime.datetime.fromisoformat(rule['releaseUtc']):continue
        unreadable = [pid for pid, line in rows if line is None]
        if unreadable:   # it could be this rule's run process: block this poll (fail closed), retry next poll
            reasons.append(f'{rule["name"]}: unreadable process {unreadable[0]}');continue
        live = [pid for pid, line in rows if re.search(rule['processPattern'], line) and not any(x in line for x in excluded)]
        if not live:continue
        try:phase = load(rule['status'])['phase']
        except (OSError, ValueError, KeyError):phase = None
        if phase is None or phase in rule['yieldPhases']:
            reasons.append(f'{rule["name"]} run phase {phase or "unreadable"} (live {live[0]})')
    return reasons


def ledger_rows(out):
    path = out / 'ledger.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def verdicts(out):
    rows = ledger_rows(out);started = {r['id']:r for r in rows if r['event'] == 'start'}
    final = {r['id']:r for r in rows if r['event'] == 'verdict'}
    assert set(final) <= set(started) and len(final) == sum(r['event'] == 'verdict' for r in rows), 'Ledger has a duplicate or orphan verdict'
    lost = [r['id'] for r in rows if r['event'] == 'evidence-lost']
    assert len(set(lost)) == len(lost) and all(final.get(i, {}).get('verdict') == 'EXACT' for i in lost), 'Malformed evidence-lost row'
    for identifier in lost:final[identifier] = final[identifier] | dict(verdict='EVIDENCE_LOST_RETAINED')
    return started, final


def durable(*paths):
    """Flush a verdict's evidence before the ledger records it; a power cut must not leave a verdict without its receipt.
    Windows cannot open a directory for fsync and flushes only a writable handle; NTFS journals its metadata, so
    there only files are flushed, through a read-write handle."""
    for path in paths:
        if Path(path).exists() and not (WINDOWS and Path(path).is_dir()):
            descriptor = os.open(path, os.O_RDWR if WINDOWS else os.O_RDONLY)
            try:os.fsync(descriptor)
            finally:os.close(descriptor)


def kill_tree(proc):
    """Kill a verifier and everything it started (its own session on POSIX, its process tree on Windows)."""
    if WINDOWS:subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)], capture_output=True)
    else:os.killpg(proc.pid, signal.SIGKILL)


def low_priority(res):
    """POSIX: at least the registered nice. Windows: the idle priority class (nice 19's counterpart)."""
    if WINDOWS:return res['nice'] < 19 or psutil.Process().nice() == psutil.IDLE_PRIORITY_CLASS
    return psutil.Process().nice() >= res['nice']


def lock_namespace(stream):
    """One writer per namespace; a second runner fails at once instead of waiting."""
    if WINDOWS:stream.seek(0);msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


def check_producer(reg, out, producer):
    """The registered producer, or the one bound by the newest amendment of this exact registration."""
    amendments = sorted(out.glob('amendment-*.json'))
    if not amendments:
        assert not reg.get('producerSha256') or sha(producer) == reg['producerSha256'], 'Producer drift'
        return None
    amendment = load(amendments[-1])
    assert amendment['preregistrationSha256'] == sha(out / 'preregistration.json'), 'Amendment binds another registration'
    assert sha(producer) == amendment['producerSha256'], 'Producer drift against amendment'
    return amendments[-1].name


def host_stop_reason(res):
    """A registered host heat guard (resources.hostStopMarker) ends in-flight games at once, not at a game boundary:
    its stop marker (a HOLD) or a stale watcher heartbeat (a lost network). heat_guard.py beside this file (a sealing
    namespace freezes and binds its own copy; a missing one raises) defines the heartbeat path and age limit once."""
    marker = res.get('hostStopMarker')
    if not marker:return None
    import importlib.util, sys   # load the bound copy beside this file by path: works under python -I, no sys.path change
    name = 'cohort_replay_bound_heat_guard';module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().with_name('heat_guard.py'))
        module = importlib.util.module_from_spec(spec);sys.modules[name] = module   # dataclasses resolve the module by name
        spec.loader.exec_module(module)
    return module.stop_reason(marker)


def run(reg, out, gate=gate, clock=now):
    res = reg['resources'];assert low_priority(res), 'Replay must run at the registered nice'
    for key, value in reg['runtime']['environment'].items():assert os.environ.get(key) == value, key
    with open(out / 'run.lock', 'a') as lock:
        lock_namespace(lock)
        return locked_run(reg, out, gate, clock)


def locked_run(reg, out, gate, clock):
    res = reg['resources'];check_bindings(reg);check_prior(reg);files = {};cases = []
    started, final = verdicts(out)
    for block in replay_blocks(reg):
        block_files, block_cases = check_block(reg, block, replay=False);files |= block_files;cases += block_cases
    manifest = out / 'input-manifest.json'
    if manifest.exists():
        assert load(manifest) == files, 'Original files changed since the first run'
    else:
        assert not started, 'Ledger without input manifest'
        for case in cases:assert not (Path(case['game']) / 'native-replay.json').exists(), 'Receipt exists before replay: ' + case['id']
        with manifest.open('x') as stream:json.dump(files, stream, indent=1);stream.write('\n')
    write = threading.Lock();state = dict(phase='RUNNING', producerSha256=sha(__file__), preregistrationSha256=sha(out / 'preregistration.json'),
                                          inputManifestSha256=sha(manifest), yields=0, yieldSeconds=0.0, gate=None, newGames=0, modelCalls=0)
    def record(row):
        with write, (out / 'ledger.jsonl').open('a') as stream:stream.write(json.dumps(row | dict(utc=clock().isoformat())) + '\n');stream.flush();os.fsync(stream.fileno())
    for identifier in sorted(set(started) - set(final)):   # started by an earlier run, no verdict: retained, never rerun
        record(dict(event='verdict', id=identifier, block=started[identifier]['block'], verdict='INTERRUPTED_RETAINED', reason='no verdict before the earlier run ended'))
    _, final = verdicts(out)
    for identifier, row in sorted(final.items()):   # EXACT verdict whose receipt did not survive (e.g. power cut): retained, never rerun
        receipt = games_root(reg, row['block']) / identifier / 'native-replay.json'
        if row['verdict'] == 'EXACT' and (not receipt.exists() or sha(receipt) != row['receiptSha256']):
            record(dict(event='evidence-lost', id=identifier, block=row['block'], receiptBytes=receipt.stat().st_size if receipt.exists() else None,
                        reason='receipt on disk no longer matches the recorded EXACT verdict'))
    pending = deque(c for c in cases if c['id'] not in started);procs = {};stopping = threading.Event()
    stop_starting = datetime.datetime.fromisoformat(reg['deadline']['stopStartingUtc']);hard = datetime.datetime.fromisoformat(reg['deadline']['hardStopUtc'])
    def replay(case):
        runtime = block_runtime(reg, case['block'])
        game = Path(case['game']);logs = out / 'logs' / stage(case['block']);logs.mkdir(parents=True, exist_ok=True);log = logs / (case['id'] + '.log')
        begin = time.monotonic();verdict = dict(event='verdict', id=case['id'], block=case['block'])
        try:
            with log.open('x') as stream:
                proc = subprocess.Popen([*runtime['verifier'], str(game), str(runtime['timeoutMs'])], cwd=runtime['cwd'],
                                        stdout=stream, stderr=subprocess.STDOUT, start_new_session=True);procs[case['id']] = proc
                try:code = proc.wait(timeout=runtime['processTimeoutSeconds'])
                except subprocess.TimeoutExpired:kill_tree(proc);proc.wait();code = 'timeout'
            receipt = game / 'native-replay.json';failure = game / 'native-replay-failure-r2.json'
            durable(log, receipt, failure, game, logs)
            verdict |= dict(returncode=code, logSha256=sha(log), seconds=round(time.monotonic() - begin, 1))
            if failure.exists():verdict['failureSha256'] = sha(failure)
            if stopping.is_set() and code != 0:verdict['verdict'] = 'INTERRUPTED_RETAINED'
            elif code == 'timeout':verdict['verdict'] = 'TIMEOUT_RETAINED'
            elif code != 0 or not receipt.exists():verdict['verdict'] = 'FAILED_RETAINED'
            else:
                value = load(receipt);verdict |= dict(receiptSha256=sha(receipt), choices=value['choices'])
                exact = value['status'] == EXACT and value['modelOrNNCalls'] == 0 and value['publicAndBothPrivateTracesEqualExceptWallclock'] is True
                verdict['verdict'] = 'EXACT' if exact else 'NONEXACT_RETAINED'
        except BaseException as error:verdict |= dict(verdict='FAILED_RETAINED', error=repr(error))
        finally:procs.pop(case['id'], None)
        record(verdict)
    def status(**extra):
        _, done = verdicts(out);count = {}
        for row in done.values():count[row['verdict']] = count.get(row['verdict'], 0) + 1
        save(out / 'status.json', state | extra | dict(observedUtc=clock().isoformat(), verdicts=count, pending=len(pending)))
    stable = None;yielded = None;running = {};last = 0.0
    try:
        with concurrent.futures.ThreadPoolExecutor(res['workers']) as pool:
            while pending or running:
                for future in [f for f in running if f.done()]:running.pop(future);future.result()
                moment = clock()
                host_stop = host_stop_reason(res)
                if moment >= hard or host_stop:
                    stopping.set();state['stopCause'] = 'hard deadline' if moment >= hard else 'host stop: ' + host_stop
                    for proc in list(procs.values()):kill_tree(proc)
                    concurrent.futures.wait(running);running.clear();break
                if 'stopCause' not in state and (moment >= stop_starting or Path(res['stopMarker']).exists()):
                    state['stopCause'] = 'deadline' if moment >= stop_starting else 'stop marker'
                if 'stopCause' in state or not pending:
                    if not running:break
                    time.sleep(1);continue
                if len(running) < res['workers']:
                    reasons, observed = gate(res);state['gate'] = observed | dict(reasons=reasons)
                    if reasons:
                        stable = None
                        if yielded is None:yielded = time.monotonic();state['yields'] += 1
                    else:
                        stable = stable or time.monotonic()
                        if yielded is not None and time.monotonic() - stable >= res['stableSeconds']:
                            state['yieldSeconds'] += time.monotonic() - yielded;yielded = None
                        if yielded is None and state.get('admitted') is None and time.monotonic() - stable >= res['stableSeconds']:
                            state['admitted'] = moment.isoformat()
                        while yielded is None and state.get('admitted') and pending and len(running) < res['workers']:
                            case = pending.popleft();record(dict(event='start', id=case['id'], block=case['block']))
                            running[pool.submit(replay, case)] = case
                if time.monotonic() - last > 30:status();last = time.monotonic()
                time.sleep(0.5)
        status()
        _, done = verdicts(out);unchanged = all(sha(path) == digest for path, digest in files.items())
        exact = sum(r['verdict'] == 'EXACT' for r in done.values());complete = not pending and len(done) == len(cases)
        state.update(phase=('COMPLETE_EXACT' if exact == len(cases) else 'COMPLETE_WITH_RETAINED_FAILURES') if complete and unchanged
                     else 'STOPPED_RETAINED' if unchanged else 'FAILED_ORIGINALS_CHANGED',
                     replayed=len(done), exact=exact, unstarted=len(pending), originalFilesUnchanged=unchanged)
    except BaseException as error:
        stopping.set()
        for proc in list(procs.values()):kill_tree(proc)
        state.update(phase='FAILED_RETAINED', error=repr(error));raise
    finally:
        status()
    return state


def close(reg, out):
    """Recompute the cohort result from files on disk and the ledger; any drift fails loud."""
    check_bindings(reg);prior = check_prior(reg);started, final = verdicts(out)
    manifest = out / 'input-manifest.json';files = load(manifest)
    for path, digest in files.items():assert sha(path) == digest, 'Original changed: ' + path
    blocks = [];retained = []
    for block in range(reg['cohort']['blocks']):
        if block in prior:blocks.append(prior[block] | dict(block=block, retainedFailures=[], unstarted=0));continue
        root = games_root(reg, block);ids = [s['id'] for s in block_slots(reg, block)];exact = 0;failures = [];lines = []
        for identifier in ids:
            game = root / identifier;extra = {p.name for p in game.iterdir()} - set(ORIGINALS)
            assert extra <= ADDED, f'Unexpected file in {identifier}: {sorted(extra - ADDED)}'
            row = final.get(identifier)
            if row is None:
                assert identifier not in started and not (game / 'native-replay.json').exists(), 'Unrecorded replay: ' + identifier
                continue
            if row['verdict'] == 'EXACT':
                assert sha(game / 'native-replay.json') == row['receiptSha256'], 'Receipt drift: ' + identifier;exact += 1
                lines.append(identifier + ' ' + row['receiptSha256'])
            else:
                if row['verdict'] == 'EVIDENCE_LOST_RETAINED':
                    receipt = game / 'native-replay.json'
                    assert not receipt.exists() or sha(receipt) != row['receiptSha256'], 'Evidence marked lost but intact: ' + identifier
                failures.append(dict(id=identifier, verdict=row['verdict']));retained.append(dict(block=block) | failures[-1])
        blocks.append(dict(block=block, stage=stage(block), exact=exact, retainedFailures=failures, unstarted=len(ids) - exact - len(failures),
                           receiptSetSha256=hashlib.sha256('\n'.join(lines).encode()).hexdigest()))
    exact = sum(b['exact'] for b in blocks);total = sum(len(block_slots(reg, b)) for b in range(reg['cohort']['blocks']))
    unstarted = sum(b['unstarted'] for b in blocks)
    return dict(schema='uu-cohort-exact-replay-closure@1', observedUtc=now().isoformat(),
                phase='CLOSED_EXACT' if exact == total else 'CLOSED_WITH_RETAINED_FAILURES' if unstarted == 0 else 'CLOSED_PARTIAL_RETAINED',
                pass_=exact == total, games=total, exact=exact, retainedFailures=retained, unstarted=unstarted,
                originalFilesVerified=len(files), ledgerSha256=sha(out / 'ledger.jsonl') if (out / 'ledger.jsonl').exists() else None, inputManifestSha256=sha(manifest),
                preregistrationSha256=sha(out / 'preregistration.json'), producerSha256=sha(__file__), blocks=blocks,
                newGames=0, modelCalls=0, trainingEligible=False, productionAdmission=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['preflight', 'run', 'close']);parser.add_argument('registration', type=Path)
    args = parser.parse_args();reg = load(args.registration);out = args.registration.resolve().parent
    amendment = check_producer(reg, out, __file__)
    if amendment:reg['resources'] = reg['resources'] | load(out / amendment).get('resources', {})   # infra-only overrides
    if args.command == 'preflight':
        check_bindings(reg);prior = check_prior(reg);count = 0
        for block in replay_blocks(reg):files, cases = check_block(reg, block, replay=True);count += len(files)
        print(json.dumps(dict(pass_=True, priorExactBlocks=sorted(prior), replayBlocks=len(replay_blocks(reg)), originalFiles=count)))
    elif args.command == 'run':
        signal.signal(signal.SIGTERM, lambda *_:(_ for _ in ()).throw(SystemExit(143)))  # in-flight games finish and record
        print(json.dumps({k:v for k, v in run(reg, out).items() if k != 'gate'}))
    else:
        result = close(reg, out)
        with (out / 'closure.json').open('x') as stream:json.dump(result, stream, indent=1);stream.write('\n')
        print(json.dumps({k:v for k, v in result.items() if k != 'blocks'}))
        raise SystemExit(0 if result['pass_'] else 3)


if __name__ == '__main__':main()
