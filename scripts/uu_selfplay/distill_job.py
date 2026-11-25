"""Own a bounded distillation job, yielding only its own processes to priority work."""
import argparse
from datetime import datetime
import glob
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
from distill import dump, load_plan
from block_portable import lowest_priority
from gpu_job import blockers, capture_tree, live_owned, stop_owned

TERMINAL = {'completed', 'complete', 'succeeded', 'failed', 'cancelled', 'canceled', 'done'}


def resource_reasons(config):
    reasons = []
    if psutil.virtual_memory().available < 40 * 2**30:
        reasons.append('memory_below_40GiB')
    if psutil.cpu_percent(interval=1) > 85:
        reasons.append('host_cpu_above_85percent')
    for pattern in config['priorityJobGlobs']:
        for name in glob.glob(pattern):
            try:
                record = json.loads(Path(name).read_bytes())
                state = str(record.get('state', record.get('status', 'unknown'))).lower()
            except (OSError, ValueError):
                state = 'unreadable'
            if state not in TERMINAL:
                reasons.append('priority_job:' + Path(name).name)
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        names = [str(proc.info['name']).lower()] + [Path(x).name.lower() for x in (proc.info['cmdline'] or [])[:4]]
        if any(term in name for term in config.get('priorityProcessTerms', []) for name in names):
            reasons.append('priority_process:' + str(proc.pid))
    for path in config.get('busyPaths', []):
        if Path(path).exists():
            reasons.append('priority_runtime')
    return reasons


def supervised(command, receipt, deadline, config, gpu, out):
    """Existing guard owns the GPU lease; this outer guard adds CPU, broker and deadline limits."""
    if receipt.exists():
        raise FileExistsError(receipt)
    own = {os.getpid(), *[p.pid for p in psutil.Process().parents()]}
    captured, seen, released = {}, {}, {}
    reason = resource_reasons(config) + blockers(own)
    if time.time() >= deadline:
        reason.append('deadline')
    started = time.time()
    if reason:
        dump(receipt, {'status': 'WAIT_RESOURCE', 'reasons': reason, 'started': started})
        return 75
    inner = receipt.with_suffix('.gpu.json')
    if gpu:
        command = [sys.executable, str(Path(__file__).with_name('gpu_job.py')), '--receipt', str(inner),
                   '--min-available-gib', '40', '--', *command]
    with receipt.with_suffix('.log').open('x') as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        captured[proc.pid] = psutil.Process(proc.pid).create_time()
        dump(receipt.with_suffix('.started.json'), {'pid': proc.pid, 'started': started, 'gpu': gpu})
        reason = []
        try:
            while proc.poll() is None:
                owned = own | {p.pid for p in capture_tree(captured, ())}
                reason = resource_reasons(config)
                if time.time() >= deadline:
                    reason.append('deadline')
                # GPU guard checks eval holds, cohorts and foreign contexts each second.
                if not gpu:
                    reason += blockers(owned, captured, seen, released)
                if reason:
                    stop_owned(captured)
                    break
                time.sleep(2)
            code = proc.wait()
        finally:
            if live_owned(captured):
                stop_owned(captured)
        status = 'YIELDED' if reason else 'COMPLETED' if code == 0 else 'FAILED'
        if gpu and inner.exists():
            r = json.loads(inner.read_bytes())
            if r['status'] in ('YIELDED', 'WAIT_RESOURCE'):
                status, reason = r['status'], r['reasons']
        dump(receipt, {'status': status, 'started': started, 'ended': time.time(), 'returncode': code,
                       'reasons': reason, 'capturedProcesses': captured})
        return 75 if status in ('YIELDED', 'WAIT_RESOURCE') else code


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    a = p.parse_args()
    out = a.out.resolve()
    root = Path.cwd()
    lowest_priority()
    plan, _, _ = load_plan(out, root)
    config = json.loads(a.config.read_bytes())
    deadline = datetime.fromisoformat(plan['drainBy']).timestamp()
    scripts = Path(__file__).resolve().parent
    receipts = out / 'jobs'
    receipts.mkdir(exist_ok=True)
    stages = [('targets', out / 'targets-complete.json', True), ('train', out / 'selected.json', True),
              ('prepare', out / 'screen/seal.json', False), ('run', out / 'screen/run/terminal-receipt.json', False),
              ('score', out / 'screen/score.json', False), ('agreement', out / 'screen/agreement.json', False)]
    for stage, completion, gpu in stages:
        if completion.exists():
            continue
        tool = 'distill.py' if stage in ('targets', 'train') else 'distill_screen.py'
        cmd = [sys.executable, str(scripts / tool), stage, '--out', str(out), '--root', str(root)]
        if tool == 'distill_screen.py':
            cmd += ['--settings', config['settings']]
        while time.time() < deadline:
            load_plan(out, root)
            index = max([int(p.stem.split('-')[-1]) for p in receipts.glob(stage + '-*.json')
                         if p.stem.split('-')[-1].isdigit()], default=-1) + 1
            receipt = receipts / f'{stage}-{index:04d}.json'
            dump(out / 'job-status.json', {'status': 'ADMISSION', 'stage': stage, 'receipt': str(receipt)})
            code = supervised(cmd, receipt, deadline, config, gpu, out)
            if code == 0:
                if not completion.exists():
                    raise RuntimeError('Successful process lacks completion artifact')
                break
            started = receipt.with_suffix('.started.json').exists()
            if code != 75 or (stage in ('run', 'agreement') and started):
                dump(out / 'job-status.json', {'status': 'STOPPED_RETAINED', 'stage': stage, 'returncode': code,
                                              'receipt': str(receipt), 'noAutomaticRetry': True})
                return code or 1
            dump(out / 'job-status.json', {'status': 'WAIT_RESOURCE', 'stage': stage, 'receipt': str(receipt),
                                          'resume': 'sealed targets or latest complete training checkpoint only'})
            time.sleep(min(60, max(0, deadline - time.time())))
        else:
            dump(out / 'job-status.json', {'status': 'DEADLINE_RETAINED', 'stage': stage})
            return 75
    dump(out / 'job-status.json', {'status': 'COMPLETED', 'developmentOnly': True})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
