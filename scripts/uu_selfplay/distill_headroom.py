"""Conservative normal-priority CPU headroom admission for a sealed screen."""
import json
from pathlib import Path
import time

import psutil
from distill import sha


def busy_seconds(times):
    # Linux guest times are already included in user/nice; iowait is idle capacity.
    return sum(value for key, value in times._asdict().items()
               if key not in ('idle', 'iowait', 'guest', 'guest_nice'))


def processes():
    result = {}
    for p in psutil.process_iter():
        try:
            with p.oneshot():
                t = p.cpu_times()
                result[(p.pid, p.create_time())] = (p.nice(), t.user + t.system)
        except (psutil.NoSuchProcess, psutil.AccessDenied, ProcessLookupError):
            pass  # Unattributed CPU remains normal-priority in the system total.
    return result


def headroom(before, after, busy_delta, elapsed, cores=20):
    if elapsed <= 0 or busy_delta < 0:
        raise ValueError('Invalid CPU measurement interval')
    # Credit only observed work whose birth identity and low priority stayed stable.
    # Exited, new, inaccessible or reprioritized processes remain conservatively normal.
    low = sum(max(0., end[1] - before[key][1]) for key, end in after.items()
              if key in before and before[key][0] >= 10 and end[0] >= 10) / elapsed
    total = busy_delta / elapsed
    normal = max(0., total - low)
    return dict(totalBusyCores=total, observedLowPriorityCores=low,
                normalPriorityCoresUpperBound=normal, headroomCores=cores - normal)


def admission(resources):
    import attempt
    start = time.monotonic()
    busy = busy_seconds(psutil.cpu_times())
    before = processes()
    time.sleep(1)
    after = processes()
    delta = busy_seconds(psutil.cpu_times()) - busy
    elapsed = time.monotonic() - start
    sample = headroom(before, after, delta, elapsed)
    memory = attempt.available_gib()
    tts = attempt.tts_busy(resources['ttsJobs'])
    cores = psutil.cpu_count()
    return sample | dict(logicalCores=cores, sampleSeconds=elapsed, availableGiB=memory,
        ttsBusy=bool(tts), allowed=cores == 20 and sample['headroomCores'] >= 3
        and memory >= resources['minimumAvailableGiB'] and not tts)


def install_frozen_helper(out, root, entry):
    """Relocate one exact original sealed helper; never import the changed tree copy."""
    import importlib.util
    import sys
    import distill
    original = 'scripts/uu_eval/attempt_qualify.py'
    if entry['originalPath'] != original:
        raise ValueError('Unsupported helper relocation')
    expected = next(b['sha256'] for b in json.loads((out / 'execution-seal.json').read_bytes())['bindings']
                    if b['path'] == original)
    frozen = (root / entry['path']).resolve()
    if not frozen.is_relative_to(out / 'recovery') or entry['sha256'] != expected or sha(frozen) != expected:
        raise ValueError('Frozen helper differs from original execution seal')
    loaded = sys.modules.get('attempt_qualify')
    if loaded is not None and Path(loaded.__file__).resolve() != frozen:
        raise ValueError('Unsealed qualification helper already imported')
    prior_bound = distill.bound
    def relocated_bound(base, binding):
        if binding['path'] == original:
            if binding['sha256'] != expected or sha(frozen) != expected:
                raise ValueError('Frozen helper binding drift')
            return frozen
        return prior_bound(base, binding)
    distill.bound = relocated_bound
    if loaded is None:
        spec = importlib.util.spec_from_file_location('attempt_qualify', frozen)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules['attempt_qualify'] = module


def install(out, root):
    """Verify the immutable amendment chain and return its permitted resource override."""
    recovery = Path(out) / 'recovery'
    paths = [recovery / 'resource-amendment.json']
    if not paths[0].exists():
        return {}
    if (recovery / 'memory-amendment.json').exists():
        paths.append(recovery / 'memory-amendment.json')
    overrides = {}
    for path in paths:
        if sha(path) != path.with_suffix('.sha256').read_text().strip():
            raise ValueError('Resource amendment hash drift')
        amendment = json.loads(path.read_bytes())
        if amendment['schema'] != 'uu-distillation-resource-amendment@1':
            raise ValueError('Unknown resource amendment')
        for name, expected in amendment['bindings'].items():
            if sha(Path(root) / name) != expected:
                raise ValueError('Resource amendment binding drift: ' + name)
        change = amendment.get('resourceOverrides', {})
        if change and change != {'stopBelowAvailableGiB': 30}:
            raise ValueError('Only the 30 GiB emergency stop floor may change')
        overrides.update(change)
    if str(Path(__file__).resolve().relative_to(root)) not in amendment['bindings']:
        raise ValueError('Executing headroom producer is not sealed')
    if len(paths) > 1:
        install_frozen_helper(Path(out), Path(root), amendment['frozenHelper'])
    import ensemble_v2b
    ensemble_v2b.admission = admission
    return overrides
