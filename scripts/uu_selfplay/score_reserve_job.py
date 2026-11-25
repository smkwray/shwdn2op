"""Bounded, resumable offline diagnostics over an immutable native POV index."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import time


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


# Reserve diagnostics score with the reward generation training uses and the advisor serves;
# test_reward_parity binds this to generation_train.SERVED_REWARD.
RESERVE_REWARD = 'AggressiveShapedReward'


def require_served_reward(model):
    """The native return targets use the source's default reward; it must be the served one."""
    name = type(model.reward_function).__name__
    if name != RESERVE_REWARD:
        raise ValueError(f'Reserve scoring requires {RESERVE_REWARD}, not {name}')
    return name


def validate(job):
    if (job['schema'] != 'uu-reserve-score-job@1'
            or job['purpose'] not in ('qualification', 'diagnostic')
            or job['trainingEligible'] is not False or job['certification'] is not False):
        raise ValueError('An explicit offline diagnostic or qualification job is required')
    if sha(__file__) != job['producerSha256']:
        raise ValueError('Diagnostic producer changed')
    for item in job['bindings'].values():
        if sha(item['path']) != item['sha256']:
            raise ValueError('Diagnostic binding changed: ' + item['path'])
    proof = json.loads(Path(job['bindings']['gpuScorerProof']['path']).read_bytes())
    if (proof['phase'] != 'PASS_NATIVE_GPU_RESERVE_SCORER_COMPONENT'
            or proof['pass'] is not True or proof['weightsUnchanged'] is not True
            or proof['newGames'] != 0 or proof['optimizerUpdates'] != 0):
        raise ValueError('Qualified GPU scorer proof required')
    registration = json.loads(Path(job['bindings']['gpuScorerRegistration']['path']).read_bytes())
    if (registration['producerPins']['reserve_scores.py'] != job['bindings']['scorer']['sha256']
            or any(job[name] != registration[name] for name in ('source', 'runtime'))
            or any(job['bindings'][name] != registration['bindings'][name]
                   for name in ('sourceManifest', 'runtimeManifest'))
            or [r['inputSha256'] for r in proof['rows'] if not r['synthetic']]
               != [r['sha256'] for r in registration['inputs']]):
        raise ValueError('GPU-qualified scorer/source identity changed')
    for name in ('source', 'runtime'):
        manifest = json.loads(Path(job['bindings'][name + 'Manifest']['path']).read_bytes())
        for relative, digest in manifest.items():
            path = Path(relative)
            if path.is_absolute() or '..' in path.parts or sha(Path(job[name]) / path) != digest:
                raise ValueError('Frozen source/runtime changed')
    index = json.loads(Path(job['bindings']['index']['path']).read_bytes())
    inputs, models = index['inputs'], job['models']
    if (len(inputs) != job['expectedPOVs'] or not inputs
            or len({row['sha256'] for row in inputs}) != len(inputs)
            or not models or len({row['name'] for row in models}) != len(models)):
        raise ValueError('Complete unique model/input membership required')
    if job['purpose'] == 'diagnostic':
        if (index['complete'] is not True or index['trainingEligible'] is not False
                or index['reservedFromFutureTraining'] is not True
                or index['fullNativeLoaderAudit'] is not True
                or len(index['battles']) != job['expectedBattles']):
            raise ValueError('Qualified complete reserved index required')
        pairs = [i for row in index['battles'] for i in row['povIndexes']]
        if sorted(pairs) != list(range(len(inputs))) or any(
                len(row['povIndexes']) != 2 or {
                    inputs[i]['player'] for i in row['povIndexes']} != {'p1', 'p2'}
                or any(inputs[i]['battle_tag'] != row['battleTag'] for i in row['povIndexes'])
                for row in index['battles']):
            raise ValueError('Exact paired battle/POV membership required')
    for row in inputs + models:
        if sha(row['path']) != row['sha256']:
            raise ValueError('Frozen input/checkpoint changed: ' + row['path'])
    if any(re.fullmatch('[a-z0-9]+(?:[-_][a-z0-9]+)*', row['name']) is None for row in models):
        raise ValueError('Portable model names required')
    return inputs, models


def run(job_path, seconds, clock=time.monotonic):
    deadline = clock() + seconds
    job = json.loads(Path(job_path).read_bytes())
    inputs, models = validate(job)  # No model import or output mutation before validation.
    if not 1 <= seconds <= 90:
        raise ValueError('Each cooperative GPU slice is bounded by 90 seconds')
    import psutil
    if psutil.Process().nice() < 19 or psutil.virtual_memory().available < 40 * 2**30:
        raise RuntimeError('Low-priority execution and 40 GiB headroom required')
    out = Path(job['out']); out.mkdir(exist_ok=True)
    binding = dict(jobSha256=sha(job_path), producerSha256=sha(__file__))
    path = out / 'binding.json'
    if path.exists():
        if json.loads(path.read_bytes()) != binding:
            raise ValueError('Refusing to adopt a different diagnostic binding')
    else:
        if any(out.iterdir()):
            raise ValueError('Refusing an unbound existing output')
        path.write_text(json.dumps(binding, indent=2) + '\n')
    spec = importlib.util.spec_from_file_location('diagnostic_journal', job['bindings']['journalProducer']['path'])
    journal = importlib.util.module_from_spec(spec); spec.loader.exec_module(journal)
    sys.path[:0] = [str(Path(job['bindings']['scorer']['path']).parent), job['source'],
                   str(Path(job['runtime']) / 'scripts/metamon_port')]
    import common
    common.OUT = out / 'work'; common.setup('torch-cpu')
    import torch
    from torch_backend import TorchBackend
    import reserve_scores
    if sha(reserve_scores.__file__) != job['bindings']['scorer']['sha256']:
        raise ValueError('Selected scorer import differs from the qualified producer')
    score_native = reserve_scores.score_native
    from metamon.data.parsed_replay_dset import MetamonDataset
    from metamon.rl.metamon_to_amago import MetamonAMAGODataset
    torch.set_float32_matmul_precision('highest')
    report, reference = {}, None
    calls = [0]
    def count(*unused):
        calls[0] += 1
    for model in models:
        files = sorted(out.glob(model['name'] + '-povs-*.jsonl'))
        completed, partial = journal.checkpoint_rows(files, inputs, model['sha256'])
        if any(row['_jobSha256'] != binding['jobSha256'] for row in completed.values()):
            raise ValueError('Diagnostic journal belongs to another job')
        backend = None
        hook = None
        try:
            if len(completed) < len(inputs) and clock() < deadline:
                backend = TorchBackend('torch-cpu', model['path'], Path(job['source']), 0)
                backend.device = torch.device('cuda'); backend.policy.to(backend.device); backend.reset()
                torch.set_num_threads(1)
                hook = backend.policy.actor.register_forward_pre_hook(count)
                require_served_reward(backend.model)
                empty = out / 'empty-dataset'; empty.mkdir(exist_ok=True)
                dataset = MetamonDataset(str(empty), backend.model.observation_space,
                    backend.model.action_space, backend.model.reward_function, formats=[], max_seq_len=None)
                processor = MetamonAMAGODataset(dataset)
                target = out / (model['name'] + '-povs-' + str(len(files)).zfill(4) + '.jsonl')
                target.touch(exist_ok=False)
                for index, item in enumerate(inputs):
                    if index in completed:
                        continue
                    if clock() >= deadline:
                        break
                    if psutil.virtual_memory().available < 40 * 2**30:
                        raise RuntimeError('Diagnostic runtime memory floor')
                    native = processor._process_data(dataset.load_filename(item['path']))
                    row = score_native(backend, native, include_series=True, full_sequence=True)
                    row['returnTargetsSha256'] = hashlib.sha256(json.dumps(
                        row['observedReturns'], separators=(',', ':'), allow_nan=False).encode()).hexdigest()
                    if job['purpose'] == 'diagnostic':
                        for key in ('probabilities', 'criticPredictions', 'observedReturns'):
                            del row[key]
                    row.update(_inputIndex=index, _inputSha256=item['sha256'],
                               _modelSha256=model['sha256'], _jobSha256=binding['jobSha256'])
                    journal.append_checkpoint(target, row); completed[index] = row
        finally:
            if hook is not None:
                hook.remove()
            if backend is not None:
                backend.close()
        rows = [completed[i] for i in sorted(completed)]
        report[model['name']] = dict(completedPOVs=len(rows), retainedPartialJournals=partial, rows=rows)
        if len(rows) == len(inputs):
            targets = [(r['gamma'], r['rewardMultiplier'], r['returnTargetsSha256']) for r in rows]
            if reference is not None and targets != reference:
                raise ValueError('Checkpoint comparison changed native return targets')
            reference = targets
            if sum(r['states'] for r in rows) != job['expectedDecisions']:
                raise ValueError('Full native decision count changed')
        else:
            break
    complete = len(report) == len(models) and all(r['completedPOVs'] == len(inputs) for r in report.values())
    validate(job)  # Any source/input drift leaves journals retained and no completion receipt.
    result = dict(phase='COMPLETE_OFFLINE_DIAGNOSTIC' if complete else 'PAUSED_SLICE_BOUNDARY',
                  complete=complete, trainingEligible=False, certification=False,
                  jobSha256=binding['jobSha256'], models=report, newGames=0, optimizerUpdates=0,
                  modelCallsThisSlice=calls[0])
    temp = out / 'result.tmp'; temp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    temp.replace(out / 'result.json')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True, type=Path)
    parser.add_argument('--slice-seconds', type=int, default=90)
    args = parser.parse_args()
    result = run(args.job, args.slice_seconds)
    print(json.dumps(dict(phase=result['phase'], complete=result['complete'])))
