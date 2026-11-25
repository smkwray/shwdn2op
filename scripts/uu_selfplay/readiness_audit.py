"""Read-only, standard-library receipt and training-plan checks; never imports a trainer."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_bound(path, expected):
    data = Path(path).read_bytes()
    if digest(data) != expected:
        raise ValueError(f'Receipt hash mismatch: {path}')
    return json.loads(data)


def verify_block(report, slots, newline='\n'):
    """Match a complete receipt to exact serialized slot bytes, never a stage number alone."""
    encoded = (json.dumps(slots, separators=(',', ':')) + newline).encode()
    rate = report['throughput']
    if (report.get('pass') is not True or not (report.get('qualificationOnly') is False or
                ('qualificationOnly' not in report and report.get('phase') == 'RAW_BLOCK_COMPLETE_ADMISSION_PENDING'
                 and report.get('trainingEligible') is False and report.get('optimizerStarted') is False))
            or report['slotsSha256'] != digest(encoded)
            or report['games'] != len(slots)
            or rate['startedGames'] != len(slots) or rate['completed'] != len(slots)
            or rate['failed'] != 0 or rate['censored'] != 0
            or len({row['id'] for row in slots}) != len(slots)):
        raise ValueError('Complete block does not bind the declared unique slots')
    return [row['id'] for row in slots]


def verify_start(row, slot):
    """Bind the observed start to its declared families, models and deterministic seed."""
    seed_bytes=hashlib.sha256(str(slot['policySeed']).encode()).digest()
    expected=[int.from_bytes(seed_bytes[i:i+2],'big') for i in (0,2,4,6)]
    if (row['id'] != slot['id'] or row['slot'] != slot
            or row['policySeed'] != slot['policySeed'] or row['seed'] != expected
            or row['families'] != slot['families']
            or any(row['actors'][side]['name'] != slot['models'][side] for side in ('p1','p2'))
            or ('matchSeedVector' in slot and slot['matchSeedVector'] != expected)):
        raise ValueError('Observed start differs from the declared slot')


class Census:
    """Only explicitly named games enter quota cells. Aggregate-only records stay separate."""
    def __init__(self, slots):
        self.slots = {r['id']: r for r in slots}
        if len(self.slots) != len(slots):
            raise ValueError('Duplicate declared slot')
        self.games = {}

    def add(self, identifier, device, state, evidence):
        if identifier not in self.slots:
            raise ValueError('Undeclared game')
        if state not in ('complete', 'censored', 'failed', 'unknown'):
            raise ValueError('Unknown terminal classification')
        old = self.games.get(identifier)
        if old and (old['device'], old['state']) != (device, state):
            raise ValueError('Conflicting exposure or terminal state: ' + identifier)
        if not old:
            self.games[identifier] = dict(device=device, state=state, evidence=evidence)

    def summary(self):
        devices, cells = {}, {}
        for identifier, row in self.games.items():
            slot = self.slots[identifier]
            count = devices.setdefault(row['device'], Counter())
            count['started'] += 1
            count[row['state']] += 1
            if row['state'] == 'complete':
                count['raw_' + slot['split']] += 1
            for role, seat in [('learner', slot['learnerSeat']),
                               ('opponent', 'p2' if slot['learnerSeat'] == 'p1' else 'p1')]:
                key = (row['device'], slot['split'], role, slot['families'][seat],
                       slot['learnerSeat'], slot['opponentGroup'])
                cell = cells.setdefault(key, Counter())
                cell['started'] += 1
                cell[row['state']] += 1
        return dict(byDevice={d:dict(c) for d,c in devices.items()}, quotaCells=[
            dict(zip(['device','split','rosterRole','family','learnerSeat','opponentGroup'], key),
                 **dict(count)) for key,count in sorted(cells.items())])


def validate_plan(config):
    """Metadata only: no opening manifest paths, model imports, subprocesses or optimizer."""
    recipe = config['recipe']
    if recipe['microbatch'] * recipe['gradientAccumulation'] != recipe['effectiveBatch']:
        raise ValueError('Effective batch mismatch')
    if recipe['updates'] != recipe['epochs'] * recipe['stepsPerEpoch']:
        raise ValueError('Epoch/update mismatch')
    povs = config['data']['minimumEligiblePOVs']
    samples = recipe['updates'] * recipe['effectiveBatch']
    if samples > povs * config['data']['maximumMeanPOVPasses']:
        raise ValueError('Exposure cap exceeded')
    if not recipe['criticWarmupIncludedInUpdates']:
        raise ValueError('Warmup must be charged inside update cap')
    if recipe['criticWarmupUpdates'] + recipe['actorRampUpdates'] > recipe['updates']:
        raise ValueError('Ramp exceeds training budget')
    if abs(recipe['maxLearningRate'] / recipe['actorRampUpdates'] - recipe['firstActorLearningRate']) > 1e-18:
        raise ValueError('First actor LR mismatch')
    if config['trainingEnabled'] is not False:
        raise ValueError('Readiness config cannot authorize training')
    if config['arms']['order'] != ['clean', 'selected'] or not config['arms']['matchedDataOrderSeedBackend']:
        raise ValueError('Matched sequential arms required')
    if recipe['behaviorCloningCoefficient'] != 0 or recipe['teacherTargets']:
        raise ValueError('Unexpected training objective')
    if config['data']['oldPrefixEligible'] or config['data']['minimumEligibleBattles'] < 100000:
        raise ValueError('Fresh data requirement violated')
    checkpoints = recipe['checkpointUpdates']
    if (not checkpoints or checkpoints != sorted(set(checkpoints)) or checkpoints[-1] != recipe['updates']
            or any(n <= 0 or n > recipe['updates'] for n in checkpoints)):
        raise ValueError('Invalid checkpoint cadence')
    unresolved = [key for key,value in config['requiredBindings'].items() if value is None]
    gates = [r['id'] for r in config['gates'] if r['status'] != 'PASS']
    return dict(schema='training-readiness-dry-run@1', structuralValidation='PASS',
                productionAdmission='BLOCKED' if unresolved or gates else 'DISABLED_REVIEW_ONLY',
                unresolvedBindings=unresolved, nonpassingGates=gates,
                sampledPOVsPerArm=samples, meanPOVPassesAtMinimum=samples/povs,
                trainingDataFilesRead=0, modelCalls=0, optimizerSteps=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--dry-run', required=True, action='store_true')
    args = parser.parse_args()
    result = validate_plan(json.loads(args.config.read_bytes()))
    print(json.dumps(result, indent=2))
    return 2 if result['productionAdmission'] == 'BLOCKED' else 0


if __name__ == '__main__':
    raise SystemExit(main())
