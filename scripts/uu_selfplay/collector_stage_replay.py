"""Exactly replay one finished collection stage on the collector itself, with the shared cohort producer.

The stage's completed games are copied (hash-checked) into a replay namespace, sealed as a one-block
`uu-cohort-exact-replay@1` registration and replayed by `cohort_replay.py` (a frozen copy in the namespace):
same recorded-choice native verifier contract, ledger, verdict rows, retention and closure as the cohort
replay elsewhere. The collector's own stage files are only read. Every completed game is replayed; nothing
is sampled, rerun or replaced.

    collector_stage_replay.py prepare REQUEST     copy + seal NAMESPACE (= REQUEST's folder); never overwrites
    collector_stage_replay.py run NAMESPACE       low priority, then cohort_replay run + close (exit 0 all exact,
                                                  3 retained failures, other = error)
    collector_stage_replay.py replay REQUEST      prepare then run (one call per finished stage)
    collector_stage_replay.py extract REG BLOCK OUT   on the reference host: that block's verdicts from a sealed
                                                  cohort registration and its ledger, receipts re-hashed
    collector_stage_replay.py compare REFERENCE NAMESPACE OUT   per-game parity of two replays of one block
"""
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REQUEST_SCHEMA = 'uu-collector-stage-replay-request@1'
REQUEST_KEYS = {'schema', 'label', 'stageRoot', 'selectedIds', 'sourceFiles', 'runtime', 'runtimeFiles', 'resources',
                'deadline'}
RUNTIME_KEYS = {'cwd', 'verifier', 'timeoutMs', 'processTimeoutSeconds', 'engineVersions', 'environment'}
JOURNALS = ['games-started.jsonl', 'games.jsonl']
ORIGINALS = ['summary.json', 'replay-inputs.json', 'trajectory.jsonl', 'replay.log', 'p1-private.jsonl', 'p2-private.jsonl']
PRODUCER = Path(__file__).resolve().parent / 'cohort_replay.py'


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):digest.update(chunk)
    return digest.hexdigest()


def load(path):return json.loads(Path(path).read_bytes())


def write_new(path, value):
    with Path(path).open('x') as stream:json.dump(value, stream, indent=1);stream.write('\n');stream.flush();os.fsync(stream.fileno())


def producer(path):
    """Import a cohort_replay copy by path (the namespace's frozen producer, or the one that wrote a ledger)."""
    spec = importlib.util.spec_from_file_location(f'cohort_replay_{sha(path)[:12]}', path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def bound_producer(registration, reg):
    """The cohort_replay copy that a sealed registration names by SHA256: beside it, or one of its bindings."""
    candidates = [Path(registration).parent / 'cohort_replay.py', *(Path(p) for p in reg['bindings'] if Path(p).name == 'cohort_replay.py')]
    for path in candidates:
        if path.is_file() and sha(path) == reg['producerSha256']:return producer(path)
    raise ValueError('No bound producer matches the registration: ' + str(registration))


def check_request(request):
    if set(request) != REQUEST_KEYS or request['schema'] != REQUEST_SCHEMA:
        raise ValueError(f'Request keys differ: missing={sorted(REQUEST_KEYS - set(request))} extra={sorted(set(request) - REQUEST_KEYS)}')
    if set(request['runtime']) != RUNTIME_KEYS:raise ValueError('Request runtime keys differ')
    if not request['label'] or any(c in request['label'] for c in '<>:"/\\|?*'):raise ValueError('Label must be a portable name')
    if request['resources']['workers'] not in (1, 2, 3, 4):raise ValueError('A collector replays 1 to 4 battles at a time (heat- and memory-gated)')
    for key in ('stopStartingUtc', 'hardStopUtc'):datetime.datetime.fromisoformat(request['deadline'][key])


def selected_slots(root, selected):
    """Completed games in journal start order; an explicit selection must be exactly completed games of this stage."""
    starts = [json.loads(line) for line in (root / 'games-started.jsonl').read_text().splitlines()]
    ends = [json.loads(line) for line in (root / 'games.jsonl').read_text().splitlines()]
    completed = {r['id'] for r in ends if r['status'] == 'completed'}
    if len({r['id'] for r in starts}) != len(starts):raise ValueError('Duplicate started game')
    ids = [r['id'] for r in starts if r['id'] in completed] if selected is None else list(selected)
    if not ids or len(set(ids)) != len(ids):raise ValueError('Empty or duplicate selection')
    if not set(ids) <= completed:raise ValueError('Selected game not completed: ' + sorted(set(ids) - completed)[0])
    slots = [r['slot'] for r in starts if r['id'] in set(ids)]
    if [s['id'] for s in slots] != ids:raise ValueError('Selection differs from journal start order')
    return slots, len(starts) - len(slots)


def prepare(request_path):
    """Copy the stage's completed games and journals, verify every byte, and seal the one-block registration."""
    request_path = Path(request_path).resolve();out = request_path.parent;request = load(request_path);check_request(request)
    if (out / 'preregistration.json').exists():raise FileExistsError(out / 'preregistration.json')
    source = Path(request['stageRoot']);slots, unselected = selected_slots(source, request['selectedIds'])
    expected = request['sourceFiles']
    names = JOURNALS + [f'{s["id"]}/{n}' for s in slots for n in ORIGINALS]
    if expected is not None and set(expected) != set(names):raise ValueError('Bound source file set differs from the selection')
    games = out / 'games' / request['label'];copied = {}
    for name in names:
        origin = source / name;digest = sha(origin)
        if expected is not None and digest != expected[name]:raise ValueError('Source differs from its bound hash: ' + name)
        target = games / name;target.parent.mkdir(parents=True, exist_ok=True)
        with origin.open('rb') as reader, target.open('xb') as writer:
            shutil.copyfileobj(reader, writer);writer.flush();os.fsync(writer.fileno())
        if sha(target) != digest or sha(origin) != digest:raise ValueError('Copy or source changed while copying: ' + name)
        copied[target.relative_to(out).as_posix()] = digest
    runtime_root = Path(request['runtime']['cwd'])
    files = request['runtimeFiles']
    if files is None:   # bind the stage's runtime as found, so it cannot drift during the replay
        files = {p.relative_to(runtime_root).as_posix(): sha(p) for p in sorted(runtime_root.rglob('*'))
                 if p.is_file() and 'node_modules' not in p.relative_to(runtime_root).parts}
    write_new(out / 'copied-input-manifest.json', copied);write_new(out / 'runtime-manifest.json', files)
    shutil.copyfile(PRODUCER, out / 'cohort_replay.py');shutil.copyfile(__file__, out / 'collector_stage_replay.py')
    runtime = dict(request['runtime'], manifests={str(out / 'copied-input-manifest.json'): str(out),
                                                   str(out / 'runtime-manifest.json'): str(runtime_root)})
    verifier = Path(runtime['verifier'][-1])
    frozen = [request_path, out / 'cohort_replay.py', out / 'collector_stage_replay.py', verifier]
    if request['resources'].get('hostStopMarker'):   # the frozen producer imports heat_guard from its own folder
        shutil.copyfile(PRODUCER.parent / 'heat_guard.py', out / 'heat_guard.py');frozen.append(out / 'heat_guard.py')
    bindings = {str(p): sha(p) for p in frozen}
    journals = {name: copied[f'games/{request["label"]}/{name}'] for name in JOURNALS}
    registration = dict(schema='uu-cohort-exact-replay@1', registeredUtc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        purpose='Full exact replay of one finished collector stage on its collector; zero new games, zero model calls.',
                        producerSha256=sha(out / 'cohort_replay.py'), stage=request['label'], sourceRoot=str(source),
                        unselectedStartedGames=unselected,
                        cohort=dict(blocks=1, games=len(slots), sources=[dict(gamesRoot=str(games), slots=slots, journals=journals,
                                                                               runtime='stage')]),
                        priorExact=[], replayBlocks=[0], runtime=runtime, runtimeProfiles=dict(stage=runtime), bindings=bindings,
                        resources=request['resources'], deadline=request['deadline'],
                        passRule='PASS iff every selected completed game holds an EXACT verdict (verifier exit 0, receipt status '
                                 'PASS_EXACT_RECORDED_CHOICE_NATIVE_REPLAY, modelOrNNCalls 0, public and both private traces equal) '
                                 'and every copied original and journal is byte-identical to the input manifest.')
    write_new(out / 'preregistration.json', registration)
    result = dict(phase='SEALED_UNSTARTED', namespace=str(out), stage=request['label'], games=len(slots), unselectedStartedGames=unselected,
                  copiedFiles=len(copied), runtimeFiles=len(files), preregistrationSha256=sha(out / 'preregistration.json'))
    print(json.dumps(result));return result


def run(namespace):
    """The namespace's frozen shared producer: run (resumes; never reruns), then the independent closure."""
    namespace = Path(namespace).resolve();registration = namespace / 'preregistration.json'
    reg = load(registration)
    if sha(namespace / 'cohort_replay.py') != reg['producerSha256']:raise ValueError('Frozen producer drift')
    from block_portable import lowest_priority   # idle class / nice >= 19, inherited by the verifier
    lowest_priority();env = os.environ | reg['runtime']['environment']
    for command in ('run', 'close'):
        if command == 'close' and (namespace / 'closure.json').exists():break
        code = subprocess.run([sys.executable, str(namespace / 'cohort_replay.py'), command, str(registration)], env=env).returncode
        if code:return code
    return 0


def extract(registration, block, out):
    """Reference verdicts of one block: the ledger read by the producer that wrote it; EXACT receipts re-hashed."""
    registration = Path(registration).resolve();namespace = registration.parent;reg = load(registration)
    cr = bound_producer(registration, reg);source = reg['cohort']['sources'][block]
    _, final = cr.verdicts(namespace);ids = [s['id'] for s in source['slots']]
    rows = {i: final[i] for i in ids if i in final}
    for identifier, row in rows.items():
        if row['verdict'] == 'EXACT' and sha(Path(source['gamesRoot']) / identifier / 'native-replay.json') != row['receiptSha256']:
            raise ValueError('Reference receipt differs from its ledger row: ' + identifier)
    result = dict(schema='uu-collector-replay-reference@1', registration=str(registration), registrationSha256=sha(registration),
                  ledgerSha256=sha(namespace / 'ledger.jsonl'), block=block, gamesRoot=source['gamesRoot'], ids=ids,
                  journals=source['journals'], verdicts=rows, missing=[i for i in ids if i not in rows],
                  observedUtc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write_new(out, result);print(json.dumps(dict(block=block, games=len(ids), verdicts=len(rows), missing=len(result['missing']))))
    return result


PARITY_FIELDS = ('verdict', 'receiptSha256', 'choices')


def compare(reference, namespace, out):
    """PASS iff the reference block is fully verdicted, the collector replay is closed with nothing unstarted, both
    replayed the identical game set in the same order from identical journals, and every game has the identical
    verdict, receipt bytes (SHA256) and choice count."""
    ref = load(reference);namespace = Path(namespace).resolve();reg = load(namespace / 'preregistration.json')
    closure = load(namespace / 'closure.json');cr = bound_producer(namespace / 'preregistration.json', reg)
    _, final = cr.verdicts(namespace);source = reg['cohort']['sources'][0];ids = [s['id'] for s in source['slots']]
    mismatches = [dict(id=i, field=f, reference=ref['verdicts'][i].get(f), collector=final[i].get(f))
                  for i in ids if i in final and i in ref['verdicts'] for f in PARITY_FIELDS
                  if ref['verdicts'][i].get(f) != final[i].get(f)]
    checks = dict(referenceComplete=not ref['missing'] and len(ref['verdicts']) == len(ref['ids']),
                  collectorClosed=closure['unstarted'] == 0 and closure['originalFilesVerified'] > 0
                                  and closure['preregistrationSha256'] == sha(namespace / 'preregistration.json'),
                  identicalJournals=ref['journals'] == source['journals'],
                  identicalGameSet=set(ids) == set(ref['ids']) and len(ids) == len(ref['ids']),
                  identicalOrder=ids == ref['ids'], everyGameVerdicted=set(final) >= set(ids),
                  identicalVerdicts=not mismatches)
    counts = lambda rows: {v: sum(r['verdict'] == v for r in rows) for v in sorted({r['verdict'] for r in rows})}
    result = dict(schema='uu-collector-replay-parity@1', pass_=all(checks.values()), checks=checks, games=len(ids),
                  referenceVerdicts=counts(ref['verdicts'].values()), collectorVerdicts=counts([final[i] for i in ids if i in final]),
                  mismatches=mismatches, missingOnCollector=sorted(set(ref['ids']) - set(ids)),
                  extraOnCollector=sorted(set(ids) - set(ref['ids'])), collectorClosurePass=closure['pass_'],
                  referenceSha256=sha(reference), collectorLedgerSha256=sha(namespace / 'ledger.jsonl'),
                  collectorClosureSha256=sha(namespace / 'closure.json'),
                  observedUtc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    result['pass'] = result.pop('pass_');write_new(out, result)
    print(json.dumps(dict(pass_=result['pass'], games=len(ids), mismatches=len(mismatches), checks=checks)))
    return result


def main(argv):
    command, *args = argv
    if command == 'prepare':prepare(*args)
    elif command == 'run':raise SystemExit(run(*args))
    elif command == 'replay':raise SystemExit(run(prepare(*args)['namespace']))
    elif command == 'extract':extract(args[0], int(args[1]), args[2])
    elif command == 'compare':raise SystemExit(0 if compare(*args)['pass'] else 3)
    else:raise SystemExit(__doc__)


if __name__ == '__main__':main(sys.argv[1:])
