"""Outcome-blind seal of a certification run's result files: SHA-256 and byte counts only, in an append-only ledger
kept outside the run directory.

    python seal_run.py seal   RUN --ledger L.jsonl   # seal every finished unit not yet sealed (+ the run inputs once)
    python seal_run.py verify RUN --ledger L.jsonl   # re-hash everything sealed so far; any change exits 3
    python seal_run.py final  RUN --ledger L.jsonl   # every unit config.json declares must be finished, and no
                                                       # other unit recorded; seal the rest, then verify all

A unit is sealed only once its record (units/uNNN.json) says COMPLETE or FAILED_RETAINED, never while it runs. Sealed
per unit: worker-0/games.jsonl and worker-0/games-started.jsonl. Sealed once per run: config.json, slots.json and
policies.json. The tool reads unit phases and file bytes only; it never parses a game record, so it learns nothing
about outcomes. A sealed file that changes, disappears or whose unit leaves its finished phase is a mismatch."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys

FINISHED = ('COMPLETE', 'FAILED_RETAINED')
UNIT_FILES = ('worker-0/games.jsonl', 'worker-0/games-started.jsonl')
RUN_FILES = ('config.json', 'slots.json', 'policies.json')


def digest(path):
    h, n = hashlib.sha256(), 0
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk); n += len(chunk)
    return dict(sha256=h.hexdigest(), bytes=n)


def phases(run):
    return {p.stem: json.loads(p.read_bytes())['phase'] for p in sorted((run / 'units').glob('u*.json'))}


def ledger_rows(ledger):
    return [json.loads(l) for l in ledger.read_text().splitlines() if l.strip()] if ledger.exists() else []


def sealed(rows):
    """{scope: row} for the latest seal of each unit ('run' for the inputs)."""
    return {r['scope']: r for r in rows if r.get('kind') == 'seal'}


def append(ledger, row):
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, 'a') as f:
        f.write(json.dumps(row | dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat()), sort_keys=True) + '\n')


def files_of(run, scope):
    return {rel: run / rel for rel in RUN_FILES} if scope == 'run' else \
        {f'units/{scope}/{rel}': run / 'units' / scope / rel for rel in UNIT_FILES}


def seal(run, ledger):
    done, phase, added = sealed(ledger_rows(ledger)), phases(run), []
    for scope in (['run'] if 'run' not in done else []) + [u for u, p in phase.items() if p in FINISHED and u not in done]:
        paths = files_of(run, scope)
        missing = [rel for rel, p in paths.items() if not p.is_file()]
        if missing:
            raise SystemExit(f'seal: {scope} is missing {missing}; nothing sealed for it')
        append(ledger, dict(kind='seal', scope=scope, phase=phase.get(scope), files={rel: digest(p) for rel, p in paths.items()}))
        added.append(scope)
    return added


def verify(run, ledger):
    done, phase, problems = sealed(ledger_rows(ledger)), phases(run), []
    for scope, row in done.items():
        if scope != 'run' and phase.get(scope) != row['phase']:
            problems.append(f'{scope}: phase {row["phase"]} -> {phase.get(scope)}')
        for rel, want in row['files'].items():
            p = run / rel
            if not p.is_file():
                problems.append(f'{rel}: missing')
            elif digest(p) != want:
                problems.append(f'{rel}: changed')
    append(ledger, dict(kind='verify', scope='all', sealedScopes=len(done), problems=problems))
    return problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action', choices=('seal', 'verify', 'final'))
    p.add_argument('run', type=Path)
    p.add_argument('--ledger', type=Path, required=True)
    a = p.parse_args(argv)
    run, ledger = a.run.resolve(), a.ledger.resolve()
    if ledger.is_relative_to(run):
        raise SystemExit('the ledger must live outside the run directory')
    if a.action == 'final':
        declared = [u['unit'] for u in json.loads((run / 'config.json').read_bytes())['units']]
        phase = phases(run)
        missing, extra = [u for u in declared if u not in phase], sorted(set(phase) - set(declared))
        open_units = [u for u, ph in phase.items() if ph not in FINISHED]
        if not declared or missing or extra or open_units:
            raise SystemExit(f'final: {len(declared)} declared; {len(missing)} without a status record (e.g. {missing[:3]}), '
                             f'{len(extra)} undeclared (e.g. {extra[:3]}), {len(open_units)} not finished (e.g. {open_units[:3]})')
    added = seal(run, ledger) if a.action in ('seal', 'final') else []
    problems = verify(run, ledger)
    print(json.dumps(dict(action=a.action, sealedNow=added, problems=problems)))
    return 3 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
