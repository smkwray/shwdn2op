"""Recompute a slot plan's quota proof (split/group counts, per-family caps and margins, reserve balance) from its slot
files, and check recorded receipts against the recomputation.

    python3 scripts/uu_selfplay/slot_quota.py SLOTS.json [SLOTS.json ...] [--expect RECEIPT.json ...]

Each SLOTS.json is a list of slot rows: {id, split, opponentGroup, learnerSeat, families: {p1, p2}, ...}. Rows from all
files are pooled; a slot id that appears twice is refused (it would be counted twice). The family universe is every
family that appears in any row, so a family absent from a cell counts as 0 there (that shortfall is what the cell's
minimum reports).

Output (JSON on stdout):
  games, train, reserve          production slots (train + reserve) and each split's count;
  counts                         {"('split', 'group')": n} for every split, qualification included;
  learnerFamilyCap               {"split/group/seat": {min, max}} games per family in the learner seat (train, reserve);
  allPOVFamilyMargins            the same cells, counting a family in either seat;
  maximumMarginSpread            the largest max - min over allPOVFamilyMargins;
  initialBattles, opponentMix, learnerSeats, learnerFamilyGameRange
                                 the reserve split: size, groups, learner seats, [min, max] learner games per family;
  bothRosterFamilyCellDeficits   {"group:seat": n} reserve battles needed so every family reaches the cell's declared
                                 cap (learnerFamilyCap max) on both rosters; neededAdditionalBattles is their sum.
With --expect, every key a receipt shares with the output must be equal; keys the checker does not compute are listed
as ignored. Exit 1 on any difference, or on a receipt that shares no key (never a vacuous pass).
"""
import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

PRODUCTION = ('train', 'reserve')
SEATS = ('p1', 'p2')
FIELDS = ('id', 'split', 'opponentGroup', 'learnerSeat', 'families')


def load(paths):
    rows, seen, inputs = [], set(), []
    for p in paths:
        data = Path(p).read_bytes()
        file_rows = json.loads(data)
        for n, r in enumerate(file_rows):
            missing = [k for k in FIELDS if k not in r] + [s for s in SEATS if s not in r.get('families', {})]
            if missing:
                raise SystemExit(f'{p} row {n}: missing {missing}')
            if r['learnerSeat'] not in SEATS:
                raise SystemExit(f'{p} row {n}: learnerSeat {r["learnerSeat"]!r}')
            if r['id'] in seen:
                raise SystemExit(f'duplicate slot id {r["id"]} ({p} row {n})')
            seen.add(r['id'])
        rows += file_rows
        inputs.append(dict(path=str(p), sha256=hashlib.sha256(data).hexdigest(), rows=len(file_rows)))
    return rows, inputs


def margins(cells, families):
    return {k: dict(min=min(c[f] for f in families), max=max(c[f] for f in families)) for k, c in sorted(cells.items())}


def recompute(rows):
    families = sorted({f for r in rows for f in r['families'].values()})
    splits = collections.Counter(r['split'] for r in rows)
    learner, either = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for r in rows:
        if r['split'] in PRODUCTION:
            cell = f"{r['split']}/{r['opponentGroup']}/{r['learnerSeat']}"
            learner[cell][r['families'][r['learnerSeat']]] += 1
            for s in SEATS:
                either[cell][r['families'][s]] += 1
    cap, pov = margins(learner, families), margins(either, families)
    reserve = [r for r in rows if r['split'] == 'reserve']
    per_family = collections.Counter(r['families'][r['learnerSeat']] for r in reserve)
    deficits = {}
    for cell in sorted({(r['opponentGroup'], r['learnerSeat']) for r in reserve}):
        group, seat = cell
        other = 'p2' if seat == 'p1' else 'p1'
        target = cap[f'reserve/{group}/{seat}']['max']
        cell_rows = [r for r in reserve if (r['opponentGroup'], r['learnerSeat']) == cell]
        home = collections.Counter(r['families'][seat] for r in cell_rows)
        away = collections.Counter(r['families'][other] for r in cell_rows)
        deficits[f'{group}:{seat}'] = max(sum(max(0, target - c[f]) for f in families) for c in (home, away))
    return dict(
        families=len(families), games=sum(splits[s] for s in PRODUCTION), train=splits['train'], reserve=splits['reserve'],
        counts={str(k): n for k, n in sorted(collections.Counter((r['split'], r['opponentGroup']) for r in rows).items())},
        learnerFamilyCap=cap, allPOVFamilyMargins=pov,
        maximumMarginSpread=max((m['max'] - m['min'] for m in pov.values()), default=0),
        initialBattles=len(reserve), opponentMix=dict(sorted(collections.Counter(r['opponentGroup'] for r in reserve).items())),
        learnerSeats=dict(sorted(collections.Counter(r['learnerSeat'] for r in reserve).items())),
        learnerFamilyGameRange=[min((per_family[f] for f in families), default=0), max((per_family[f] for f in families), default=0)],
        bothRosterFamilyCellDeficits=deficits, neededAdditionalBattles=sum(deficits.values()))


def compare(result, receipt):
    shared = sorted(k for k in receipt if k in result)
    differ = [k for k in shared if receipt[k] != result[k]]
    return dict(compared=shared, differ=differ, ignored=sorted(k for k in receipt if k not in result),
                ok=bool(shared) and not differ)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('slots', nargs='+')
    ap.add_argument('--expect', action='append', default=[])
    a = ap.parse_args(argv)
    rows, inputs = load(a.slots)
    out = dict(inputs=inputs, **recompute(rows))
    out['receipts'] = {p: compare(out, json.loads(Path(p).read_bytes())) for p in a.expect}
    print(json.dumps(out, indent=1))
    return 0 if all(r['ok'] for r in out['receipts'].values()) else 1


if __name__ == '__main__':
    sys.exit(main())
