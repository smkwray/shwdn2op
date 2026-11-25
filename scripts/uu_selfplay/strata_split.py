"""Split staged self-play POVs into one hard-linked block tree per sampler stratum, ready for freeze_pile.py.

Usage: strata_split.py OUT --sources SOURCES.jsonl --src-root SRC --slots SLOTS.json --groups G1,G2,...
                       --expect GROUP-SEAT=POVS [...] [--hash-at-freeze HOST=SHA256SUMS ...] [--dry-run]

Each SOURCES row is one staged POV: id (battle tag), side, opponentGroup, learnerSeat, host, relPath, sha256,
meta {sha256}, stageManifest {path, sha256}, block, model, status (other fields are ignored). The staged trajectory is
SRC/<host>/<relPath> (<stage>/server/piles/<block>/<model>/metamon/gen9uu/<file>), its sidecar is <file>.meta beside
it, and its stage manifest is SRC/<host>/<stage>/server/<block>-manifest.json. A row whose sha256 is null needs a
--hash-at-freeze file for its host (sha256sum output, paths relative to SRC/<host>).

The stratum of a POV is generation_data.stratum_of over the slots file: the battle's declared opponent group and
learner seat, so both POVs of a battle share it. freeze_pile.py can split only by model directory, which does not
encode the learner seat, so this split runs first. Output, all hard links to the staged files:

  OUT/<group>-<seat>/<host>/<stage>/server/<block>-manifest.json   (once per stratum)
  OUT/<group>-<seat>/<host>/<stage>/server/piles/<block>/<model>/metamon/gen9uu/<file> and <file>.meta
  OUT/<group>-<seat>.blocks   that stratum's block directories, one absolute path per line (freeze_pile's BLOCK_DIRs)
  OUT/split.json              per-stratum counts and digests of the sorted (path, sha256) lists of its trajectories,
                              sidecars and stage manifests

Before writing it refuses: a non-empty OUT or one that overlaps SRC; a MISSING row; a missing or re-hashed
trajectory, sidecar or stage manifest; a sidecar naming another POV; a staged file no row accounts for (orphan
trajectory, sidecar or manifest); a duplicate POV or file; an undeclared battle or stratum; a row whose recorded
stratum disagrees with its slot; an odd stratum; a battle without both seats in one block directory (freeze_pile would
drop it as unpaired); and any stratum count other than --expect. After linking it re-counts every stratum tree and
checks every output shares its source's inode with a link count of at least two. Links never cross filesystems.
--dry-run runs every pre-write check and prints the result without writing anything.
"""
import argparse
from collections import Counter, defaultdict
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys

import generation_data as gd

SCHEMA = 'uu-strata-split@1'
SPLIT = 'train'  # generation_data.load_spec admits only the training split
SEATS = ('p1', 'p2')
NAME = re.compile(r'[A-Za-z0-9_]+')
SUMS_LINE = re.compile(r'([0-9a-f]{64}) [ *](.+)')
KINDS = (('trajectories', '.json.lz4'), ('sidecars', '.json.lz4.meta'), ('manifests', '-manifest.json'))


def digest_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):h.update(chunk)
    return h.hexdigest()


def digest_list(pairs):
    return hashlib.sha256(''.join(f'{n}\t{s}\n' for n, s in sorted(pairs)).encode()).hexdigest()


def read_sums(specs):
    sums, inputs = {}, {}
    for spec in specs:
        host, _, path = spec.partition('=')
        if not NAME.fullmatch(host) or not path or host in inputs:raise ValueError(f'--hash-at-freeze HOST=FILE, once per host: {spec}')
        inputs[host] = digest_file(path)
        for line in Path(path).read_text().splitlines():
            m = SUMS_LINE.fullmatch(line)
            if not m:raise ValueError(f'{path}: not a sha256sum line: {line!r}')
            rel = m.group(2).removeprefix('./')
            if (host, rel) in sums:raise ValueError(f'{path}: duplicate entry {rel}')
            sums[(host, rel)] = m.group(1)
    return sums, inputs


def safe_rel(rel):
    p = PurePosixPath(rel)
    if not rel or p.is_absolute() or '..' in p.parts or p.as_posix() != rel:raise ValueError(f'Unsafe relPath {rel!r}')
    return p


def checked(src_root, host, rel, recorded, sums, what):
    """sha256 of one staged file after its existence and recorded hash checks."""
    path = src_root/host/rel
    if not path.is_file():raise ValueError(f'Missing {what} {host}/{rel}')
    frozen = sums.get((host, rel))
    if recorded is None and frozen is None:raise ValueError(f'{what} {host}/{rel} has no recorded sha256')
    if None not in (recorded, frozen) and recorded != frozen:raise ValueError(f'{what} {host}/{rel}: sources and hash-at-freeze disagree')
    actual = digest_file(path)
    if actual != (recorded or frozen):raise ValueError(f'{what} {host}/{rel} sha256 mismatch')
    return path, actual


def plan(sources, src_root, slots, groups, expect, sums):
    """Every pre-write check; returns {target under OUT: source path} and the per-stratum rows of the result."""
    src_root = Path(src_root);by_id = gd.slot_index(json.loads(Path(slots).read_bytes()))
    rows = [json.loads(line) for line in Path(sources).read_text().splitlines() if line.strip()]
    links, claimed, povs, manifest_sha = {}, set(), set(), {}
    strata = defaultdict(lambda: {'trajectories':[], 'sidecars':[], 'manifests':{}, 'blocks':set()})
    battles = defaultdict(list)
    for row in rows:
        tag, side, host, rel = row['id'], row['side'], row['host'], row['relPath']
        if row['status'] == 'MISSING':raise ValueError(f'{tag}:{side} is MISSING in sources')
        if side not in SEATS or not NAME.fullmatch(host):raise ValueError(f'{tag}: bad side or host')
        if (tag, side) in povs:raise ValueError(f'Duplicate POV {tag}:{side}')
        povs.add((tag, side))
        group, seat = gd.stratum_of(by_id, tag, SPLIT, groups)
        if (row['opponentGroup'], row['learnerSeat']) != (group, seat):
            raise ValueError(f'{tag}:{side}: sources stratum {row["opponentGroup"]}-{row["learnerSeat"]} disagrees with its slot {group}-{seat}')
        name = f'{group}-{seat}';s = strata[name]
        p = safe_rel(rel);stage, _, tail = rel.partition('/server/piles/')
        if rel.count('/server/piles/') != 1 or not p.name.endswith('.json.lz4') or tail != f'{row["block"]}/{row["model"]}/metamon/gen9uu/{p.name}':
            raise ValueError(f'{tag}:{side}: relPath is not <stage>/server/piles/<block>/<model>/metamon/gen9uu/<file>.json.lz4')
        stage_rel = f'{stage}/server/{row["block"]}-manifest.json'
        if not row['stageManifest']['path'].endswith('/'+stage_rel):raise ValueError(f'{tag}:{side}: stageManifest is not {stage_rel}')
        for kind, label, r, recorded in (('trajectories', 'trajectory', rel, row['sha256']),
                                         ('sidecars', 'sidecar', rel+'.meta', row['meta']['sha256'])):
            if (host, r) in claimed:raise ValueError(f'Duplicate file {host}/{r}')
            claimed.add((host, r))
            path, actual = checked(src_root, host, r, recorded, sums, label)
            links[f'{name}/{host}/{r}'] = path;s[kind].append((f'{host}/{r}', actual))
        meta = json.loads((src_root/host/(rel+'.meta')).read_bytes())
        if (meta.get('battle_tag'), meta.get('player')) != (tag, side):raise ValueError(f'{tag}:{side}: sidecar names another POV')
        if (host, stage_rel) not in manifest_sha:
            manifest_sha[(host, stage_rel)] = checked(src_root, host, stage_rel, row['stageManifest']['sha256'], sums, 'stage manifest')
        path, actual = manifest_sha[(host, stage_rel)]
        if row['stageManifest']['sha256'] not in (None, actual):raise ValueError(f'stage manifest {host}/{stage_rel} sha256 mismatch')
        links.setdefault(f'{name}/{host}/{stage_rel}', path);s['manifests'][f'{host}/{stage_rel}'] = actual
        block = f'{host}/{stage}/server/piles/{row["block"]}';s['blocks'].add(block)
        battles[tag].append((side, name, block))
    staged = set()
    for d, _, files in os.walk(src_root):
        for f in files:
            parts = (Path(d)/f).relative_to(src_root).parts
            staged.add((parts[0], PurePosixPath(*parts[1:]).as_posix()) if len(parts) > 1 else ('', parts[0]))
    orphans = sorted(f'{h}/{r}' for h, r in staged - claimed - set(manifest_sha))
    if orphans:raise ValueError(f'{len(orphans)} orphan staged file(s) not in sources, e.g. {orphans[0]}')
    counts = {n:len(s['trajectories']) for n, s in strata.items()}
    odd = {n:c for n, c in counts.items() if c % 2}
    if odd:raise ValueError(f'Odd POV count in strata {odd}')
    for tag, members in sorted(battles.items()):
        if sorted(m[0] for m in members) != list(SEATS) or len({m[1:] for m in members}) != 1:
            raise ValueError(f'Battle {tag} lacks both seats in one stratum block directory; freeze_pile would drop it as unpaired')
    names = {f'{g}-{s}' for g in groups for s in SEATS}
    if set(expect) != names:raise ValueError(f'--expect must name exactly the strata {sorted(names)}')
    if {n:counts.get(n, 0) for n in names} != expect or sum(counts.values()) != len(rows):
        raise ValueError(f'Stratum POV counts {dict(sorted(counts.items()))} != expected {dict(sorted(expect.items()))} (rows {len(rows)})')
    return links, {n:strata[n] for n in sorted(names)}


def recount(out, name):
    found = Counter()
    for d, _, files in os.walk(out/name):
        for f in files:found[next((k for k, suffix in reversed(KINDS) if f.endswith(suffix)), 'other')] += 1
    return found


def link(out, links, strata):
    out.mkdir(exist_ok=True)
    for target, src in sorted(links.items()):
        dst = out/target;dst.parent.mkdir(parents=True, exist_ok=True)
        try:os.link(src, dst)
        except OSError as e:
            if e.errno == errno.EXDEV:
                raise ValueError(f'{src} and {out} are on different filesystems; hard links cannot cross them (EXDEV). '
                                 'Put OUT on the source filesystem.') from e
            raise
    for name, s in strata.items():
        want = Counter({k:len(s[k]) for k, _ in KINDS})
        if recount(out, name) != want:raise ValueError(f'{name}: linked tree holds {dict(recount(out, name))}, expected {dict(want)}')
    for target, src in sorted(links.items()):
        a, b = os.stat(src), os.stat(out/target)
        if (a.st_ino, a.st_dev) != (b.st_ino, b.st_dev) or b.st_nlink < 2:raise ValueError(f'{target} is not a hard link of {src}')


def split(out, sources, src_root, slots, groups, expect, hash_at_freeze=(), dry_run=False):
    out, src_root = Path(out), Path(src_root)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):raise ValueError(f'Refusing non-empty output {out}')
    r_out, r_src = out.resolve(), src_root.resolve()
    if r_out == r_src or r_src in r_out.parents or r_out in r_src.parents:raise ValueError('Output overlaps the source tree')
    if not all(NAME.fullmatch(g) for g in groups):raise ValueError('Group names must be letters, digits or _')
    sums, sum_inputs = read_sums(hash_at_freeze)
    links, strata = plan(sources, src_root, slots, groups, expect, sums)
    result = {'schema':SCHEMA, 'dryRun':dry_run, 'split':SPLIT, 'groups':list(groups),
              'inputs':{'sourcesSha256':digest_file(sources), 'slotsSha256':digest_file(slots), 'hashAtFreeze':sum_inputs},
              'producerSha256':{Path(f).name:digest_file(f) for f in (__file__, gd.__file__)},
              'povs':sum(len(s['trajectories']) for s in strata.values()), 'links':len(links),
              'strata':{n:{'povs':len(s['trajectories']), 'battles':len(s['trajectories'])//2, 'blocks':sorted(s['blocks']),
                           'manifests':len(s['manifests']), 'trajectoriesSha256':digest_list(s['trajectories']),
                           'sidecarsSha256':digest_list(s['sidecars']), 'manifestsSha256':digest_list(s['manifests'].items())}
                        for n, s in strata.items()}}
    result['battles'] = result['povs']//2
    if dry_run:return result
    link(out, links, strata)
    for n, s in strata.items():
        with open(out/f'{n}.blocks', 'x') as f:f.write(''.join(f'{(r_out/n/b).as_posix()}\n' for b in sorted(s['blocks'])))
    with open(out/'split.json', 'x') as f:f.write(json.dumps(result, indent=1, sort_keys=True)+'\n')
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out');ap.add_argument('--sources', required=True);ap.add_argument('--src-root', required=True)
    ap.add_argument('--slots', required=True);ap.add_argument('--groups', required=True)
    ap.add_argument('--expect', action='append', required=True, help='GROUP-SEAT=POVS, once per stratum')
    ap.add_argument('--hash-at-freeze', action='append', default=[], help='HOST=SHA256SUMS for rows without a sha256')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    try:
        expect = {}
        for item in a.expect:
            n, _, c = item.partition('=')
            if n in expect or not c.isdigit():raise ValueError(f'--expect GROUP-SEAT=POVS, once per stratum: {item}')
            expect[n] = int(c)
        result = split(a.out, a.sources, a.src_root, a.slots, a.groups.split(','), expect, a.hash_at_freeze, a.dry_run)
    except ValueError as e:
        raise SystemExit(f'strata_split: {e}')
    print(json.dumps(result, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
