"""Request-legal action sidecars for self-play training POVs, and the training dataset that masks with them.

The training loader's native mask admits every known move of the active Pokemon (UniversalAction.maybe_valid_actions),
including moves the battle request did not offer: a Choice lock, no PP, Disable/Encore/Taunt, or a trap. Collection
masked with the request-legal set instead. A sidecar records that set for every decision of one POV:

    {"schema": SCHEMA, "povSha256": <sha256 of the .json.lz4 bytes>, "decisions": [{"rqid": int, "legal": [idx, ...]}]}

It is derived from the game's native record, never guessed:
  - the side's private request stream (<side>-private.jsonl) is replayed through the collector's decoder (the pinned
    metamon_battle.py, checked by SHA256 against DECODER_SHA256 and the stage manifest) in the worker's order:
    parse_message for every line, then parse_request for requests, turn list trimmed on |turn|;
  - at the last request of each rqid, UniversalState.from_Battle and UniversalAction.definitely_valid_actions give the
    state and the request-legal set (what the collector's policy masked with);
  - decisions join on side plus the order of accepted non-preview rqids in trajectory.jsonl.
A POV is refused (Refused, with a reason; nothing written) on a missing or duplicate native record, a decoder pin
mismatch, a decision count mismatch, a duplicate or unrequested rqid, a rebuilt state that differs from the stored
training state (opponent team preview compared as a multiset: it comes from a set), a recorded action outside the
request-legal set, or any decoder error. There is no fallback and no partial sidecar.

    legal_sidecar.py pov POV.json.lz4 NATIVE_DIR SIDE STAGE_MANIFEST OUT
    legal_sidecar.py batch SOURCES.jsonl --host HOST --out DIR [--workers N]

`batch` reads a POV manifest (JSON lines with id, side, host, path, relPath, sha256 and stageManifest.path), takes the
rows of HOST, finds each POV's native record at <stage>/worker-*/<id>/ (stage = the path before /server/), writes one
sidecar per joined POV at DIR/<relPath>.legal, and writes DIR/index.jsonl (one row per POV, joined or refused) and
DIR/summary.json (counts by status and reason). It exits 1 unless every selected POV joined.

    legal_sidecar.py place FROZEN --legal-root DIR --sources SOURCES.jsonl --out PLACEMENT.json

`place` puts each joined sidecar beside its frozen POV, where the training loader reads it. FROZEN is a complete
filter_families output (FROZEN/manifest.json; POVs at FROZEN/pile-<sourcePile>/UUKakuna/metamon/gen9uu/<file>); a
POV's sidecar is DIR/<host>/<relPath>.legal for the SOURCES row with the same battle tag and seat (id, side), whose
block and file name must give the frozen name (freeze_pile names it <block>--<file>). It refuses before linking
anything when a POV appears twice in SOURCES or a kept POV has no source row or a different name, a missing or
malformed sidecar, frozen bytes that differ from the manifest, or a sidecar for other bytes; it never replaces an
existing file. Links are hard links (copies across filesystems). PLACEMENT.json records the frozen manifest's and
SOURCES' digests and, per POV, its pile, file, POV digest and sidecar digest.

RequestLegalDataset is the training side: a native Metamon dataset whose load_filename reads each POV's sidecar
(<file>.legal beside it), checks its povSha256 against the bytes it parses, replaces the native mask with the sidecar's
sets and asserts every recorded action is in them. The actor's masked logits, and with them the actor loss, the filter
weights and the critic's next-state action draws, all read this mask (obs['illegal_actions']).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from collections import Counter, defaultdict

SCHEMA = 'uu-request-legal-sidecar@1'
SUFFIX = '.legal'
DECODER = 'source/metamon/env/metamon_battle.py'
DECODER_SHA256 = '087eec28cf35d5006736b5af53acbb4fa78c201292778cfe3a8a360dca0adc28'


class Refused(ValueError):
    def __init__(self, reason, detail=''):
        super().__init__(f'{reason}: {detail}' if detail else reason)
        self.reason, self.detail = reason, detail


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def encode(sidecar):
    """The one byte form of a sidecar (deterministic)."""
    return (json.dumps(sidecar, sort_keys=True, separators=(',', ':')) + '\n').encode()


def check_decoder():
    """The decoder this process imports is the collector's pinned one."""
    import metamon.env.metamon_battle as decoder
    found = sha256(Path(decoder.__file__).read_bytes())
    if found != DECODER_SHA256:raise Refused('decoder-pin', f'imported metamon_battle.py {found[:12]} != {DECODER_SHA256[:12]}')
    return found


def stream_lines(path):
    for raw in Path(path).read_text().splitlines():
        chunk = json.loads(raw)
        if not isinstance(chunk, str):raise Refused('decoder-error', 'private stream row is not a protocol string')
        for line in chunk.split('\n'):
            if line:yield line


def replay(private, side, room):
    """{rqid: (state dict, sorted request-legal indices)} at the last request of each non-preview, non-wait rqid."""
    import logging
    from metamon.env.metamon_battle import MetamonBackendBattle
    from metamon.interface import UniversalAction, UniversalState
    battle = MetamonBackendBattle(room, 'Offline ' + side, logging.getLogger('legal-sidecar'), False, 9)
    snaps = {}
    for line in stream_lines(private):
        if not line.startswith('|') or line.startswith('|split|'):raise Refused('decoder-error', 'unexpected private line')
        kind = line.split('|', 2)[1]
        request = json.loads(line[9:]) if kind == 'request' else None
        battle.parse_message(line.split('|'))
        if request is not None:
            battle.parse_request(request)
            if not request.get('wait') and not request.get('teamPreview'):
                state = UniversalState.from_Battle(battle)
                legal = sorted(a.action_idx for a in UniversalAction.definitely_valid_actions(state, battle))
                snaps[request.get('rqid')] = (state.to_dict(), legal)
        elif kind == 'turn':
            battle._mm_battle.turnlist = battle._mm_battle.turnlist[-2:]
    return snaps


def _preview_multiset(state):
    return {**state, 'opponent_teampreview': sorted(state.get('opponent_teampreview') or [])}


def produce(pov, native, side, pov_sha256=None):
    """The sidecar for one POV, or Refused. `native` is the game's native record directory."""
    import lz4.frame
    check_decoder()
    native = Path(native)
    payload = Path(pov).read_bytes();digest = sha256(payload)
    if pov_sha256 is not None and digest != pov_sha256:raise Refused('pov-sha', f'{digest[:12]} != {pov_sha256[:12]}')
    for name in (f'{side}-private.jsonl', 'trajectory.jsonl'):
        if not (native / name).is_file():raise Refused('native-record', f'missing {name}')
    data = json.loads(lz4.frame.decompress(payload))
    if len(data['states']) != len(data['actions']):raise Refused('join-count', 'stored states and actions differ in length')
    states, actions = data['states'][:-1], data['actions'][:-1]
    rows = [json.loads(l) for l in (native / 'trajectory.jsonl').read_text().splitlines() if l.strip()]
    accepted = [r for r in rows if r['side'] == side and r.get('accepted') and r['identity']['requestKind'] != 'team_preview']
    if len(accepted) != len(actions):raise Refused('join-count', f'{len(accepted)} accepted rows != {len(actions)} stored decisions')
    rqids = [r['identity']['rqid'] for r in accepted]
    if any(r['rqid'] != r['identity']['rqid'] for r in accepted):raise Refused('join-rqid', 'row rqid differs from its identity')
    repeated = sorted(q for q, n in Counter(rqids).items() if n > 1)
    if repeated:raise Refused('duplicate-rqid', f'accepted rqids repeat: {repeated[:5]}')
    rooms = {r['identity']['roomId'] for r in accepted}
    if len(rooms) > 1:raise Refused('join-rqid', 'accepted rows name several rooms')
    try:
        snaps = replay(native / f'{side}-private.jsonl', side, rooms.pop() if rooms else 'battle-gen9uu-offline')
    except Refused:
        raise
    except Exception as error:
        raise Refused('decoder-error', f'{type(error).__name__}: {error}') from error
    decisions = []
    for i, (rqid, state, action) in enumerate(zip(rqids, states, actions)):
        if rqid not in snaps:raise Refused('missing-request', f'decision {i} rqid {rqid} has no request')
        rebuilt, legal = snaps[rqid]
        if _preview_multiset(rebuilt) != _preview_multiset(state):
            keys = sorted(k for k in set(rebuilt) | set(state) if rebuilt.get(k) != state.get(k))
            raise Refused('state-mismatch', f'decision {i} rqid {rqid}: {",".join(keys)}')
        if action not in legal:raise Refused('action-not-legal', f'decision {i} rqid {rqid}: action {action} not in {legal}')
        decisions.append({'rqid': rqid, 'legal': legal})
    return {'schema': SCHEMA, 'povSha256': digest, 'decisions': decisions}


def write_sidecar(path, sidecar):
    """Write once; an existing sidecar must be byte-identical (the producer is deterministic)."""
    path = Path(path);content = encode(sidecar)
    if path.exists():
        if path.read_bytes() != content:raise ValueError(f'Existing sidecar differs: {path}')
        return sha256(content)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.tmp{os.getpid()}')
    temp.write_bytes(content);os.replace(temp, path)
    return sha256(content)


def place(frozen, legal_root, sources, out):
    """Link every kept POV's request-legal sidecar beside it in a frozen training directory; see the module doc."""
    frozen, legal_root, out = Path(frozen), Path(legal_root), Path(out)
    if out.exists():raise FileExistsError(out)
    manifest_bytes = (frozen / 'manifest.json').read_bytes();manifest = json.loads(manifest_bytes)
    if manifest.get('complete') is not True or manifest['trajectories'] != len(manifest['kept']):
        raise ValueError('A complete filter_families manifest is required')
    source_bytes = Path(sources).read_bytes();by_pov = {}
    for line in source_bytes.decode().splitlines():
        if not line.strip():continue
        row = json.loads(line);key = (row['id'], row['side'])
        if key in by_pov:raise ValueError(f'POV listed twice in sources: {key}')
        by_pov[key] = row
    plan, rows = [], []
    for kept in manifest['kept']:
        name = kept['file'];row = by_pov.get((kept['battle_tag'], kept['player']))
        if row is None:raise ValueError(f'No source row for frozen POV {name}')
        if name != f"{row['block']}--{Path(row['relPath']).name}":raise ValueError(f'Frozen POV name differs from its source: {name}')
        pov = frozen / f"pile-{kept['sourcePile']}/UUKakuna/metamon/gen9uu" / name
        payload = pov.read_bytes()
        if sha256(payload) != kept['sha256']:raise ValueError(f'Frozen POV differs from its manifest: {name}')
        staged = legal_root / row['host'] / row['relPath']
        read_sidecar(staged, payload)  # schema, POV digest and decision shape, as the loader checks them
        target = Path(str(pov) + SUFFIX)
        if target.exists():raise FileExistsError(target)
        content = Path(str(staged) + SUFFIX).read_bytes()
        plan.append((Path(str(staged) + SUFFIX), target))
        rows.append(dict(pile=kept['sourcePile'], file=name, povSha256=kept['sha256'], sidecarSha256=sha256(content)))
    for source, target in plan:
        try:os.link(source, target)
        except OSError:
            import shutil
            shutil.copyfile(source, target)
    result = dict(schema='uu-legal-placement@1', frozenManifestSha256=sha256(manifest_bytes), sourcesSha256=sha256(source_bytes),
                  sidecarSchema=SCHEMA, povs=len(rows), sidecars=rows)
    out.write_text(json.dumps(result, indent=1) + '\n')
    return result


# ---------------------------------------------------------------- batch over a POV manifest

def native_record(row):
    stage = Path(row['path'].split('/server/')[0])
    found = sorted(p for p in stage.glob(f'worker-*/{row["id"]}') if p.is_dir())
    if len(found) != 1:raise Refused('native-record', f'{len(found)} native records for {row["id"]}')
    return found[0]


def stage_decoder(row):
    manifest = json.loads(Path(row['stageManifest']['path']).read_bytes())
    recorded = manifest.get('source_sha256', {}).get(DECODER)
    if recorded != DECODER_SHA256:raise Refused('stage-decoder', f'stage manifest records {str(recorded)[:12]}')


def _one(job):
    row, out = job
    entry = {'id': row['id'], 'side': row['side'], 'relPath': row['relPath'], 'povSha256': row['sha256']}
    try:
        if not Path(row['path']).is_file():raise Refused('pov-missing', row['relPath'])
        stage_decoder(row)
        sidecar = produce(row['path'], native_record(row), row['side'], row['sha256'])
        target = Path(out) / (row['relPath'] + SUFFIX)
        entry.update(status='JOINED', decisions=len(sidecar['decisions']), sidecar=str(target.relative_to(out)),
                     sidecarSha256=write_sidecar(target, sidecar))
    except Refused as error:
        entry.update(status='REFUSED', reason=error.reason, detail=error.detail)
    except Exception as error:  # an unclassified failure is still a refusal, recorded with its type
        entry.update(status='REFUSED', reason='error', detail=f'{type(error).__name__}: {error}')
    return entry


def batch(sources, host, out, workers):
    out = Path(out)
    rows = [r for r in map(json.loads, Path(sources).read_text().splitlines()) if r['host'] == host]
    if not rows:raise ValueError(f'No POVs for host {host}')
    keys = Counter((r['id'], r['side']) for r in rows)
    if max(keys.values()) > 1:raise ValueError('Manifest lists a POV twice')
    if (out / 'summary.json').exists():raise ValueError(f'Summary exists: {out / "summary.json"}')
    out.mkdir(parents=True, exist_ok=True)
    decoder = check_decoder()
    jobs = [(r, str(out)) for r in rows]
    if workers > 1:
        import multiprocessing
        with multiprocessing.get_context('spawn').Pool(workers) as pool:
            entries = list(pool.imap(_one, jobs, chunksize=16))
    else:
        entries = [_one(j) for j in jobs]
    with (out / 'index.jsonl').open('w') as stream:
        for entry in entries:stream.write(json.dumps(entry, sort_keys=True) + '\n')
    reasons = Counter(e['reason'] for e in entries if e['status'] == 'REFUSED')
    summary = {'schema': SCHEMA, 'sources': str(sources), 'sourcesSha256': sha256(Path(sources).read_bytes()), 'host': host,
               'decoderSha256': decoder, 'povs': len(entries), 'joined': sum(e['status'] == 'JOINED' for e in entries),
               'refused': sum(reasons.values()), 'refusedByReason': dict(sorted(reasons.items())),
               'decisions': sum(e.get('decisions', 0) for e in entries),
               'indexSha256': sha256((out / 'index.jsonl').read_bytes()),
               'status': 'PASS' if not reasons else 'FAIL'}
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    return summary


# ---------------------------------------------------------------- training side

def read_sidecar(filename, payload):
    """The legal index lists for the POV whose bytes are `payload`; raises unless its sidecar matches exactly."""
    path = Path(str(filename) + SUFFIX)
    if not path.is_file():raise ValueError(f'Missing request-legal sidecar: {path}')
    sidecar = json.loads(path.read_bytes())
    if set(sidecar) != {'schema', 'povSha256', 'decisions'} or sidecar['schema'] != SCHEMA:raise ValueError(f'Malformed sidecar: {path}')
    if sidecar['povSha256'] != sha256(payload):raise ValueError(f'Sidecar is for another POV: {path}')
    legal = []
    for d in sidecar['decisions']:
        if set(d) != {'rqid', 'legal'} or not d['legal'] or any(type(i) is not int or not 0 <= i < 13 for i in d['legal']):
            raise ValueError(f'Malformed sidecar decision: {path}')
        legal.append(d['legal'])
    return legal


def _dataset_class():
    from metamon.data.parsed_replay_dset import MetamonDataset
    return MetamonDataset


class RequestLegalDataset(_dataset_class()):
    """A native custom-replay dataset whose decision masks are each POV's request-legal sets."""

    def load_filename(self, filename):
        import lz4.frame
        from metamon.interface import UniversalAction
        if type(self.action_space).__name__ != 'DefaultActionSpace':
            raise ValueError('Request-legal sidecars index the default 13-action space')
        payload = Path(filename).read_bytes();legal = read_sidecar(filename, payload)
        # Parse exactly the bytes the sidecar was checked against; slice after the mask is replaced, as natively.
        seq = self.max_seq_len
        self._load_json = lambda name:json.loads(lz4.frame.decompress(payload).decode('utf-8'))
        self.max_seq_len = None
        try:
            obs, infos, rewards, dones = super().load_filename(filename)
        finally:
            del self._load_json;self.max_seq_len = seq
        chosen = infos['chosen']
        if len(legal) != len(chosen):raise ValueError(f'Sidecar has {len(legal)} decisions, trajectory {len(chosen)}: {filename}')
        infos['legal'] = [set(self.action_space.action_to_agent_output(None, UniversalAction(action_idx=i)) for i in row)
                          for row in legal]
        outside = [i for i, (c, s) in enumerate(zip(chosen, infos['legal'])) if c not in s]
        if outside:raise ValueError(f'Recorded action outside the request-legal set at decisions {outside[:5]}: {filename}')
        if seq is not None:
            start = random.randint(0, max(len(chosen) - seq, 0));end = start + seq
            obs = {k: v[start:end + 1] for k, v in obs.items()}
            infos = {k: v[start:end] for k, v in infos.items()}
            rewards, dones = rewards[start:end], dones[start:end]
        return obs, infos, rewards, dones


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    one = sub.add_parser('pov');[one.add_argument(n) for n in ('pov', 'native', 'side', 'stage_manifest', 'out')]
    many = sub.add_parser('batch');many.add_argument('sources');many.add_argument('--host', required=True)
    many.add_argument('--out', required=True);many.add_argument('--workers', type=int, default=1)
    put = sub.add_parser('place');put.add_argument('frozen');put.add_argument('--legal-root', required=True)
    put.add_argument('--sources', required=True);put.add_argument('--out', required=True)
    a = p.parse_args(argv)
    if a.command == 'place':
        result = place(a.frozen, a.legal_root, a.sources, a.out)
        print(json.dumps({'povs': result['povs'], 'placementSha256': sha256(Path(a.out).read_bytes())}))
        return 0
    if a.command == 'pov':
        stage_decoder({'stageManifest': {'path': a.stage_manifest}})
        sidecar = produce(a.pov, a.native, a.side)
        print(json.dumps({'decisions': len(sidecar['decisions']), 'sidecarSha256': write_sidecar(a.out, sidecar)}))
        return 0
    summary = batch(a.sources, a.host, a.out, a.workers)
    print(json.dumps({k: summary[k] for k in ('povs', 'joined', 'refused', 'refusedByReason', 'decisions', 'status')}))
    return 0 if summary['status'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
