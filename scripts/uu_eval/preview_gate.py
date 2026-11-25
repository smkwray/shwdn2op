"""Pre-lock gate: every team of a final supply manifest gets the lead model's team-preview inputs from a frozen runtime.

The home seat and the e34 opponent both lead with the lead model, and a game whose prediction is unavailable fails, so
one refused team fails every game of its pair (for example a cosmetic forme such as Gastrodon-East before the
lead model matched it).
Each team is prepared as execution prepares it (native_team.mjs: import, gen9uu validation, pack; a team the validator
refuses fails as invalid_team) and plays itself in the pinned simulator up to team preview (preview_gate.mjs); its own stream goes through the
runtime's decoder (MetamonBackendBattle parse_message/parse_request, as the worker's observe does) and the runtime's
lead_model.preview_inputs. Imports come only from --runtime and --source, never from this checkout.

Before any preview the gate binds what it ran: every file listed in BASE/runtime-manifest.json (rel path -> sha256, as
attempt.py's build_runtime writes it; scripts/metamon_port/lead_model.py must be listed) must match under --runtime;
--source's Metamon tree hash (vendor/metamon/assemble.py `tree`, the source-pins.json metamon.tree_sha256 rule) and
--showdown's simulator digest (cert_supply.package_digest, the bindings' nativeDistDataConfigDigest rule) are recorded
and, when --expect-source-tree / --expect-simulator-digest are given, must equal them.

    python preview_gate.py --manifest SUPPLY/manifest-final.json --runtime BASE/runtime --source FORK \\
        --showdown PS --node NODE --out RECEIPT [--expect-source-tree SHA256] [--expect-simulator-digest SHA256]

Writes one receipt (uu-lead-preview-gate@1) with every team's reason and exits 1 unless every team is ok. A binding
failure writes a refusal receipt (ok false, refused: the reason) and exits 2 without previewing any team."""
import argparse
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import subprocess
import sys
import warnings

HERE = Path(__file__).resolve().parent
LEAD = 'scripts/metamon_port/lead_model.py'
# The project's identity rules, loaded by path as hashing helpers only (nothing the gate checks runs from this checkout).
IDENTITY = {'tree': HERE.parents[1] / 'vendor/metamon/assemble.py', 'package_digest': HERE.parent / 'uu_selfplay/cert_supply.py'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def teams(manifest):
    """Family -> packed team, from a supply manifest, or from a controller block (uu-certification-block@1) whose team files
    sit under its pool/ directory and must match the block's recorded hashes."""
    data = json.loads(Path(manifest).read_bytes())
    if data.get('schema') == 'uu-certification-block@1':
        out = {}
        for r in data['families']:
            text = (Path(manifest).parent / 'pool' / r['source']).read_text()
            if hashlib.sha256(text.encode()).hexdigest() != r['sha256'] or r['family'] in out:
                raise ValueError('Block team differs from its recorded hash, or one family twice')
            out[r['family']] = text
        return out
    out = {}
    for pair in data['pairs']:
        for seat in pair['seats']:
            if out.setdefault(seat['familySha256'], seat['packed']) != seat['packed']:
                raise ValueError('One family, two teams')
    return out


def identity(name):
    path, saved = IDENTITY[name], list(sys.path)
    spec = importlib.util.spec_from_file_location(f'preview_gate_{path.stem}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.path[:] = saved  # cert_supply puts its own directory first; keep the gate's import path as it was
    return getattr(module, name)


def bindings(runtime, source, showdown, expect_source=None, expect_simulator=None):
    """The runtime manifest, source tree and simulator identities; raises ValueError naming the first broken binding."""
    manifest_file = runtime.parent / 'runtime-manifest.json'
    if not manifest_file.is_file():
        raise ValueError(f'no runtime manifest at {manifest_file}')
    manifest = json.loads(manifest_file.read_bytes())
    if not isinstance(manifest, dict) or LEAD not in manifest:
        raise ValueError(f'runtime manifest does not list {LEAD}')
    drift = sorted(rel for rel, digest in manifest.items() if not (runtime / rel).is_file() or sha(runtime / rel) != digest)
    if drift:
        raise ValueError(f'runtime differs from its manifest: {len(drift)} of {len(manifest)} files, first {drift[0]}')
    tree, files = identity('tree')(source)
    if expect_source and tree != expect_source:
        raise ValueError(f'source tree {tree} is not the expected {expect_source}')
    simulator = identity('package_digest')(showdown)
    if expect_simulator and simulator != expect_simulator:
        raise ValueError(f'simulator digest {simulator} is not the expected {expect_simulator}')
    return dict(runtimeVerified=True, runtimeManifestSha256=sha(manifest_file), runtimeFiles=len(manifest),
                sourceTreeSha256=tree, sourceFiles=files, simulatorDigest=simulator)


def check(lines, side, Battle, preview_inputs):
    battle, req = Battle('battle-gen9uu-gate', side, logging.getLogger('gate'), False, 9), None
    for line in lines:
        if not line.startswith('|') or line.startswith('|split|'):
            continue
        kind = line.split('|', 2)[1]
        if kind == 'request':
            req = json.loads(line[len('|request|'):])
        battle.parse_message(line.split('|'))
        if kind == 'request':
            battle.parse_request(req)
    if not (req and req.get('teamPreview')):
        return 'no_team_preview_request'
    return preview_inputs(battle, req)[2] or 'ok'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('--manifest', '--runtime', '--source', '--showdown', '--node', '--out'):
        p.add_argument(name, required=True)
    p.add_argument('--expect-source-tree', help='refuse unless --source has this Metamon tree hash')
    p.add_argument('--expect-simulator-digest', help='refuse unless --showdown has this simulator digest')
    a = p.parse_args(argv)
    runtime, source = Path(a.runtime).resolve(), Path(a.source).resolve()
    try:
        bound = bindings(runtime, source, Path(a.showdown), a.expect_source_tree, a.expect_simulator_digest)
    except ValueError as error:
        Path(a.out).write_text(json.dumps(dict(schema='uu-lead-preview-gate@1', ok=False, refused=str(error)), indent=1) + '\n')
        print(json.dumps(dict(ok=False, refused=str(error))))
        return 2
    sys.path[:0] = [str(runtime / 'scripts/metamon_port'), str(source)]
    warnings.simplefilter('ignore', SyntaxWarning)
    import lead_model
    import metamon
    from metamon.env.metamon_battle import MetamonBackendBattle
    if Path(lead_model.__file__).resolve() != runtime / LEAD:
        raise SystemExit(f'lead_model imported from {lead_model.__file__}, not the runtime')
    if Path(metamon.__file__).resolve().parents[1] != source:
        raise SystemExit(f'metamon imported from {metamon.__file__}, not the source')
    family_teams = teams(a.manifest)
    stream = subprocess.run([a.node, str(HERE / 'preview_gate.mjs'), a.showdown], capture_output=True, text=True, check=True,
                            input=json.dumps([dict(family=f, packed=t) for f, t in family_teams.items()]))
    rows = [json.loads(line) for line in stream.stdout.splitlines() if line.strip()]
    if sorted(r['family'] for r in rows) != sorted(family_teams):
        raise SystemExit(f'simulator returned {len(rows)} streams for {len(family_teams)} teams')
    results = {r['family']: 'invalid_team: ' + '; '.join(r['problems'])[:300] if 'problems' in r
               else check(r['lines'], 'p1', MetamonBackendBattle, lead_model.preview_inputs) for r in rows}
    bad = {f: reason for f, reason in sorted(results.items()) if reason != 'ok'}
    receipt = dict(schema='uu-lead-preview-gate@1', ok=not bad, manifestSha256=sha(a.manifest), teams=len(results), bad=bad,
                   runtimeLeadModelSha256=sha(lead_model.__file__), **bound,
                   producer={f: sha(HERE / f) for f in ('preview_gate.py', 'preview_gate.mjs', 'native_team.mjs')}
                   | {path.name: sha(path) for path in IDENTITY.values()})
    Path(a.out).write_text(json.dumps(receipt, indent=1) + '\n')
    print(json.dumps({k: receipt[k] for k in ('ok', 'teams')} | dict(bad=len(bad))))
    return 0 if receipt['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
