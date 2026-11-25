"""Generation-3 progress screens: checkpoint export, team block, schedule, qualification-mode controller run, verdict.

Two screens, early and final, each read entirely from the registered inputs of the caller's registration manifest (refused
unless every file matches its bound sha256):
- Home arms. Early: e34, clean@early, selected@early. Final: e34, v1, clean@final, selected@final, minus every arm the
  early verdict or a recorded instrumentation failure made ineligible (an ineligible arm plays no final game). The home
  seat executes the displayed pick (e34 weights, the v1 actor ensemble, or the arm's exported checkpoint); the away seat is
  e34 sampled at temperature 1.
- Slots. progress_eval.slot_plan over the screen's families, repeats and seed: every home arm plays the identical slot
  (families, seat, policySeed). One unit per repeat; every arm of a slot sits in the same unit.
- Execution. attempt.py's controller in qualification mode: no ledger, no production path. A started unit is never rerun,
  and a failed or censored game stays missing.
- Contrasts (verdict). Within slot, home arm minus comparator: (arm - e34), and at the final also (arm - v1). All-planned
  pessimistic: a missing arm game scores 0 and a missing comparator game scores 1. Family-clustered 95% bootstrap of
  home-family means (analyze.paired_inference, seeded with the screen seed). A screen whose deadline-censored games exceed
  2% of its planned games is invalid, and every arm it covers is ineligible.
- Rules. Early: an arm whose (arm - e34) upper bound is < 0 stops and its final is ineligible (E1); both stopped: no final
  screen (E2). Final: an arm passes when (arm - e34) mean >= +0.04 and its lower bound > 0 and (arm - v1) mean >= +0.02
  (F1); among passing arms the larger (arm - v1) mean wins, within 0.01 the larger (arm - e34) lower bound, still tied
  clean (F2); no passing arm: no challenger (F3).

    progress_screen.py export --arm ARM --screen SCREEN --checkpoint-dir RUN/ckpts/policy_weights --exports DIR \\
        --training-runtime DIR --e34 E34.pt [--python PY]
    progress_screen.py block --screen SCREEN --pool TEAM_POOL --showdown PS --node NODE --out SCREEN_DIR/block
    progress_screen.py configure --screen SCREEN --out SCREEN_DIR --settings SETTINGS --base-runtime BASE \\
        --preview-gate RECEIPT --exports RECORD... --lanes N [--early-verdict VERDICT] [--failed ARM=EVIDENCE ...]
    progress_screen.py run SCREEN_DIR [--resume]      (attempt.py monitor SCREEN_DIR/run while it runs)
    progress_screen.py verdict SCREEN_DIR
"""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'uu_selfplay'))
import attempt  # noqa: E402
from analyze import paired_inference  # noqa: E402
from progress_eval import slot_plan  # noqa: E402
from export_candidate import BASE_SHA  # noqa: E402
from cert_supply import package_digest  # noqa: E402

PROJECT = HERE.parents[1]
TEAM_HELPER = HERE / 'native_team.mjs'  # execution's team preparation in the pinned simulator
# The registered inputs are named by a private registration manifest the caller supplies (--registration FILE with its
# --registration-sha256): {"schema": "g3-progress-registration@1", "inputs": {name: [project-relative path, sha256]}}.
# Nothing is read from a file whose bytes differ from its bound hash, and the manifest itself is hash-checked.
REGISTRATION_SCHEMA = 'g3-progress-registration@1'
INPUTS = ('draft', 'binding', 'families', 'progressMaster', 'budget', 'v1', 'bindings', 'identity:clean', 'identity:selected',
          'trainingRuntime', 'pool')
ACTIVE = None  # the registration main() loaded; library callers pass pins= explicitly


def load_registration(path, expected_sha256):
    """The registration's name -> (path, sha256) map, after the manifest's own hash and shape check out."""
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError('The registration manifest differs from its bound hash')
    doc = json.loads(path.read_bytes())
    inputs = doc.get('inputs') if isinstance(doc, dict) else None
    if (doc.get('schema') != REGISTRATION_SCHEMA or not isinstance(inputs, dict) or set(inputs) != set(INPUTS)
            or any(not (isinstance(v, list) and len(v) == 2 and all(isinstance(x, str) and x for x in v)) for v in inputs.values())):
        raise ValueError(f'{REGISTRATION_SCHEMA} with exactly the inputs {list(INPUTS)} required')
    return {name: tuple(value) for name, value in inputs.items()}


def resolve(pins):
    """The caller's registration, else the one main() loaded; never a built-in default."""
    pins = ACTIVE if pins is None else pins
    if pins is None:
        raise ValueError('A registration manifest is required (--registration, --registration-sha256)')
    return pins


SCREENS = ('early', 'final')
TRAINED = ('clean', 'selected')
TIE = 'clean'  # F2's last tie-break
POLICY = {'e34': 'H34', 'v1': 'V1', 'clean': 'CLEAN', 'selected': 'SELECTED'}
OPPONENT = attempt.OPPONENT
CENSOR_CAP = Fraction(1, 50)
E34_GATE, V1_GATE, F2_WITHIN = Fraction(1, 25), Fraction(1, 50), Fraction(1, 100)
EXPORT_SCHEMA, SCREEN_SCHEMA, VERDICT_SCHEMA = 'g3-progress-export@1', 'g3-progress-screen@1', 'g3-progress-verdict@1'
sha = attempt.sha


def registered(project=PROJECT, pins=None):
    """Every registered input, parsed, after its bytes match the bound hash."""
    pins = resolve(pins)
    out = {}
    for name, (rel, digest) in pins.items():
        path = Path(project) / rel
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f'Registered input {name} is missing or differs from its bound hash: {rel}')
        out[name] = json.loads(path.read_bytes())
    return out


def design(reg, screen, pins=None):
    """The screen's registered design: families, seed, repeats, home arms and the screened checkpoint."""
    pins = resolve(pins)
    if screen not in SCREENS:
        raise ValueError(f'Unknown screen {screen!r}')
    draft, binding, master = reg['draft'], reg['binding'], reg['progressMaster']['progressFamilies']
    if (master['result']['sha256'] != pins['families'][1] or master['binding']['sha256'] != pins['binding'][1]
            or reg['families']['screens'] != master['screens']):
        raise ValueError('Progress master and bound progress families disagree')
    families = [r['family'] for r in master['screens'][screen]]
    plan, change = draft['slots'][screen], binding['slotsChange'][screen]
    repeats = change['repeatsTo']
    if (len(families) != binding['screens'][screen] or len(set(families)) != len(families)
            or change['repeatsFrom'] != plan['repeats'] or change['slots'] != len(families) * repeats * 2):
        raise ValueError('Registered families, repeats and slot count disagree')
    arms = plan['homeArms']
    trained = [a.split('@')[0] for a in arms if '@' in a]
    if (arms[0] != 'e34' or set(trained) != set(TRAINED) or any(a.split('@')[1] != screen for a in arms if '@' in a)
            or not set(a for a in arms if '@' not in a) <= {'e34', 'v1'}):
        raise ValueError(f'Unexpected registered home arms {arms}')
    steps = {reg[f'identity:{a}']['stepsPerEpoch'] for a in TRAINED}
    total = {reg[f'identity:{a}']['updates'] for a in TRAINED}
    if len(steps) != 1 or len(total) != 1:
        raise ValueError('Arm identities disagree on the update schedule')
    steps, total = steps.pop(), total.pop()
    if screen == 'early':
        epoch, updates = draft['checkpoints']['early']['epoch'], draft['checkpoints']['early']['updates']
    else:
        epoch, updates = total // steps - 1, total
    if updates != (epoch + 1) * steps or updates > total or total % steps:
        raise ValueError('Screened checkpoint is not an epoch boundary of the registered schedule')
    return dict(screen=screen, families=families, keys={r['family']: r['key'] for r in master['screens'][screen]},
                seed=plan['seed'], repeats=repeats, homeArms=arms, trained=trained, epoch=epoch, updates=updates)


# ---- export -----------------------------------------------------------------------------------------------------------

def export(arm, screen, checkpoint_dir, exports, training_runtime, e34, python=sys.executable, project=PROJECT,
           pins=None, runner=subprocess.run):
    """Export one arm's screened checkpoint to the canonical policy form with the frozen training runtime's own
    export_candidate.py, after its readiness record proves the epoch, update count, size and training identity."""
    pins = resolve(pins)
    reg = registered(project, pins)
    d = design(reg, screen, pins)
    if arm not in d['trained']:
        raise ValueError(f'{arm} is not a trained arm of the {screen} screen')
    identity = reg[f'identity:{arm}']
    if identity.get('arm') != arm or identity.get('purpose') != 'generation':
        raise ValueError('Arm identity does not name this arm')
    runtime = Path(training_runtime)
    if sha(runtime / 'manifest.json') != pins['trainingRuntime'][1]:
        raise ValueError('Training runtime manifest differs from its bound hash')
    drift = [rel for rel, digest in reg['trainingRuntime']['files'].items()
             if not (runtime / rel).is_file() or sha(runtime / rel) != digest]
    if drift or 'kit/export_candidate.py' not in reg['trainingRuntime']['files']:
        raise ValueError(f'Training runtime differs from its manifest: {drift[:3]}')
    if sha(e34) != BASE_SHA:
        raise ValueError('e34 checkpoint differs from its pinned hash')
    folder = Path(checkpoint_dir)
    if folder.name != 'policy_weights' or folder.parent.name != 'ckpts':
        raise ValueError('Checkpoint folder must be RUN/ckpts/policy_weights')
    run_name = folder.parents[1].name
    checkpoint = folder / f"policy_epoch_{d['epoch']}.pt"
    ready_path = checkpoint.with_suffix('.ready.json')
    ready = json.loads(ready_path.read_bytes())
    if (ready.get('epoch') != d['epoch'] or ready.get('updates') != d['updates'] or ready.get('identity') != pins[f'identity:{arm}'][1]
            or ready.get('policyBytes') != checkpoint.stat().st_size):
        raise ValueError(f'Readiness record does not prove {arm}@{screen}: {ready}')
    before = sha(checkpoint)
    out = Path(exports) / run_name / 'ckpts/policy_weights' / checkpoint.name
    record_path = Path(str(out) + '.g3-export.json')
    if out.exists() or record_path.exists():
        raise FileExistsError('An export is never overwritten')
    out.parent.mkdir(parents=True, exist_ok=True)
    gins = {}
    for key, var in (('baseGin', 'UU_BASE_GIN'), ('gin', 'UU_FT_GIN')):  # the model configuration the arm trained under
        if sha(identity[key]['path']) != identity[key]['sha256']:
            raise ValueError(f'Training {key} differs from the arm identity')
        gins[var] = identity[key]['path']
    # The registry builds UUFinetuned from these variables (RUN = the training save_dir/run_name, as the trainer wrote it).
    env = os.environ | gins | dict(
        PYTHONPATH=f"{runtime / 'kit'}{os.pathsep}{runtime / 'source'}", UU_KAKUNA_CKPT=str(e34), UU_FT_CKPT_DIR=str(folder.parents[2]),
        UU_FT_RUN=run_name, UU_FT_EPOCH=str(d['epoch']), CUDA_VISIBLE_DEVICES='', ACCELERATE_USE_CPU='true', OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', WANDB_MODE='disabled',
        TORCHDYNAMO_DISABLE='1', AMAGO_FLEX_TRAIN_EAGER='1', PYTHONDONTWRITEBYTECODE='1')
    with open(str(out) + '.export.log', 'x') as log:
        runner([python, str(runtime / 'kit/export_candidate.py'), str(checkpoint), str(d['epoch']), str(out)],
               env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if sha(checkpoint) != before:
        raise ValueError('Source checkpoint changed during export')
    receipt_path = Path(str(out) + '.receipt.json')
    receipt = json.loads(receipt_path.read_bytes())
    exported = sha(out)
    if (receipt['output_sha256'] != exported or receipt['source_sha256'] != before or receipt['epoch'] != d['epoch']
            or receipt['base_sha256'] != BASE_SHA or receipt['output_tensors'] != 642 or receipt['key_shape_dtype_check'] is not True
            or receipt.get('training_eligible') is False or exported == BASE_SHA):
        raise ValueError('Export receipt does not prove a canonical export of this checkpoint')
    return attempt.dump(record_path, dict(
        schema=EXPORT_SCHEMA, arm=arm, screen=screen, epoch=d['epoch'], updates=d['updates'], runName=run_name,
        policyId=f"metamon:UUFinetuned:{run_name}:{d['epoch']}", identitySha256=pins[f'identity:{arm}'][1],
        ready=dict(path=str(ready_path), sha256=sha(ready_path)), sourceCheckpoint=dict(path=str(checkpoint), sha256=before),
        export=dict(path=str(out), sha256=exported), receipt=dict(path=str(receipt_path), sha256=sha(receipt_path)),
        producer=dict(path=str(runtime / 'kit/export_candidate.py'), sha256=sha(runtime / 'kit/export_candidate.py')),
        environment={k: env[k] for k in ('UU_BASE_GIN', 'UU_FT_GIN', 'UU_FT_CKPT_DIR', 'UU_FT_RUN', 'UU_FT_EPOCH', 'UU_KAKUNA_CKPT')},
        trainingRuntimeManifestSha256=pins['trainingRuntime'][1], recordedUtc=attempt.now()), exclusive=True)


def check_export(path, arm, d, pins=None):
    """An export record of this arm at this screen whose export, receipt and readiness bytes still match."""
    pins = resolve(pins)
    record = json.loads(Path(path).read_bytes())
    if (record.get('schema') != EXPORT_SCHEMA or record['arm'] != arm or record['screen'] != d['screen']
            or record['epoch'] != d['epoch'] or record['updates'] != d['updates']
            or record['identitySha256'] != pins[f'identity:{arm}'][1]
            or record['trainingRuntimeManifestSha256'] != pins['trainingRuntime'][1]
            or record['policyId'] != f"metamon:UUFinetuned:{record['runName']}:{d['epoch']}"):
        raise ValueError(f'Export record {path} is not {arm}@{d["screen"]}')
    for key in ('export', 'receipt', 'ready'):
        if sha(record[key]['path']) != record[key]['sha256']:
            raise ValueError(f'{arm} {key} bytes changed after export')
    return record


# ---- team block -------------------------------------------------------------------------------------------------------

def native_teams(texts, showdown, node):
    """Each team as the simulator at `showdown` prepares it for a game (native_team.mjs: import, gen9uu validation, pack):
    {'species': the roster a battle initializes} or {'problems': why the validator refuses it}."""
    done = subprocess.run([node, str(TEAM_HELPER), str(showdown)], input=json.dumps(texts), capture_output=True, text=True)
    teams = json.loads(done.stdout) if done.returncode == 0 else None
    if (not isinstance(teams, list) or len(teams) != len(texts)
            or not all(isinstance(t, dict) and (isinstance(t.get('species'), list) or t.get('problems')) for t in teams)):
        raise ValueError(f'The simulator did not read the teams (exit {done.returncode}): {done.stderr.strip()[-300:]}')
    return teams


def block(screen, pool, out, showdown, node, project=PROJECT, pins=None):
    """The screen's teams, copied from the team pool whose manifest is the bound pool manifest, as the controller's block.
    Each team's roster is the one a game initializes: the registered simulator (`showdown`, checked against the bindings'
    digest) imports, validates and packs the exact bytes copied, as execution does (native_team.mjs). A team the validator
    refuses, or whose prepared roster is not its registered family, never enters a block."""
    pins = resolve(pins)
    reg = registered(project, pins)
    d = design(reg, screen, pins)
    pool, out = Path(pool), Path(out)
    if sha(pool / 'manifest.json') != pins['pool'][1]:
        raise ValueError('Team pool manifest differs from the bound pool manifest')
    if package_digest(showdown) != reg['bindings']['simulator']['nativeDistDataConfigDigest']['sha256']:
        raise ValueError('The simulator differs from the registered simulator digest')
    entries = {f['sha256']: f for f in reg['pool']['families']}
    records, texts = [], {}
    for family in d['families']:
        entry = entries.get(family)
        if entry is None or entry['key'] != d['keys'][family]:
            raise ValueError(f'Screen family {family[:12]} has no matching pool entry')
        text = (pool / entry['representative']).read_text()
        if 'revivalblessing' in text.replace(' ', '').lower():
            raise ValueError(f'Screen family {family[:12]} carries Revival Blessing; stop and report')
        texts[entry['representative']] = text
        records.append(dict(family=family, key=entry['key'], source=entry['representative'],
                            sha256=hashlib.sha256(text.encode()).hexdigest()))
    for r, team in zip(records, native_teams([texts[r['source']] for r in records], showdown, node)):
        if 'species' not in team:
            raise ValueError(f"Screen family {r['family'][:12]} representative is not a legal team in the registered simulator "
                             f"({'; '.join(team['problems'])[:300]}); stop and report")
        key = '|'.join(sorted(team['species']))
        if key != r['key'] or hashlib.sha256(key.encode()).hexdigest() != r['family']:
            raise ValueError(f"Screen family {r['family'][:12]} representative plays as {key}, not that family's roster; "
                             'stop and report')
    root = os.path.commonpath([str(Path(r['source']).parent) for r in records])
    if out.exists():
        raise FileExistsError('A screen block is never rebuilt in place')
    for rel, text in texts.items():
        (out / 'pool' / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / 'pool' / rel).write_text(text)
    attempt.dump(out / 'pool/manifest.json', dict(schema='uu-certification-pool@1',
                                                  families=[{k: r[k] for k in ('family', 'source', 'sha256')} for r in records]))
    attempt.dump(out / 'block.json', dict(schema='uu-certification-block@1', certification=False, purpose='g3-progress-screen',
                                          screen=screen, poolManifestSha256=sha(out / 'pool/manifest.json'),
                                          sourcePoolManifestSha256=pins['pool'][1], teamRoot=root, families=records))
    return out / 'block.json'


# ---- schedule and run ---------------------------------------------------------------------------------------------------

def schedule(families, seed, repeats, arms):
    """Every arm on every slot of the registered rule; a slot's arms are adjacent, their order rotating by slot."""
    rows = []
    for k, s in enumerate(slot_plan(families, seed, repeats)):
        other = 'p2' if s['home'] == 'p1' else 'p1'
        for arm in arms[k % len(arms):] + arms[:k % len(arms)]:
            rows.append(dict(id=f"{s['slot']}-{arm}", slot=s['slot'], arm=arm, home=s['home'], family=s['family'],
                             policySeed=s['policySeed'], families=s['families'], models={s['home']: arm, other: OPPONENT}))
    return rows


def eligibility(d, early_verdict, failed, pins):
    """Trained arms that play this screen, and why each other one does not."""
    excluded = {arm: 'E3 instrumentation failure recorded' for arm in failed}
    if d['screen'] == 'final':
        if early_verdict is None:
            raise ValueError('The final screen needs the early verdict')
        v = json.loads(Path(early_verdict).read_bytes())
        if v.get('schema') != VERDICT_SCHEMA or v['screen'] != 'early' or v['registration'] != pins_record(pins):
            raise ValueError('Early verdict is not this registration\'s early screen verdict')
        for arm in d['trained']:
            if arm not in v['eligibleForFinal']:
                excluded.setdefault(arm, f"early verdict: {v['arms'][arm]['status']}")
    elif early_verdict is not None:
        raise ValueError('Only the final screen takes an early verdict')
    playing = [a for a in d['trained'] if a not in excluded]
    if not playing:
        raise ValueError(f'No eligible arm: no {d["screen"]} screen ({excluded})')
    return playing, excluded


def pins_record(pins):
    return {name: list(value) for name, value in pins.items()}


def check_settings(reg, settings):
    """The controller settings run the registered e34 and the registered v1 mixture under its own ensemble identity."""
    from actor_ensemble import policy_id
    fields = ('name', 'path', 'epoch', 'sha256')
    if settings['e34']['sha256'] != BASE_SHA:
        raise ValueError('Settings e34 is not the pinned e34')
    if [{k: m[k] for k in fields} for m in settings['members']] != [{k: m[k] for k in fields} for m in reg['v1']['members']]:
        raise ValueError('Settings v1 members differ from the registered v1 mixture')
    if settings['candidatePolicyId'] != policy_id(settings['members']):
        raise ValueError('Settings v1 policy id is not the ensemble identity of its members')


def check_gate(reg, gate_path, block_path, base_runtime, families):
    """A passing lead-preview gate over exactly this block's teams under exactly this runtime and pinned simulator."""
    gate = json.loads(Path(gate_path).read_bytes())
    pin = reg['bindings']['simulator']['nativeDistDataConfigDigest']['sha256']
    if not (gate.get('schema') == 'uu-lead-preview-gate@1' and gate.get('ok') is True and gate.get('bad') == {}
            and gate.get('teams') == families and gate.get('manifestSha256') == sha(block_path)
            and gate.get('runtimeVerified') is True and gate.get('runtimeManifestSha256') == sha(Path(base_runtime) / 'runtime-manifest.json')
            and gate.get('simulatorDigest') == pin and gate.get('sourceTreeSha256')):
        raise ValueError('Lead-preview gate does not pass this block under this runtime and the pinned simulator')
    return dict(sourceTreeSha256=gate['sourceTreeSha256'], simulatorDigest=gate['simulatorDigest'])


HARNESS_DEVIATION_SCHEMA = 'g3-progress-harness-deviation@1'


def harness_deviations(reg, base_runtime, identities, record=None):
    """Where the runtime's worker or Metamon tree differs from the registered harness bindings. Any difference refuses
    unless `record` (a decision recorded outside this program) names exactly these differences."""
    backend = reg['bindings']['observationBackend']
    used = dict(worker=json.loads((Path(base_runtime) / 'runtime-manifest.json').read_bytes()).get('scripts/metamon-worker.py'),
                metamonTree=identities['sourceTreeSha256'])
    registered_ = dict(worker=backend['worker']['sha256'], metamonTree=backend['metamonFork']['treeSha256'])
    found = {k: dict(registered=registered_[k], used=used[k]) for k in used if used[k] != registered_[k]}
    declared = json.loads(Path(record).read_bytes()) if record else None
    if found and (declared is None or declared.get('schema') != HARNESS_DEVIATION_SCHEMA or declared.get('deviations') != found
                  or not declared.get('decision')):
        raise ValueError(f'Runtime differs from the registered harness bindings: {found}; '
                         'a recorded decision naming exactly these deviations is required')
    if declared is not None and not found:
        raise ValueError('A harness deviation record was given but the runtime matches the registered bindings')
    return found


def configure(screen, out, settings, base_runtime, block_dir, preview_gate, exports, lanes, early_verdict=None, failed=None,
              harness_deviation=None, project=PROJECT, pins=None):
    """One screen directory: screen.json (every binding) and run/ (attempt.write_run, qualification mode)."""
    pins = resolve(pins)
    reg = registered(project, pins)
    d = design(reg, screen, pins)
    failed = dict(failed or {})
    if set(failed) - set(TRAINED):
        raise ValueError('Only a trained arm can be recorded as failed')
    playing, excluded = eligibility(d, early_verdict, failed, pins)
    records = {}
    for path in exports:
        arm = json.loads(Path(path).read_bytes()).get('arm')
        if arm in records or arm not in playing:
            raise ValueError(f'Export record for {arm!r} is duplicated or not a playing arm')
        records[arm] = (path, check_export(path, arm, d, pins))
    if set(records) != set(playing):
        raise ValueError(f'Export records must cover exactly {playing}')
    settings = json.loads(Path(settings).read_bytes())
    check_settings(reg, settings)
    block_path = Path(block_dir) / 'block.json'
    blk = json.loads(block_path.read_bytes())
    if (blk.get('schema') != 'uu-certification-block@1' or blk.get('screen') != screen
            or [r['family'] for r in blk['families']] != d['families']
            or sha(Path(block_dir) / 'pool/manifest.json') != blk['poolManifestSha256']):
        raise ValueError('Block does not hold exactly this screen\'s families')
    identities = check_gate(reg, preview_gate, block_path, base_runtime, len(d['families']))
    deviations = harness_deviations(reg, base_runtime, identities, harness_deviation)
    arms = [POLICY[a.split('@')[0]] for a in d['homeArms'] if a.split('@')[0] not in excluded]
    games = len(d['families']) * d['repeats'] * 2 * len(arms)
    table = {row[0]: row for row in reg['budget']['change']['bindingRevision']['costTable']['rows']}
    early_budget = {row[1] for row in table.values()}
    if len(early_budget) != 1 or (screen == 'final' and games != table[len(playing)][2]) or (
            screen == 'early' and not failed and games != early_budget.pop()):
        raise ValueError(f'{games} games is not the registered {screen} budget')
    rows = schedule(d['families'], d['seed'], d['repeats'], arms)
    chunks = attempt.units(rows, 2 * len(d['families']) * len(arms), arms)
    policy_rows = [dict(row, name='V1') if row['name'] == attempt.HOME_B1 else row for row in
                   attempt.policies(settings, ['H34', OPPONENT] + ([attempt.HOME_B1] if 'V1' in arms else []))]
    policy_rows += [dict(name=POLICY[arm], path=rec['export']['path'], epoch=rec['epoch'], sha256=rec['export']['sha256'],
                         policyId=rec['policyId'], pick='displayed') for arm, (_, rec) in records.items()]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'screen.json').exists() or (out / 'run').exists():
        raise FileExistsError('A screen is configured once')
    cfg = attempt.write_run(out, 'run', rows, chunks, policy_rows, settings, POLICY[playing[0]], base_runtime,
                            Path(block_dir) / 'pool', block_path, lanes, identities=identities)
    bound = lambda p: dict(path=str(p), sha256=sha(p))
    return attempt.dump(out / 'screen.json', dict(
        schema=SCREEN_SCHEMA, screen=screen, registration=pins_record(pins), design=d, arms=arms, playing=playing,
        excluded=excluded, games=games, units=len(chunks), lanes=cfg['lanes'],
        exports={arm: bound(path) for arm, (path, _) in records.items()}, block=bound(block_path), previewGate=bound(preview_gate),
        earlyVerdict=bound(early_verdict) if early_verdict else None, failed={arm: bound(p) for arm, p in failed.items()},
        harnessDeviations=deviations, harnessDeviation=bound(harness_deviation) if harness_deviation else None,
        runConfigSha256=sha(out / 'run/config.json'), configuredUtc=attempt.now()), exclusive=True)


def verify_screen(screen_dir, project=PROJECT, pins=None):
    """The screen's bindings still hold: registration, exports, block, gate, early verdict, failure evidence, run config."""
    pins = resolve(pins)
    screen_dir = Path(screen_dir)
    s = json.loads((screen_dir / 'screen.json').read_bytes())
    if s.get('schema') != SCREEN_SCHEMA or s['registration'] != pins_record(pins):
        raise ValueError('Screen was configured under another registration')
    reg = registered(project, pins)
    if design(reg, s['screen'], pins) != s['design']:
        raise ValueError('Registered design changed after configuration')
    bound = [s['block'], s['previewGate'], *s['exports'].values(), *s['failed'].values()] + [
        s[k] for k in ('earlyVerdict', 'harnessDeviation') if s[k]]
    for item in bound:
        if sha(item['path']) != item['sha256']:
            raise ValueError(f"Bound screen input changed: {item['path']}")
    for arm, item in s['exports'].items():
        check_export(item['path'], arm, s['design'], pins)
    if sha(screen_dir / 'run/config.json') != s['runConfigSha256']:
        raise ValueError('Run config changed after configuration')
    return s


def run(screen_dir, resume=False, project=PROJECT, pins=None):
    pins = resolve(pins)
    verify_screen(screen_dir, project, pins)
    return attempt.run(Path(screen_dir) / 'run', resume=resume)


# ---- verdict ------------------------------------------------------------------------------------------------------------

def contrast(rows, scores, arm, comparator, seed):
    """Home arm minus comparator within slot, all planned slots, pessimistic for missing games; plus complete pairs only."""
    by_slot = {}
    for row in rows:
        by_slot.setdefault(row['slot'], {})[row['arm']] = row
    pessimistic, observed = [], []
    for slot, arms in by_slot.items():
        a, c = scores.get(arms[arm]['id']), scores.get(arms[comparator]['id'])
        family = arms[arm]['family']
        pessimistic.append(dict(family=family, slotID=slot, score=(0. if a is None else a) - (1. if c is None else c)))
        if a is not None and c is not None:
            observed.append(dict(family=family, slotID=slot, score=a - c))
    means = {}
    for p in pessimistic:
        means.setdefault(p['family'], []).append(Fraction(p['score']))
    exact = sum(sum(v) / len(v) for v in means.values()) / len(means)
    return dict(comparator=comparator, slots=len(pessimistic), completePairs=len(observed), exactMean=exact,
                pessimistic=paired_inference(pessimistic, 'score', seed=seed),
                observed=paired_inference(observed, 'score', seed=seed))


def apply_rules(screen, valid, contrasts, playing, excluded):
    """E1/E2 (early) or F1-F3 (final) applied to the pessimistic contrasts. contrasts[arm][comparator] = contrast()."""
    arms = {arm: dict(status='INELIGIBLE', reason=reason) for arm, reason in excluded.items()}
    if screen == 'early':
        for arm in playing:
            e34 = contrasts[arm]['e34']
            upper = e34['pessimistic']['ci95'][1]
            if not valid:
                arms[arm] = dict(status='INELIGIBLE', reason='invalid screen: censoring above 2%')
            elif upper < 0:
                arms[arm] = dict(status='STOPPED_E1', reason=f'(arm - e34) pessimistic ci95 upper {upper} < 0')
            else:
                arms[arm] = dict(status='CONTINUES', reason=f'(arm - e34) pessimistic ci95 upper {upper} >= 0')
        eligible = [a for a in TRAINED if arms.get(a, {}).get('status') == 'CONTINUES']
        stopped = [a for a in TRAINED if arms.get(a, {}).get('status') == 'STOPPED_E1']
        return dict(arms=arms, eligibleForFinal=eligible, finalScreen=bool(eligible),
                    rule='E2' if len(stopped) == len(TRAINED) else 'E1' if eligible else 'NO_ELIGIBLE_ARM',
                    generationStops=not eligible)
    passing = []
    for arm in playing:
        e34, v1 = contrasts[arm]['e34'], contrasts[arm]['v1']
        checks = dict(validScreen=valid, e34Mean=e34['exactMean'] >= E34_GATE, e34Lower=e34['pessimistic']['ci95'][0] > 0,
                      v1Mean=v1['exactMean'] >= V1_GATE)
        arms[arm] = dict(status='PASSES_F1' if all(checks.values()) else 'FAILS_F1', checks=checks)
        if all(checks.values()):
            passing.append(arm)
    if not passing:
        return dict(arms=arms, passing=[], challenger=None, rule='F3', generationStops=True)
    best = max(contrasts[a]['v1']['exactMean'] for a in passing)
    near = [a for a in passing if best - contrasts[a]['v1']['exactMean'] <= F2_WITHIN]
    lower = max(contrasts[a]['e34']['pessimistic']['ci95'][0] for a in near)
    tied = [a for a in near if contrasts[a]['e34']['pessimistic']['ci95'][0] == lower]
    challenger = tied[0] if len(tied) == 1 else TIE if TIE in tied else tied[0]
    return dict(arms=arms, passing=passing, challenger=challenger, rule='F2', generationStops=False,
                tieBreak='v1 mean' if len(near) == 1 else 'e34 lower bound' if len(tied) == 1 else 'clean')


def evaluate(s, rows, scores, states):
    """The screen's verdict from its scored schedule and terminal states (no file access)."""
    d = s['design']
    planned = len(rows)
    censored = sum(state == 'CENSORED' for state in states.values())
    valid = Fraction(censored, planned) <= CENSOR_CAP
    comparators = ['e34'] + (['v1'] if 'V1' in s['arms'] else [])
    contrasts = {arm: {c: contrast(rows, scores, POLICY[arm], POLICY[c], d['seed']) for c in comparators} for arm in s['playing']}
    result = apply_rules(s['screen'], valid, contrasts, s['playing'], s['excluded'])
    missing = Counter((row['arm'], states[row['id']]) for row in rows if states[row['id']] != 'TERMINAL')
    failed = sum(n for (arm, state), n in missing.items() if state != 'CENSORED')
    for arm in contrasts:
        for c in contrasts[arm].values():
            c['exactMean'] = str(c['exactMean'])
    return dict(schema=VERDICT_SCHEMA, screen=s['screen'], registration=s['registration'], design=d, homeArmPolicies=s['arms'],
                plannedGames=planned, censoredGames=censored, censoringFraction=censored / planned, validScreen=valid,
                missingByArmAndState={f'{arm}:{state}': n for (arm, state), n in sorted(missing.items())},
                nonCensoredMissingGames=failed, harnessDeviations=s['harnessDeviations'], contrasts=contrasts, **result)


def verdict(screen_dir, project=PROJECT, pins=None):
    """verdict.json, written once, after the terminal receipt reconciles every scheduled game."""
    pins = resolve(pins)
    screen_dir = Path(screen_dir)
    s = verify_screen(screen_dir, project, pins)
    rows, scores, receipt = attempt.scored(screen_dir / 'run')
    closed = json.loads(receipt.read_bytes())
    if closed['configSha256'] != s['runConfigSha256']:
        raise ValueError('Terminal receipt belongs to another run config')
    states = {r['id']: r['state'] for r in closed['rows']}
    result = evaluate(s, rows, scores, states)
    result.update(screenSha256=sha(screen_dir / 'screen.json'), terminalReceiptSha256=sha(receipt), decidedUtc=attempt.now())
    return attempt.dump(screen_dir / 'verdict.json', result, exclusive=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--registration', required=True, help='private registration manifest (g3-progress-registration@1)')
    p.add_argument('--registration-sha256', required=True)
    p.add_argument('--project', default=str(PROJECT), help='project root the registered paths are relative to')
    sub = p.add_subparsers(dest='action', required=True)
    s = sub.add_parser('export')
    for name in ('--arm', '--screen', '--checkpoint-dir', '--exports', '--training-runtime', '--e34'):
        s.add_argument(name, required=True)
    s.add_argument('--python', default=sys.executable)
    s = sub.add_parser('block')
    for name in ('--screen', '--pool', '--showdown', '--node', '--out'):
        s.add_argument(name, required=True)
    s = sub.add_parser('configure')
    for name in ('--screen', '--out', '--settings', '--base-runtime', '--block', '--preview-gate'):
        s.add_argument(name, required=True)
    s.add_argument('--exports', nargs='+', required=True)
    s.add_argument('--lanes', type=int, required=True)
    s.add_argument('--early-verdict')
    s.add_argument('--failed', nargs='*', default=[], help='ARM=EVIDENCE: an arm recorded FAILED under E3')
    s.add_argument('--harness-deviation', help='recorded decision naming every worker/Metamon-tree difference from the bindings')
    s = sub.add_parser('run')
    s.add_argument('screen_dir')
    s.add_argument('--resume', action='store_true')
    sub.add_parser('verdict').add_argument('screen_dir')
    a = p.parse_args(argv)
    global ACTIVE
    ACTIVE = load_registration(a.registration, a.registration_sha256)
    try:
        return act(a, Path(a.project))
    finally:
        ACTIVE = None  # a loaded registration never outlives the command that was given it


def act(a, project):
    if a.action == 'export':
        print(export(a.arm, a.screen, a.checkpoint_dir, a.exports, a.training_runtime, a.e34, a.python, project=project))
    elif a.action == 'block':
        print(block(a.screen, a.pool, a.out, a.showdown, a.node, project))
    elif a.action == 'configure':
        failed = dict(item.split('=', 1) for item in a.failed)
        print(configure(a.screen, a.out, a.settings, a.base_runtime, a.block, a.preview_gate, a.exports, a.lanes,
                        a.early_verdict, failed, a.harness_deviation, project))
    elif a.action == 'run':
        return run(a.screen_dir, a.resume, project)
    else:
        path = verdict(a.screen_dir, project)
        v = json.loads(path.read_bytes())
        print(json.dumps({k: v[k] for k in ('screen', 'validScreen', 'rule', 'generationStops')}
                         | ({'eligibleForFinal': v['eligibleForFinal']} if v['screen'] == 'early' else {'challenger': v['challenger']})))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
