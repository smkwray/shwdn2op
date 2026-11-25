"""Advantage-weight concentration gate for a generation training arm, read at the end of its critic-only warm-up.

    python weight_gate.py --amendment GATE.json --amendment-sha256 SHA --arm NAME --setting NAME \
        --initializer CHECKPOINT.pt --initializer-sha256 SHA \
        --exclude HOLDBACK_MANIFEST.json SHA --exclude DIAGNOSTIC_RESERVE_MANIFEST.json SHA \
        --out RESULT.json -- <the arm's generation_train.py arguments, with --resume its warm-up checkpoint>

Exit status: 0 only when the result is written and every bound passed; FAILED_VERDICT (3) when the result is written
and a bound failed; anything else (a crash or a refusal) writes no result. A caller that checks only process success
therefore never proceeds on a failed or missing verdict.

What is registered is enforced from the registration itself, not from the caller: the gate file (sample, the named
setting and its bounds) is hash-checked, and so is the preregistration it amends (its `amends`/`amendsSha256`), which
names the arms and the exclusions. --arm must be a registered arm; an arm whose registration names a canonical
initializer sha256 must be gated with exactly that initializer. Exactly two exclusions are required: the holdback at
its registered digest, and one other diagnostic reserve manifest holding at least the registered number of reserved
battles.

The arm's own trainer is constructed by generation_train.main from its own arguments (gin, identity, manifest
allowlist, reward) and resumed from the native training state written when its critic-only warm-up ended. The
--initializer file, the arm identity's mandatory baseSha256 and the init checkpoint the trainer's native finetune entry
resolves from its own arguments must all hash to --initializer-sha256. Before any forward the gate requires that state's update counter to equal the trainer's --critic-warmup-updates, every primary
(timestep encoder, trajectory encoder, actor) tensor to be bit-identical to the initializer checkpoint, and the critic
to have moved. Instead of learning, it then takes a seeded whole-battle sample of the trainer's --data-manifest and
feeds it, sliced and collated exactly as the trainer's dataset and DataLoader do, through the trainer's own step with
only the optimizer part removed: metamon's MetamonAMAGOExperiment.train_step (which injects the normalization mask into
the live filter) calls amago's Experiment.train_step, which for the gate's duration is the single forward call
`policy_aclr(batch, log_step=False)` under no_grad (no zero_grad, backward, clipping, optimizer, scheduler or target
update).

This file computes no advantage, weight or mask. Each row is generation_monitor.weight_stats over exactly what the live
policy.fbc_filter_func instance returned at its one call for that microbatch, under exactly the mask the live
policy.edit_actor_mask returned to the actor loss in the same forward, both at the deployed (last) gamma. The filter
setting and pass bounds come from the registered gate file; a live filter whose beta/clips differ is refused.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sys

import numpy as np
import torch

from generation_monitor import Preserved, native_processor, sha256, weight_stats

SCHEMA = 'uu-generation-weight-gate@3'
SETTING_KEYS = ('beta', 'clip_weights_low', 'clip_weights_high')
BOUND_KEYS = {'minPooledESSFraction', 'minMedianRowESSFraction', 'maxMedianRowMaxWeightOverMeanPOVWeight',
              'maxClippedHighFraction', 'maxClippedLowFraction'}
SAMPLE_KEYS = {'seed', 'battles'}
# Frozen during the critic-only warm-up (generation_train.set_critic_warmup); the critic is what the warm-up trains.
PRIMARY = ('tstep_encoder.', 'traj_encoder.', 'actor.')
CRITIC = 'critics.'
FAILED_VERDICT = 3  # exit status when the result was written and at least one registered bound failed
DIGEST = re.compile(r'(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])')


class GateComplete(Exception):
    """Raised after the result is written so the native finetune entry point never reaches learning."""


def metamon_step():
    """metamon's own train_step, taken before generation_train replaces the class attribute with its wrapper."""
    from metamon.rl.metamon_to_amago import MetamonAMAGOExperiment
    step = MetamonAMAGOExperiment.__dict__.get('train_step')
    if getattr(step, '__module__', None) != 'metamon.rl.metamon_to_amago' or step.__qualname__ != 'MetamonAMAGOExperiment.train_step':
        raise RuntimeError('MetamonAMAGOExperiment.train_step is not metamon\'s own step')
    return step


def load_gate(path, expected_sha, setting, arm):
    """The registered gate block: sample rule, one named filter setting and its pass bounds; nothing defaulted. Then
    the hash-bound preregistration it amends: the named arm (and the initializer sha256 its registration names, if
    any) and the registered exclusions."""
    path = Path(path);raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:raise ValueError('Gate registration changed')
    amendment = json.loads(raw);gate = amendment['gate']
    if setting not in gate['settings'] or setting not in gate['bounds']:
        raise ValueError(f'Setting {setting!r} is not registered: {sorted(gate["settings"])}')
    sample, chosen, bounds = gate['sample'], gate['settings'][setting], gate['bounds'][setting]
    if set(sample) != SAMPLE_KEYS or set(chosen) != set(SETTING_KEYS) or set(bounds) != BOUND_KEYS:
        raise ValueError('Gate registration keys differ')
    if type(sample['seed']) is not int or type(sample['battles']) is not int or sample['battles'] < 1:
        raise ValueError('Gate sample needs an integer seed and battle count')
    base = path.parent / amendment['amends']
    if sha256(base) != amendment['amendsSha256']:raise ValueError('The preregistration the gate amends changed')
    prereg = json.loads(base.read_bytes());arms = prereg['training']['arms']
    if arm not in arms:raise ValueError(f'Arm {arm!r} is not registered: {sorted(arms)}')
    pinned = DIGEST.findall(arms[arm])
    if len(pinned) > 1:raise ValueError(f'Arm {arm!r} registers more than one sha256')
    data = prereg['data'];reserve = data['diagnosticReserve']['battles']
    if type(reserve) is not int or reserve < 1:raise ValueError('Registered diagnostic reserve needs a battle count')
    registered = dict(arm=arm, initializerSha256=pinned[0] if pinned else None, preregSha256=amendment['amendsSha256'],
                      holdbackSha256=data['holdbackManifestSha256'], reserveBattles=reserve)
    return sample, {k: float(chosen[k]) for k in SETTING_KEYS}, {k: float(v) for k, v in bounds.items()}, registered


def arm_initializer(registered, expected):
    """An arm whose registration names its canonical initializer is gated with exactly that initializer."""
    pinned = registered['initializerSha256']
    if pinned is not None and expected != pinned:
        raise ValueError(f'Arm {registered["arm"]!r} registers initializer {pinned}; --initializer-sha256 is {expected}')
    return pinned


def exclusions(pairs, registered):
    """Exactly the registered exclusions, each loaded by filter_families.reserve_manifest at its digest: the holdback
    at its registered digest and one distinct diagnostic reserve of at least the registered number of battles.
    Returns ({role: {path, sha256, povs}}, the union of reserved payload sha256s)."""
    from filter_families import reserve_manifest
    digests = [digest for _, digest in pairs]
    if len(pairs) != 2 or len(set(digests)) != 2:
        raise ValueError(f'Exactly two distinct --exclude manifests are registered (holdback and diagnostic reserve); got {len(pairs)}')
    if registered['holdbackSha256'] not in digests:raise ValueError('The registered holdback manifest is not excluded')
    roles = {('holdback' if digest == registered['holdbackSha256'] else 'diagnosticReserve'): (path, digest) for path, digest in pairs}
    records = {role: reserve_manifest(Path(path), digest) for role, (path, digest) in roles.items()}
    battles = len(records['diagnosticReserve']['fileSha256s']) // 2
    if battles < registered['reserveBattles']:
        raise ValueError(f'Diagnostic reserve holds {battles} battles; {registered["reserveBattles"]} are registered')
    described = {role: dict(path=str(roles[role][0]), sha256=roles[role][1], povs=len(r['fileSha256s'])) for role, r in records.items()}
    return described, {h for r in records.values() for h in r['fileSha256s']}


def trainer_options(trainer):
    """The generation_train options the gate depends on, read from the arm's own argument list (before the native '--')."""
    own = trainer[:trainer.index('--')] if '--' in trainer else trainer
    value = lambda name: own[own.index(name) + 1] if own.count(name) == 1 else None
    manifest, resume, warmup, identity = (value(n) for n in ('--data-manifest', '--resume', '--critic-warmup-updates', '--identity'))
    if manifest is None:raise ValueError('The gate samples the trainer\'s own --data-manifest')
    if resume is None:raise ValueError('The gate reads the arm\'s warm-up checkpoint: --resume is required')
    if warmup is None or not warmup.isdigit() or int(warmup) < 1:raise ValueError('The trainer must declare a critic-only warm-up')
    if identity is None:raise ValueError('The trainer must declare its frozen identity')
    return Path(manifest).resolve(), int(warmup), Path(identity)


def native_initializer(trainer):
    """The init checkpoint metamon.rl.finetune itself loads for these native arguments (after the trainer's own '--'):
    finetune's own parser and _resolve_checkpoint_path, so --base_checkpoint/--prev_run_* and the pinned-model
    environment resolve exactly as in the trainer process."""
    if '--' not in trainer:raise ValueError('The trainer arguments need the native finetune arguments after --')
    from metamon.rl import finetune
    args = finetune.add_cli(argparse.ArgumentParser()).parse_args(trainer[trainer.index('--') + 1:])
    return Path(finetune._resolve_checkpoint_path(args, finetune.get_pretrained_model(args.base_model)))


def bind_initializer(declared, initializer, expected, native):
    """The arm identity must name its initializer, and the --initializer file, the identity's baseSha256 and the
    checkpoint the trainer's native entry loads must all be that one sha256."""
    if 'baseSha256' not in declared:raise ValueError('Arm identity must bind its initializer: baseSha256 is missing')
    found = {'--initializer file': sha256(initializer), 'identity baseSha256': declared['baseSha256'],
             'trainer init checkpoint': sha256(native)}
    differ = [name for name, digest in found.items() if digest != expected]
    if differ:raise ValueError(f'Initializer binding differs from --initializer-sha256: {", ".join(differ)}')
    return dict(sha256=expected, nativeInitCheckpoint=str(native))


def sample(rows, seed, battles, excluded):
    """Whole battles from a frozen training manifest's kept rows, ranked by sha256(f'{seed}:{block}:{battle_tag}');
    the first `battles` are taken with both POVs, then the POVs are permuted by numpy default_rng(seed).
    Any manifest payload in `excluded` (holdback/reserve SHA256s) fails the gate rather than being skipped."""
    groups = {}
    for row in rows:groups.setdefault((str(row['block']), str(row['battle_tag'])), []).append(row)
    for pair in groups.values():
        if len(pair) != 2 or sorted(r['player'] for r in pair) != ['p1', 'p2']:raise ValueError('Training battle must keep both seats')
        if any(r['sha256'] in excluded for r in pair):raise ValueError('Holdback/reserve payload is in the training manifest')
    if len(groups) < battles:raise ValueError(f'Manifest has {len(groups)} battles, gate needs {battles}')
    rank = lambda key: hashlib.sha256(f'{seed}:{key[0]}:{key[1]}'.encode()).hexdigest()
    chosen = sorted(groups, key=rank)[:battles]
    povs = [r for key in chosen for r in sorted(groups[key], key=lambda r: r['player'])]
    return [povs[i] for i in np.random.default_rng(seed).permutation(len(povs))]


def check_warmed(experiment, initializer, warmup_updates):
    """The resumed state is the end of the critic-only warm-up: counter at the warm-up length, primary tensors
    bit-identical to the initializer, critic moved. Returns the counts it checked."""
    e = experiment
    if e.grad_update_counter != warmup_updates:
        raise ValueError(f'Gate reads the warm-up checkpoint at update {warmup_updates}, not {e.grad_update_counter}')
    start = torch.load(initializer, map_location='cpu', weights_only=True)
    state = {k: v.detach().cpu() for k, v in e.policy.state_dict().items()}
    primary = sorted(k for k in state if k.startswith(PRIMARY))
    if not primary or primary != sorted(k for k in start if k.startswith(PRIMARY)):
        raise ValueError('Primary tensors differ in name from the initializer')
    moved = [k for k in primary if not torch.equal(state[k], start[k])]
    if moved:raise ValueError(f'Primary tensors changed during the critic-only warm-up: {len(moved)}, e.g. {moved[0]}')
    critic = [k for k in state if k.startswith(CRITIC) and k in start]
    if not critic or all(torch.equal(state[k], start[k]) for k in critic):raise ValueError('The critic did not move during the warm-up')
    return dict(updates=e.grad_update_counter, primaryTensorsIdentical=len(primary),
                criticTensorsChanged=sum(not torch.equal(state[k], start[k]) for k in critic))


def read_weights(experiment, groups, setting, seed, step):
    """Per microbatch: the live filter's own output and the live actor-loss mask, both from the trainer's forward.
    Raises on any recipe, setting, call-count or parameter change."""
    from amago.experiment import Experiment
    from amago.loading import RLData_pad_collate
    e = experiment;p = e.policy;live = p.fbc_filter_func
    found = {k: float(getattr(live, k)) for k in SETTING_KEYS}
    if found != setting:raise ValueError(f'Live filter setting {found} differs from the registered {setting}')
    if (getattr(live, 'seq_enabled', None) is not False or getattr(live, 'clip_delta', None) is None
            or p.use_is_correction is not False or p.bc_coeff != 0 or not p.offline_coeff > 0 or p.online_coeff != 0 or p.fake_filter):
        raise ValueError('Gate requires the production recipe: exponential-filter actor loss only, no sequence/IS/BC/online branch')
    # The DataLoader's dataset slices each sampled trajectory (amago RLDataset.__getitem__); the gate uses its settings.
    length, padding = e.dataset.max_seq_len, e.dataset.padded_sampling
    counter, before = e.grad_update_counter, [q.detach().clone() for q in p.parameters()]
    cls = type(live);original, native, edit = cls.__call__, Experiment.train_step, p.edit_actor_mask
    seen, masks = [], []
    def capture(instance, advantage):
        out = original(instance, advantage)
        if instance is live:seen.append(out.detach())
        return out
    def actor_mask(batch, actor_loss, pad_mask):
        out = edit(batch, actor_loss, pad_mask)
        masks.append(out.detach())
        return out
    def forward_only(self, batch, log_step):
        with torch.no_grad():return self.policy_aclr(batch, log_step=log_step)
    rows, device = [], e.accelerator.device
    cls.__call__, Experiment.train_step, p.edit_actor_mask = capture, forward_only, actor_mask
    try:
        with Preserved(list(p.modules()), device):
            random.seed(seed);torch.manual_seed(seed);p.train()
            for group in groups:
                data = [d.random_slice(length=length, padded_sampling=padding) if length is not None else d for d in group]
                batch = RLData_pad_collate(data).to(device);seen.clear();masks.clear()
                step(e, batch, False)
                if len(seen) != 1 or len(masks) != 1:
                    raise RuntimeError(f'Trainer forward called the live filter {len(seen)} and the actor mask {len(masks)} times')
                weights, valid = seen[0][:, :-1, -1:, 0].float(), masks[0][:, :, -1:, 0]  # filter output drops the duplicated last step
                if valid.dtype != torch.bool or valid.shape != weights.shape:raise ValueError('Actor-loss mask and weights differ in shape')
                row = weight_stats(weights, valid, (live.clip_weights_low, live.clip_weights_high))
                row['povs'] = len(group);rows.append(row)
    finally:
        cls.__call__, Experiment.train_step = original, native
        p.edit_actor_mask = edit
    if e.grad_update_counter != counter or any(not torch.equal(a, b) for a, b in zip(before, p.parameters())):
        raise RuntimeError('Gate changed the policy parameters or update counter')
    return rows


def pool(rows):
    """Exact pooled sums over microbatch rows (each row is its own trainer normalization), plus row medians
    (upper median, as generation_monitor.critic_weight_summary)."""
    if not rows:raise ValueError('No gate rows')
    n = sum(r['decisions'] for r in rows);total = sum(r['sumWeights'] for r in rows);squares = sum(r['sumSquaredWeights'] for r in rows)
    median = lambda values: sorted(values)[len(values) // 2]
    # A row's largest weight relative to the weight an average sampled POV carries in that microbatch.
    per_pov = [r['maxOverMean'] * r['povs'] / r['decisions'] for r in rows]
    return dict(rows=len(rows), povs=sum(r['povs'] for r in rows), decisions=n, pooledKishESS=total * total / squares,
                pooledESSFraction=total * total / squares / n,
                medianRowESSFraction=median([r['essFraction'] for r in rows]), minRowESSFraction=min(r['essFraction'] for r in rows),
                medianRowMaxOverMean=median([r['maxOverMean'] for r in rows]), maxRowMaxOverMean=max(r['maxOverMean'] for r in rows),
                medianRowMaxWeightOverMeanPOVWeight=median(per_pov), maxRowMaxWeightOverMeanPOVWeight=max(per_pov),
                clippedHighFraction=sum(r['clippedHighFraction'] * r['decisions'] for r in rows) / n,
                clippedLowFraction=sum(r['clippedLowFraction'] * r['decisions'] for r in rows) / n)


def verdict(summary, bounds):
    """Every registered bound, by name; an empty list is a pass."""
    checks = [('minPooledESSFraction', summary['pooledESSFraction'] >= bounds['minPooledESSFraction']),
              ('minMedianRowESSFraction', summary['medianRowESSFraction'] >= bounds['minMedianRowESSFraction']),
              ('maxMedianRowMaxWeightOverMeanPOVWeight',
               summary['medianRowMaxWeightOverMeanPOVWeight'] <= bounds['maxMedianRowMaxWeightOverMeanPOVWeight']),
              ('maxClippedHighFraction', summary['clippedHighFraction'] <= bounds['maxClippedHighFraction']),
              ('maxClippedLowFraction', summary['clippedLowFraction'] <= bounds['maxClippedLowFraction'])]
    return [name for name, ok in checks if not ok]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--amendment', required=True, type=Path);parser.add_argument('--amendment-sha256', required=True)
    parser.add_argument('--arm', required=True);parser.add_argument('--setting', required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--initializer', required=True, type=Path);parser.add_argument('--initializer-sha256', required=True)
    parser.add_argument('--exclude', nargs=2, action='append', required=True, metavar=('MANIFEST', 'SHA256'))
    a, trainer = parser.parse_known_args(argv)
    if trainer[:1] == ['--']:trainer = trainer[1:]
    if a.out.exists():raise FileExistsError(a.out)
    spec, setting, bounds, registered = load_gate(a.amendment, a.amendment_sha256, a.setting, a.arm)
    arm_initializer(registered, a.initializer_sha256)
    excluded_manifests, excluded = exclusions(a.exclude, registered)
    manifest_path, warmup, identity = trainer_options(trainer)
    initializer = bind_initializer(json.loads(identity.read_bytes()), a.initializer, a.initializer_sha256, native_initializer(trainer))
    rows = sample(json.loads(manifest_path.read_bytes())['kept'], spec['seed'], spec['battles'], excluded)
    paths = [manifest_path.parent / f'pile-{r["sourcePile"]}/UUKakuna/metamon/gen9uu' / r['file'] for r in rows]
    for path, row in zip(paths, rows):
        if sha256(path) != row['sha256']:raise ValueError(f'Manifest payload changed: {path}')
    step = metamon_step()
    from metamon.rl.metamon_to_amago import MetamonAMAGOExperiment
    outcome = []
    def gate(e):
        warmed = check_warmed(e, a.initializer, warmup)
        size = e.batch_size
        if len(paths) % size:raise ValueError(f'{len(paths)} sampled POVs do not fill microbatches of {size}')
        load = native_processor(e)
        groups = [[load(str(q)) for q in paths[i:i + size]] for i in range(0, len(paths), size)]
        stats = read_weights(e, groups, setting, spec['seed'], step)
        summary = pool(stats);failures = verdict(summary, bounds)
        result = dict(schema=SCHEMA, arm=a.arm, setting=a.setting, filter=setting, bounds=bounds, sample=spec,
                      amendmentSha256=a.amendment_sha256, preregSha256=registered['preregSha256'],
                      manifestSha256=sha256(manifest_path), registeredArmInitializerSha256=registered['initializerSha256'],
                      initializer=initializer, warmed=warmed,
                      excludedManifests=excluded_manifests, excludedPayloads=len(excluded),
                      battles=spec['battles'], microbatch=size, sequenceSlicing=[e.dataset.max_seq_len, e.dataset.padded_sampling],
                      sampledPOVs=[dict(file=r['file'], sha256=r['sha256']) for r in rows],
                      optimizerSteps=0, parametersUnchanged=True, rows=stats, summary=summary,
                      failures=failures, passed=not failures)
        temp = a.out.with_suffix('.tmp');temp.write_text(json.dumps(result, indent=1, allow_nan=False) + '\n');temp.replace(a.out)
        print(json.dumps(dict(event='weight_gate', arm=a.arm, setting=a.setting, passed=not failures, failures=failures, **summary)),
              flush=True)
        outcome.append(not failures)
        raise GateComplete
    MetamonAMAGOExperiment.learn = gate
    import generation_train
    sys.argv = ['generation_train', *trainer]
    try:generation_train.main()
    except GateComplete:return 0 if outcome == [True] else FAILED_VERDICT
    raise RuntimeError('The trainer finished without reaching the gate')


if __name__ == '__main__':
    sys.exit(main())
