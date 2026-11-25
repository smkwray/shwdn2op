"""Frozen actor-mixture targets and single-policy distillation; no collection or live access."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import sys
import time
from types import MethodType, SimpleNamespace


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, value):
    """Atomic publication; callers decide which mutable status may be replaced."""
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def bound(root, binding):
    p = root / binding['path']
    if sha(p) != binding['sha256']:
        raise ValueError('Bound input changed: ' + binding['path'])
    return p


def select_rows(manifest, panel, plan):
    d, seed = plan['data'], plan['seed']
    if manifest.get('complete') is not True or manifest.get('qualificationOnly') is not False:
        raise ValueError('Complete frozen training manifest required')
    if manifest['trajectories'] != len(manifest['kept']):
        raise ValueError('Manifest count mismatch')
    allowed = {r['family'] for r in panel['collection']}
    forbidden = {r['family'] for r in panel['progress']} | set(panel['excludedCertificationFamilies'])
    if allowed & forbidden:
        raise ValueError('Training panel overlap')
    order = lambda f: hashlib.sha256(f'{seed}:family:{f}'.encode()).hexdigest()
    held = set(sorted(allowed, key=order)[:d['validationFamilies']])
    if not held or held == allowed:
        raise ValueError('Two nonempty family partitions required')
    pools, excluded, seen = defaultdict(list), Counter(), set()
    for r in manifest['kept']:
        if not {r['family'], r['opponent_family']} <= allowed:
            raise ValueError('Unknown or reserved family in frozen training input')
        if Path(r['file']).name != r['file'] or r['sourcePile'] < 0:
            raise ValueError('Unsafe manifest path')
        if r['sourcePile'] not in d['sourcePiles']:
            excluded['other_source_pile'] += 1
            continue
        if r['invalid_actions'] != d['invalidActions']:
            excluded['invalid_actions'] += 1
            continue
        parts = {r['family'] in held, r['opponent_family'] in held}
        if len(parts) != 1:
            excluded['cross_split_battle'] += 1
            continue
        if r['sha256'] in seen:
            excluded['duplicate_payload'] += 1
            continue
        seen.add(r['sha256'])
        pools['validation' if True in parts else 'train'].append(r)
    selected = []
    for split, count in [('train', d['trainPOVs']), ('validation', d['validationPOVs'])]:
        rows = sorted(pools[split], key=lambda r: hashlib.sha256(f'{seed}:pov:{r["sha256"]}'.encode()).hexdigest())
        if len(rows) < count or count < 1:
            raise ValueError('Insufficient frozen POVs for ' + split)
        excluded[split + '_beyond_cap'] = len(rows) - count
        selected += [dict(r, split=split, id=len(selected) + i) for i, r in enumerate(rows[:count])]
    return dict(rows=selected, validationFamilies=sorted(held), excluded=dict(excluded))


def open_cache(path, identity):
    db = sqlite3.connect(path)
    db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS targets (id INTEGER PRIMARY KEY, digest TEXT NOT NULL, payload BLOB NOT NULL)')
    old = db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
    if old and old[0] != identity:
        db.close()
        raise ValueError('Target cache identity mismatch')
    if not old:
        db.execute("INSERT INTO metadata VALUES ('identity', ?)", (identity,))
        db.commit()
    return db


def save_target(db, index, sample):
    import torch
    stream = io.BytesIO()
    torch.save(sample, stream)
    blob = stream.getvalue()
    with db:
        db.execute('INSERT INTO targets VALUES (?, ?, ?)', (index, hashlib.sha256(blob).hexdigest(), blob))


def read_target(db, index):
    import torch
    row = db.execute('SELECT digest, payload FROM targets WHERE id=?', (index,)).fetchone()
    if row is None or hashlib.sha256(row[1]).hexdigest() != row[0]:
        raise ValueError('Missing or corrupt target row')
    return torch.load(io.BytesIO(row[1]), map_location='cpu', weights_only=True)


def load_plan(out, root):
    plan = json.loads((out / 'prereg.json').read_bytes())
    if sha(out / 'prereg.json') != (out / 'prereg.sha256').read_text().split()[0]:
        raise ValueError('Preregistration changed')
    seal = json.loads((out / 'execution-seal.json').read_bytes())
    if seal['preregSha256'] != sha(out / 'prereg.json'):
        raise ValueError('Execution seal/prereg mismatch')
    for b in seal['bindings']:
        bound(root, b)
    selection = json.loads(bound(root, seal['selection']).read_bytes())
    return plan, seal, selection['rows']


def runtime(root, plan):
    # Set the native source before any Metamon imports; never use a user history store.
    source = root / plan['inputs']['source']
    sys.path[:0] = [str(source), str(root / 'scripts/metamon_port'), str(root / 'scripts/uu_selfplay')]
    os.environ.update(TORCHDYNAMO_DISABLE='1', HF_HUB_OFFLINE='1', WANDB_MODE='disabled')
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(plan['seed'])
    random.seed(plan['seed'])
    return source


def backend(checkpoint, source, device):
    import torch
    from torch_backend import TorchBackend
    result = TorchBackend('torch-cuda-sdpa' if device == 'cuda' else 'torch-cpu', checkpoint, source, 0)
    torch.set_num_threads(1)
    return result


def load_sample(root, row, data, model, cap):
    """Native parsing without the dataset's directory scan or index writes."""
    from metamon.data.parsed_replay_dset import MetamonDataset
    from metamon.rl.metamon_to_amago import MetamonAMAGODataset
    from amago.loading import RLData_pad_collate
    path = root / data['manifest']['path']
    path = path.parent / f'pile-{row["sourcePile"]}/UUKakuna/metamon/gen9uu' / row['file']
    if sha(path) != row['sha256']:
        raise ValueError('Frozen replay payload drift')
    ds = MetamonDataset.__new__(MetamonDataset)
    ds.observation_space, ds.action_space, ds.reward_function = model.observation_space, model.action_space, model.reward_function
    ds.max_seq_len = None
    ds._tar_files = {}
    sample = MetamonAMAGODataset(ds, dset_name='distillation')._process_data(ds.load_filename(str(path)))
    batch = RLData_pad_collate([sample])
    n = min(cap, len(sample.actions))
    if n < 1:
        raise ValueError('Empty replay prefix')
    return {'obs': {k: v[:, :n].clone() for k, v in batch.obs.items()},
            'rl2s': batch.rl2s[:, :n].clone(), 'time_idxs': batch.time_idxs[:, :n].clone(),
            'decisions': n, 'outsidePrefix': len(sample.actions) - n,
            'missingActions': int(batch.obs['missing_action_mask'][:, :n].sum()),
            'family': row['family'], 'split': row['split'], 'payloadSha256': row['sha256']}


def recurrent(components, sample, device):
    import torch
    from actor_ensemble import component_probabilities, mixture
    owner = SimpleNamespace(actor_ensemble=components)
    result = []
    for t in range(sample['decisions']):
        obs = {k: v[:, t:t + 1].to(device) for k, v in sample['obs'].items()}
        probs = component_probabilities(owner, obs, sample['rl2s'][:, t:t + 1].to(device),
                                        sample['time_idxs'][:, t:t + 1].to(device))
        result.append(mixture(probs)[0, 0, -1].cpu())
    return torch.stack(result)


def install_training_attention(policy):
    """Reuse qualified window SDPA for sequence gradients; retain cached runtime forwards."""
    from amago.nets.transformer import SlidingWindowFlexAttention
    from torch.nn.attention import SDPBackend
    from training_attention import WindowSDPA
    count = 0
    for module in policy.modules():
        if isinstance(module, SlidingWindowFlexAttention):
            cached = module.forward
            def forward(self, qkv, key_cache=None, val_cache=None, cache_seqlens=None, cached=cached):
                if key_cache is not None:
                    return cached(qkv, key_cache, val_cache, cache_seqlens)
                return WindowSDPA.forward(self, qkv)
            module.window_size, module.backend = 96, SDPBackend.MATH
            module.forward = MethodType(forward, module)
            count += 1
    if not count:
        raise ValueError('Missing window attention modules')
    policy.eval()
    for name, parameter in policy.named_parameters():
        parameter.requires_grad_(name.startswith(('tstep_encoder.', 'traj_encoder.', 'actor.')))


def collate(samples, device):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    def pad(values):
        return pad_sequence(values, batch_first=True).to(device)
    obs = {k: pad([s['obs'][k][0] for s in samples]) for k in samples[0]['obs']}
    times = pad([s['time_idxs'][0] for s in samples])
    rl2s = pad([s['rl2s'][0] for s in samples])
    valid = torch.arange(times.shape[1], device=device)[None, :] < torch.tensor([s['decisions'] for s in samples], device=device)[:, None]
    teacher = pad([s['target'] for s in samples])
    return obs, rl2s, times, teacher, valid


def full_forward(policy, inputs):
    obs, rl2s, times = inputs[:3]
    embedding, _ = policy.get_state_embedding(obs=obs, rl2s=rl2s, time_idxs=times)
    dist = policy.actor(embedding, straight_from_obs={k: obs[k] for k in policy.pass_obs_keys_to_actor})
    return dist.probs[..., -1, :].float()


def soft_loss(probabilities, teacher, valid):
    """Full action distributions, including the native clipped illegal probability mass."""
    import torch
    p, q = probabilities[valid], teacher[valid]
    if p.shape != q.shape or p.ndim != 2 or p.shape[-1] != 13 or not len(p):
        raise ValueError('Nonempty matched 13-way distributions required')
    for x in (p, q):
        if not bool(torch.isfinite(x).all()) or bool((x < 0).any()) or not bool(torch.allclose(x.sum(-1), torch.ones_like(x[:, 0]), atol=2e-6, rtol=0)):
            raise ValueError('Invalid normalized probabilities')
    nll = -(q * p.clamp_min(1e-12).log()).sum(-1)
    kl = nll + (q * q.clamp_min(1e-12).log()).sum(-1)
    return kl, nll


def qualify(out, components, sample, source, members, tolerance):
    import torch
    reference = [backend(Path(m['path']), source, 'cpu') for m in members]
    expected = recurrent(reference, sample, 'cpu')
    error = float((expected - sample['target']).abs().max())
    for c in reference:
        c.close()
    install_training_attention(components[0].policy)
    inputs = collate([sample], components[0].device)
    with torch.no_grad():
        full = full_forward(components[0].policy, inputs)[0]
    seq = recurrent(components[:1], sample, components[0].device)
    sequence_error = float((full.cpu() - seq).abs().max())
    components[0].policy.zero_grad(set_to_none=True)
    kl, _ = soft_loss(full_forward(components[0].policy, inputs), inputs[3], inputs[4])
    kl.mean().backward()
    gradients = [p.grad for p in components[0].policy.parameters() if p.requires_grad]
    gradient_ok = all(g is not None and bool(torch.isfinite(g).all()) for g in gradients)
    gradient_nonzero = any(g is not None and bool((g != 0).any()) for g in gradients)
    components[0].policy.zero_grad(set_to_none=True)
    return {'cpuGpuMaxAbs': error, 'sequenceRecurrentMaxAbs': sequence_error,
            'gradientFinite': gradient_ok, 'gradientNonzero': gradient_nonzero,
            'decisions': sample['decisions'], 'pass': max(error, sequence_error) <= tolerance and gradient_ok and gradient_nonzero}


def targets(out, root):
    plan, seal, rows = load_plan(out, root)
    source = runtime(root, plan)
    teacher = json.loads(bound(root, plan['teacher']).read_bytes())
    members = teacher['members']
    for m in members:
        if sha(m['path']) != m['sha256']:
            raise ValueError('Teacher weight drift')
    db = open_cache(out / 'targets.sqlite', sha(out / 'execution-seal.json'))
    if (out / 'targets-complete.json').exists():
        raise FileExistsError('Targets already sealed')
    components = [backend(Path(m['path']), source, 'cuda') for m in members]
    started, initial = time.time(), db.execute('SELECT count(*) FROM targets').fetchone()[0]
    for row in rows:
        if db.execute('SELECT 1 FROM targets WHERE id=?', (row['id'],)).fetchone():
            read_target(db, row['id'])
            continue
        sample = load_sample(root, row, plan['data'], components[0].model, plan['data']['context']['maxDecisions'])
        sample['target'] = recurrent(components, sample, 'cuda')
        if row['id'] < 2:
            proof = qualify(out, components, sample, source, members, 2e-5)
            dump(out / f'parity-{row["id"]}.json', proof)
            if not proof['pass']:
                raise ValueError('CPU/GPU or sequence/runtime parity failed')
        save_target(db, row['id'], sample)
        done = db.execute('SELECT count(*) FROM targets').fetchone()[0]
        if done % 8 == 0 or done == len(rows):
            elapsed = time.time() - started
            dump(out / 'target-status.json', {'status': 'RUNNING', 'completed': done, 'planned': len(rows),
                 'secondsThisLaunch': elapsed, 'etaSeconds': elapsed / max(1, done - initial) * (len(rows) - done)})
            print(json.dumps({'event': 'targets', 'completed': done, 'planned': len(rows)}), flush=True)
    counts = Counter()
    for row in rows:
        s = read_target(db, row['id'])
        for k in ('decisions', 'outsidePrefix', 'missingActions'):
            counts[k] += s[k]
    db.close()
    dump(out / 'targets-complete.json', {'rows': len(rows), 'counts': dict(counts),
         'sha256': sha(out / 'targets.sqlite'), 'executionSealSha256': sha(out / 'execution-seal.json')})


def validate(policy, db, rows, device):
    import torch
    sums, families = Counter(), defaultdict(list)
    with torch.no_grad():
        for row in rows:
            s = read_target(db, row['id'])
            inputs = collate([s], device)
            kl, nll = soft_loss(full_forward(policy, inputs), inputs[3], inputs[4])
            families[row['family']].append((float(kl.sum()), len(kl)))
            sums.update({'kl': float(kl.sum()), 'nll': float(nll.sum()), 'decisions': len(kl)})
    family_kl = {f: sum(x for x, n in values) / sum(n for x, n in values) for f, values in families.items()}
    if not family_kl or not all(math.isfinite(x) for x in family_kl.values()):
        raise ValueError('Missing finite validation families')
    return {'kl': sums['kl'] / sums['decisions'], 'nll': sums['nll'] / sums['decisions'],
            'familyMeanKL': sum(family_kl.values()) / len(family_kl), 'familyKL': family_kl,
            'decisions': sums['decisions'], 'povs': len(rows)}


def choose_checkpoint(results, updates):
    if sorted(results) != updates or any(not math.isfinite(results[k]['familyMeanKL']) for k in updates):
        raise ValueError('All preregistered checkpoint validations required')
    return min(updates, key=lambda k: (results[k]['familyMeanKL'], k))


def train(out, root):
    import torch
    plan, seal, rows = load_plan(out, root)
    source = runtime(root, plan)
    complete = json.loads((out / 'targets-complete.json').read_bytes())
    if complete['sha256'] != sha(out / 'targets.sqlite') or complete['executionSealSha256'] != sha(out / 'execution-seal.json'):
        raise ValueError('Target completion seal mismatch')
    db = open_cache(out / 'targets.sqlite', sha(out / 'execution-seal.json'))
    teacher = json.loads(bound(root, plan['teacher']).read_bytes())
    member = teacher['members'][plan['initial']['member']]
    if sha(member['path']) != member['sha256']:
        raise ValueError('Initialization checkpoint drift')
    c = backend(Path(member['path']), source, 'cuda')
    install_training_attention(c.policy)
    cfg = plan['optimizer']
    params = [p for p in c.policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg['learningRate'], betas=tuple(cfg['betas']), eps=cfg['epsilon'], weight_decay=cfg['weightDecay'])
    train_rows, val_rows = ([r for r in rows if r['split'] == split] for split in ('train', 'validation'))
    rng = random.Random(plan['seed'])
    start, results = 0, {}
    checkpoints = out / 'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    saved = sorted(checkpoints.glob('step-*.ready.json'))
    if saved:
        ready = json.loads(saved[-1].read_bytes())
        path = checkpoints / ready['resume']
        if sha(path) != ready['resumeSha256']:
            raise ValueError('Resume checkpoint hash mismatch')
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state['seal'] != sha(out / 'execution-seal.json'):
            raise ValueError('Training resume identity changed')
        c.policy.load_state_dict(state['policy'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        rng.setstate(state['pythonRng'])
        torch.set_rng_state(state['torchRng'])
        torch.cuda.set_rng_state_all(state['cudaRng'])
        start, results = state['step'], state['validation']
    elif not (out / 'initial-validation.json').exists():
        dump(out / 'initial-validation.json', validate(c.policy, db, val_rows, c.device))
    for step in range(start + 1, cfg['updates'] + 1):
        optimizer.zero_grad(set_to_none=True)
        lr = cfg['learningRate'] * min(1., step / cfg['warmupUpdates'])
        for group in optimizer.param_groups:
            group['lr'] = lr
        total = 0.
        for _ in range(cfg['accumulation']):
            samples = [read_target(db, rng.choice(train_rows)['id']) for _ in range(cfg['batchPOVs'])]
            inputs = collate(samples, c.device)
            kl, _ = soft_loss(full_forward(c.policy, inputs), inputs[3], inputs[4])
            loss = kl.mean() / cfg['accumulation']
            loss.backward()
            total += float(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(params, cfg['clipNorm'], error_if_nonfinite=True)
        optimizer.step()
        if step % 8 == 0:
            dump(out / 'training-status.json', {'status': 'RUNNING', 'update': step, 'planned': cfg['updates'],
                 'kl': total, 'gradNorm': float(norm), 'lr': lr})
            print(json.dumps({'event': 'update', 'step': step, 'kl': total}), flush=True)
        if step in plan['checkpoints']['updates']:
            results[step] = validate(c.policy, db, val_rows, c.device)
            prefix = checkpoints / f'step-{step:04d}'
            weights = prefix.with_suffix('.pt')
            resume = prefix.with_suffix('.resume.pt')
            if prefix.with_suffix('.ready.json').exists():
                raise FileExistsError('Completed checkpoint cannot be overwritten')
            state = {'policy': c.policy.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step,
                     'pythonRng': rng.getstate(), 'torchRng': torch.get_rng_state(), 'cudaRng': torch.cuda.get_rng_state_all(),
                     'seal': sha(out / 'execution-seal.json'), 'validation': results}
            for path, value in ((weights, c.policy.state_dict()), (resume, state)):
                temp = path.with_suffix(path.suffix + '.tmp')
                torch.save(value, temp)
                temp.replace(path)
            dump(prefix.with_suffix('.ready.json'), {'step': step, 'weights': weights.name, 'weightsSha256': sha(weights),
                 'resume': resume.name, 'resumeSha256': sha(resume), 'validation': results[step]})
    chosen = choose_checkpoint(results, plan['checkpoints']['updates'])
    ready = json.loads((checkpoints / f'step-{chosen:04d}.ready.json').read_bytes())
    exported = export_student(out, root, c, db, rows, source, chosen, checkpoints / ready['weights'])
    dump(out / 'selected.json', {'step': chosen, 'checkpoint': str(exported),
         'sha256': sha(exported), 'validation': results, 'rule': plan['checkpoints']['selection'],
         'preregSha256': sha(out / 'prereg.json')})
    db.close()



def export_student(out, root, component, db, rows, source, step, raw_path):
    """A plain Kakuna has no EMA shadow: export its directly optimized main actor."""
    import torch
    from export_candidate import BASE_SHA, check_format
    cfg = json.loads((out / 'job-config.json').read_bytes())
    settings = json.loads(Path(cfg['settings']).read_bytes())
    base_path = Path(settings['e34']['path'])
    if sha(base_path) != BASE_SHA:
        raise ValueError('Base checkpoint changed')
    base = torch.load(base_path, map_location='cpu', weights_only=True, mmap=True)
    state = torch.load(raw_path, map_location='cpu', weights_only=True, mmap=True)
    check_format(state, base)
    if any(not bool(torch.isfinite(v).all()) for v in state.values()):
        raise ValueError('Nonfinite student weights')
    component.policy.load_state_dict(state, strict=True)
    path = out / 'export/ckpts/policy_weights' / f'policy_epoch_{step}.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError('Never replace an export')
    torch.save({k: v.detach().cpu() for k, v in state.items()}, path)
    reloaded = backend(path, source, 'cpu')
    maximum = 0.
    for row in rows[:2]:
        sample = read_target(db, row['id'])
        before = recurrent([component], sample, component.device)
        after = recurrent([reloaded], sample, 'cpu')
        maximum = max(maximum, float((before - after).abs().max()))
    proof = {'maxAbs': maximum, 'tolerance': 2e-5, 'pass': maximum <= 2e-5}
    dump(out / 'export-parity.json', proof)
    if not proof['pass']:
        raise ValueError('Student export/runtime parity failed')
    reloaded.close()
    dump(Path(str(path) + '.receipt.json'), {'source': str(raw_path), 'source_sha256': sha(raw_path),
         'epoch': step, 'output': str(path), 'output_sha256': sha(path), 'base_sha256': BASE_SHA,
         'output_tensors': len(state), 'key_shape_dtype_check': True, 'training_eligible': True,
         'load': 'Plain Kakuna MultiTaskAgent: strict 642-key direct main policy; no EMA or promotion mapping',
         'nativeInferenceParity': proof, 'producer_sha256': sha(__file__),
         'executionSealSha256': sha(out / 'execution-seal.json')})
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['targets', 'train'])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--root', type=Path, default=Path.cwd())
    a = p.parse_args()
    globals()[a.stage](a.out.resolve(), a.root.resolve())


if __name__ == '__main__':
    main()
