"""Registered production monitor for generation_train.py.

Fixed-e34 KL, entropy, action NLL and actual training-weight ESS/clipped
fraction on the update's own microbatch, plus fixed train/reserve NLL with
battle-clustered intervals. Each scalar row also logs the advantage weights
that two bound frozen critics (an n-step 1 and an n-step 32 checkpoint) assign
to that same microbatch, through a copy of the trainer's own filter: count,
mean, std, quantiles, max/mean, clipped shares and Kish ESS per critic. These
are diagnostics only; they never enter the loss. Every statistic uses the deployed (last) gamma and
the trainer's valid-decision mask. The monitor owns a separate frozen e34
reference copy, never the agent's base branch, and restores CPU/CUDA/NumPy/
Python RNG plus every module training flag after each evaluation. Missing,
malformed or nonfinite values raise; nothing is zero-filled or defaulted.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time
import types
from statistics import NormalDist

import numpy as np
import torch

CONFIG_SCHEMA = 'uu-generation-monitor@2'
POPULATION_SCHEMA = 'uu-generation-monitor-population@1'
CONFIG_KEYS = {'schema', 'referenceCheckpoint', 'referenceCheckpointSha256', 'deployedGammaIndex',
               'deployedGamma', 'scalarEveryUpdates', 'scalarExtraUpdates', 'fixedNLLUpdates',
               'finalUpdate', 'criticWarmupUpdates', 'nativeLogIntervalMicrobatches',
               'intervalLevel', 'populations', 'criticWeightDiagnostics'}
POPULATION_KEYS = {'manifest', 'manifestSha256', 'povs', 'battles', 'povsPerBattle'}
SCALAR_FIELDS = ('decisions', 'entropy', 'fixedE34KL', 'actionNLL')
WEIGHT_FIELDS = ('weightESS', 'clippedWeightFraction')
FIXED_FIELDS = ('povs', 'battles', 'decisions', 'nll', 'standardError', 'ci')
# Frozen critics whose advantage weights are logged beside the trainer's; label -> required n-step.
CRITIC_LABELS = {'nStep1': 1, 'nStep32': 32}
CRITIC_KEYS = {'checkpoint', 'checkpointSha256', 'nStep'}
CRITIC_MODULES = ('tstep_encoder', 'traj_encoder', 'actor', 'critics')
QUANTILES = (.01, .05, .1, .25, .5, .75, .9, .95, .99)
WEIGHT_STAT_FIELDS = ('decisions', 'excludedPositions', 'mean', 'std', 'max', 'maxOverMean', 'clippedHighFraction', 'clippedLowFraction',
                      'clippedFraction', 'sumWeights', 'sumSquaredWeights', 'kishESS', 'essFraction')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'Monitor config {name} must be an integer >= {minimum}')
    return value


def _updates(values, name, final):
    if (not isinstance(values, list) or any(type(v) is not int for v in values)
            or values != sorted(set(values)) or any(v < 0 or v > final for v in values)):
        raise ValueError(f'Monitor config {name} must be sorted unique updates within 0..final')
    return values


def load_config(path):
    """Validate the registered monitor config; every key is required, none is extra."""
    raw = Path(path).read_bytes();config = json.loads(raw)
    if not isinstance(config, dict) or set(config) != CONFIG_KEYS:
        missing = sorted(CONFIG_KEYS - set(config or {}));extra = sorted(set(config or {}) - CONFIG_KEYS)
        raise ValueError(f'Monitor config keys differ: missing={missing} extra={extra}')
    if config['schema'] != CONFIG_SCHEMA:raise ValueError('Monitor config schema differs')
    final = _integer(config['finalUpdate'], 'finalUpdate', 1)
    _integer(config['scalarEveryUpdates'], 'scalarEveryUpdates', 1)
    _integer(config['criticWarmupUpdates'], 'criticWarmupUpdates')
    _integer(config['nativeLogIntervalMicrobatches'], 'nativeLogIntervalMicrobatches', 1)
    _updates(config['scalarExtraUpdates'], 'scalarExtraUpdates', final)
    _updates(config['fixedNLLUpdates'], 'fixedNLLUpdates', final)
    if config['deployedGammaIndex'] != -1:raise ValueError('Deployed gamma is the native last gamma index')
    if type(config['deployedGamma']) is not float or not 0 < config['deployedGamma'] <= 1:
        raise ValueError('Monitor config deployedGamma must be a float in (0, 1]')
    level = config['intervalLevel']
    if type(level) is not float or not 0 < level < 1:raise ValueError('Monitor intervalLevel must be in (0, 1)')
    if not isinstance(config['referenceCheckpoint'], str) or not isinstance(config['referenceCheckpointSha256'], str):
        raise ValueError('Monitor reference checkpoint path and SHA256 required')
    populations = config['populations']
    if not isinstance(populations, dict) or set(populations) != {'train', 'reserve'}:
        raise ValueError('Monitor populations must be exactly train and reserve')
    for name, population in populations.items():
        if not isinstance(population, dict) or set(population) != POPULATION_KEYS:
            raise ValueError(f'Monitor population {name} keys differ')
        for key in ('povs', 'battles', 'povsPerBattle'):_integer(population[key], f'{name}.{key}', 1)
        if population['povs'] != population['battles'] * population['povsPerBattle']:
            raise ValueError(f'Monitor population {name} POV count differs from battles x POVs per battle')
        if population['battles'] < 2:raise ValueError(f'Monitor population {name} needs at least two battle clusters')
    critics = config['criticWeightDiagnostics']
    if not isinstance(critics, dict) or set(critics) != set(CRITIC_LABELS):
        raise ValueError(f'Monitor criticWeightDiagnostics must be exactly {sorted(CRITIC_LABELS)}')
    for label, critic in critics.items():
        if not isinstance(critic, dict) or set(critic) != CRITIC_KEYS:raise ValueError(f'Monitor critic {label} keys differ')
        if critic['nStep'] != CRITIC_LABELS[label]:raise ValueError(f'Monitor critic {label} must bind an n-step {CRITIC_LABELS[label]} checkpoint')
        if not isinstance(critic['checkpoint'], str) or not isinstance(critic['checkpointSha256'], str):
            raise ValueError(f'Monitor critic {label} checkpoint path and SHA256 required')
    if len({c['checkpointSha256'] for c in critics.values()}) != len(critics):
        raise ValueError('Monitor n-step 1 and n-step 32 critics must be different checkpoints')
    return config, hashlib.sha256(raw).hexdigest()


def scalar_updates(config):
    """Every scalarEveryUpdates updates, the declared boundaries, and final."""
    final = config['finalUpdate']
    points = set(range(0, final + 1, config['scalarEveryUpdates']))
    return sorted(points | set(config['scalarExtraUpdates']) | {0, final})


def fixed_updates(config):
    return sorted(set(config['fixedNLLUpdates']) | {0, config['finalUpdate']})


def summarize(p, q, choices, mask, weights=None, bounds=(1e-7, 100.)):
    """Per-decision KL, NLL and advantage-weight statistics over the valid decisions of one batch."""
    if p.shape != q.shape or mask.shape != p.shape[:-1] or choices.shape != mask.shape:
        raise ValueError('Probability/mask/action shape mismatch')
    p, q, choices = p[mask].double(), q[mask].double(), choices[mask]
    if not p.numel() or not torch.isfinite(p).all() or not torch.isfinite(q).all():
        raise ValueError('Empty/nonfinite probability sample')
    if (p < 0).any() or (q < 0).any() or not all(torch.allclose(x.sum(-1), torch.ones_like(x[:, 0]), atol=1e-6, rtol=0) for x in (p, q)):
        raise ValueError('Invalid probability distribution')
    entropy = -torch.special.xlogy(p, p).sum(-1)
    kl = (torch.special.xlogy(p, p) - torch.special.xlogy(p, q)).sum(-1)
    nll = -p.gather(-1, choices.unsqueeze(-1)).log().squeeze(-1)
    if not all(torch.isfinite(x).all() for x in (entropy, kl, nll)):
        raise ValueError('Unsupported/nonfinite policy statistic')
    row = dict(decisions=len(p), entropy=float(entropy.mean()), fixedE34KL=float(kl.mean()), actionNLL=float(nll.mean()))
    if weights is not None:
        w = weights[mask].double()
        if w.shape != mask[mask].shape or not torch.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
            raise ValueError('Invalid/empty advantage weights')
        row.update(weightESS=float(w.sum().square() / w.square().sum()),
                   clippedWeightFraction=float(((w <= bounds[0]) | (w >= bounds[1])).double().mean()))
    return row


def weight_stats(weights, mask, bounds):
    """Advantage-weight distribution over valid decisions only (mask True); padding and missing actions excluded."""
    if weights.shape != mask.shape or mask.dtype != torch.bool:raise ValueError('Weight/mask shape mismatch')
    w = weights[mask].double()
    if not w.numel() or not torch.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError('Invalid/empty advantage weights')
    n, total, squares = w.numel(), w.sum(), w.square().sum()
    mean, ess = total / n, total.square() / squares
    high, low = (w >= bounds[1]).double().mean(), (w <= bounds[0]).double().mean()
    levels = torch.quantile(w, torch.tensor(QUANTILES, dtype=w.dtype, device=w.device))
    row = dict(decisions=n, excludedPositions=mask.numel() - n, mean=float(mean), std=float(w.std(unbiased=False)), max=float(w.max()),
               maxOverMean=float(w.max() / mean), clippedHighFraction=float(high), clippedLowFraction=float(low),
               clippedFraction=float(((w >= bounds[1]) | (w <= bounds[0])).double().mean()),
               sumWeights=float(total), sumSquaredWeights=float(squares), kishESS=float(ess), essFraction=float(ess / n),
               quantiles={f'p{round(q * 100):02d}': float(v) for q, v in zip(QUANTILES, levels)})
    check_row(row, WEIGHT_STAT_FIELDS);check_row(row['quantiles'], tuple(row['quantiles']))
    return row


def cluster_interval(clusters, level):
    """Decision-weighted mean NLL with a battle-clustered ratio-estimator interval."""
    if len(clusters) < 2:raise ValueError('Clustered interval needs at least two battles')
    sums = np.array([c[0] for c in clusters], dtype=np.float64);counts = np.array([c[1] for c in clusters], dtype=np.float64)
    if not np.isfinite(sums).all() or (counts <= 0).any():raise ValueError('Nonfinite or empty battle cluster')
    total = counts.sum();mean = sums.sum() / total;k = len(clusters)
    se = math.sqrt(k / (k - 1) * float(np.square(sums - mean * counts).sum())) / total
    z = NormalDist().inv_cdf(.5 + level / 2)
    row = dict(nll=float(mean), standardError=se, ci=[float(mean - z * se), float(mean + z * se)])
    if not all(math.isfinite(v) for v in (row['nll'], se, *row['ci'])):raise ValueError('Nonfinite clustered interval')
    return row


def check_row(row, fields):
    """Loud failure on any missing or nonfinite monitor field."""
    for field in fields:
        if field not in row or row[field] is None:raise ValueError(f'Missing monitor field: {field}')
        values = row[field] if isinstance(row[field], list) else [row[field]]
        if not values or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            raise ValueError(f'Nonfinite monitor field: {field}')
    return row


class Preserved:
    """Restore CPU/CUDA/NumPy/Python RNG and module flags; verify nothing leaked."""
    def __init__(self, modules, device):
        self.modules, self.device = modules, device

    def __enter__(self):
        d = self.device
        self.devices = [d.index if d.index is not None else torch.cuda.current_device()] if d.type == 'cuda' else []
        self.flags = [(m, m.training) for m in self.modules]
        self.cpu = torch.get_rng_state().clone()
        self.cuda = {i: torch.cuda.get_rng_state(i).clone() for i in self.devices}
        self.numpy = np.random.get_state();self.python = random.getstate()
        self.fork = torch.random.fork_rng(devices=self.devices);self.fork.__enter__()
        return self

    def __exit__(self, *error):
        self.fork.__exit__(*error)
        for module, flag in self.flags:module.training = flag
        np.random.set_state(self.numpy);random.setstate(self.python)
        if error[0] is None:
            if not torch.equal(self.cpu, torch.get_rng_state()):raise RuntimeError('Monitor changed CPU RNG')
            if any(not torch.equal(s, torch.cuda.get_rng_state(i)) for i, s in self.cuda.items()):
                raise RuntimeError('Monitor changed CUDA RNG')
            if any(m.training != f for m, f in self.flags):raise RuntimeError('Monitor changed module flags')
        return False


def load_population(path, expected, root=None):
    """A frozen whole-battle POV manifest; every file hash is checked at load."""
    if sha256(path) != expected['manifestSha256']:raise ValueError('Monitor population manifest changed')
    manifest = json.loads(Path(path).read_bytes())
    if manifest.get('schema') != POPULATION_SCHEMA or not isinstance(manifest.get('povs'), list):
        raise ValueError('Monitor population manifest schema differs')
    rows = manifest['povs'];battles = {}
    for row in rows:
        if set(row) != {'path', 'sha256', 'battleId'} or not all(isinstance(row[k], str) and row[k] for k in row):
            raise ValueError('Monitor population row requires exactly path, sha256 and battleId')
        battles.setdefault(row['battleId'], []).append(row)
    if len({r['path'] for r in rows}) != len(rows):raise ValueError('Duplicate monitor population path')
    if (len(rows) != expected['povs'] or len(battles) != expected['battles']
            or any(len(v) != expected['povsPerBattle'] for v in battles.values())):
        raise ValueError('Monitor population membership differs from registration')
    for row in rows:
        if sha256(row['path']) != row['sha256']:raise ValueError('Monitor population file changed: ' + row['path'])
    return rows


def native_datasets(experiment):
    """Every native Metamon dataset the trainer samples from (amago MixtureOfDatasets members included)."""
    found = [];pending = [experiment.dataset]
    while pending:
        d = pending.pop()
        if hasattr(d, 'parsed_replay_dset') and hasattr(d, '_process_data'):found.append(d)
        pending.extend(getattr(d, 'all_datasets', None) or [])
    if not found:raise ValueError('Native Metamon training dataset required')
    return found


def native_processor(experiment):
    """The training dataset's own native processor (same reward, spaces, no slicing)."""
    found = native_datasets(experiment)
    rewards = {type(d.parsed_replay_dset.reward_function).__name__ for d in found}
    if len(rewards) != 1:raise ValueError('Training datasets disagree on reward function')
    processor = found[0]
    if processor.parsed_replay_dset.max_seq_len is not None:raise ValueError('Fixed populations need whole battles')
    return lambda path: processor._process_data(processor.parsed_replay_dset.load_filename(path))


class ProductionMonitor:
    def __init__(self, experiment, config, config_sha, out, critic_warmup_updates, load=None):
        e = self.e = experiment;p = e.policy;self.config, self.configSha256 = config, config_sha
        self.out = Path(out);self.scalar = set(scalar_updates(config));self.fixed = set(fixed_updates(config))
        if config['criticWarmupUpdates'] != critic_warmup_updates:raise ValueError('Monitor critic warmup differs from trainer')
        if e.log_interval != config['nativeLogIntervalMicrobatches']:raise ValueError('Native log interval differs from monitor registration')
        updates = e.epochs * e.train_batches_per_epoch
        if updates % e.batches_per_update or updates // e.batches_per_update != config['finalUpdate']:
            raise ValueError('Registered final update differs from the trainer schedule')
        if p.gammas[-1].item() != torch.tensor(config['deployedGamma'], dtype=p.gammas.dtype).item():
            raise ValueError('Deployed gamma differs from the policy')
        if getattr(p, 'bc_coeff', None) != 0 or getattr(p, 'use_is_correction', None) is not False:
            raise ValueError('Monitored production recipe requires disabled BC and IS branches')
        if sha256(config['referenceCheckpoint']) != config['referenceCheckpointSha256']:
            raise ValueError('Monitor reference checkpoint changed')
        self.reference = self._frozen(config['referenceCheckpoint'], ('tstep_encoder', 'traj_encoder', 'actor'))
        self.referenceTensors = sum(len(m.state_dict()) for m in self.reference.values())
        if getattr(p.fbc_filter_func, 'seq_enabled', None) is not False:
            raise ValueError('Critic weight diagnostics require the native filter without sequence weighting')
        self.critics = {}
        for label, critic in config['criticWeightDiagnostics'].items():
            if sha256(critic['checkpoint']) != critic['checkpointSha256']:raise ValueError(f'Monitor critic {label} checkpoint changed')
            self.critics[label] = self._frozen(critic['checkpoint'], CRITIC_MODULES)
        load = load or native_processor(e);self.populations = {}
        with Preserved([], torch.device('cpu')):
            for name, expected in config['populations'].items():
                rows = load_population(expected['manifest'], expected)
                self.populations[name] = [(row, load(row['path'])) for row in rows]
        self.weights, self.started, self.first, self.auxiliary, self.skipped, self.decisions = None, None, True, 0, 0, {}
        if not hasattr(p.fbc_filter_func, 'clip_weights_low') or isinstance(p.fbc_filter_func, types.FunctionType):
            raise ValueError('Monitored recipe requires a native advantage-filter instance')
        cls = type(p.fbc_filter_func);original = cls.__call__;self._filter = (cls, original)
        def capture(instance, advantage):
            result = original(instance, advantage)
            if instance is p.fbc_filter_func:self.weights = result.detach().clone()
            return result
        cls.__call__ = capture
        self.calls = [0, 0]
        def counter(i):
            def count(*unused):self.calls[i] += 1
            return count
        self.hooks = [p._base_tstep_encoder.register_forward_hook(counter(0)), p._bc_actor.register_forward_hook(counter(1))]
        self.write(dict(kind='install', configSha256=config_sha, referenceTensors=self.referenceTensors,
                        criticTensors={k: sum(len(m.state_dict()) for m in v.values()) for k, v in self.critics.items()},
                        populations={k: len(v) for k, v in self.populations.items()}))

    def _frozen(self, path, names):
        """Strict, frozen eval-mode copies of the named policy modules from one checkpoint."""
        p = self.e.policy;state = torch.load(path, map_location='cpu', weights_only=True);frozen = {}
        with Preserved([], torch.device('cpu')):
            for name in names:
                module = copy.deepcopy(getattr(p, name)).requires_grad_(False)
                keys = {k[len(name) + 1:]: v for k, v in state.items() if k.startswith(name + '.')}
                module.load_state_dict(keys, strict=True);module.eval();frozen[name] = module
        return frozen

    def write(self, row):
        with self.out.open('a') as stream:stream.write(json.dumps(row, allow_nan=False) + '\n')

    def device(self):
        return self.e.accelerator.device

    def _primary(self):
        p = self.e.policy
        return p.tstep_encoder, p.traj_encoder, p.actor

    def _modules(self):
        frozen = [*self.reference.values(), *(m for c in self.critics.values() for m in c.values())]
        return [*self.e.policy.modules(), *(m for r in frozen for m in r.modules())]

    def _probs(self, modules, batch):
        tstep, trajectory, actor = modules
        embedded = tstep(obs=batch.obs, rl2s=batch.rl2s)
        states, _ = trajectory(seq=embedded, time_idxs=batch.time_idxs, hidden_state=None)
        obs = {k: batch.obs[k] for k in self.e.policy.pass_obs_keys_to_actor}
        return actor(states, straight_from_obs=obs).probs[:, :-1].detach()

    def _reference(self):
        device = self.device()
        for module in self.reference.values():module.to(device)
        return self.reference['tstep_encoder'], self.reference['traj_encoder'], self.reference['actor']

    def _critic_weights(self, label, batch):
        """The trainer's advantage-weight computation (MultiTaskAgent.forward) with one frozen critic's own
        encoder, actor and critics: A = mean_C Q(s, a_data) - mean_{K_a, C} Q(s, a~pi) (or the exact sum_a pi(a|s) mean_C Q(s, a)
        when the trainer's exact_value_baseline is set), over the full sequence,
        through a fresh copy of the trainer's filter (the live instance is never called), last timestep dropped."""
        from einops import repeat
        from amago.agent import DiscreteLikeContinuous
        p = self.e.policy;m = self.critics[label];device = self.device()
        for module in m.values():module.to(device)
        embedded = m['tstep_encoder'](obs=batch.obs, rl2s=batch.rl2s)
        states, _ = m['traj_encoder'](seq=embedded, time_idxs=batch.time_idxs, hidden_state=None)
        dist = m['actor'](states, straight_from_obs={k: batch.obs[k] for k in p.pass_obs_keys_to_actor})
        if p.discrete:dist = DiscreteLikeContinuous(dist)
        a = batch.actions.clamp(0, 1.) if p.discrete else batch.actions.clamp(-1., 1.)
        a = repeat(torch.nn.functional.pad(a, (0, 0, 0, 1), 'replicate'), f'b l a -> b l {len(p.gammas)} a')
        a = m['actor'].policy_dist.action_from_buffer(a)
        q = m['critics'].bin_dist_to_raw_vals(m['critics'](states, a.unsqueeze(0))).squeeze(0)
        draws = dist.sample((p.num_actions_for_value_in_actor_loss,))
        if getattr(p, 'exact_value_baseline', False):  # the trainer's exact value; the draw keeps the RNG aligned
            probs = dist.probs;D = probs.shape[-1];B, L, G = probs.shape[:3]
            eye = torch.eye(D, device=probs.device, dtype=draws.dtype).reshape(D, 1, 1, 1, D).expand(D, B, L, G, D)
            q_all = m['critics'].bin_dist_to_raw_vals(m['critics'](states, eye))
            value = (probs.permute(3, 0, 1, 2).unsqueeze(-1).to(q_all.dtype) * q_all.mean(3)).sum(0)
        else:
            value = m['critics'].bin_dist_to_raw_vals(m['critics'](states, draws)).mean((0, 3))
        advantage = q.mean(2) - value
        if advantage.shape != (*a.shape[:3], 1):raise ValueError(f'Critic {label} advantage shape differs: {tuple(advantage.shape)}')
        filt = copy.deepcopy(p.fbc_filter_func);filt.set_mask(None);filt.set_delta_log(None)
        return filt(advantage)[:, :-1, ...].float()

    def begin_step(self):
        """Called before each native train_step."""
        if self.started is None:
            self.started = self.e.grad_update_counter
            self.write(dict(kind='segment', startUpdates=self.started))
            if self.started:
                validate_journal(self.out, self.config, reached=self.started)
                for row in effective_rows(self.out).values():
                    if row['kind'] == 'fixed':self.decisions.update({k: row[k]['decisions'] for k in self.populations})
        self.weights, self.calls = None, [0, 0]
        self.before = self.e.grad_update_counter

    def end_step(self, batch, log_step, rates, warming):
        """Called after each native train_step; samples on registered updates only."""
        e = self.e;u = e.grad_update_counter
        if self.calls != [int(bool(log_step))] * 2:
            raise RuntimeError(f'Disabled BC/base branch ran outside the native log step: {self.calls}')
        self.auxiliary += int(bool(log_step));self.skipped += int(not log_step)
        synced = u != self.before
        if synced and u != self.before + 1:raise RuntimeError('Native update counter skipped')
        first, self.first = self.first, False
        if first and self.started == 0:
            if synced:raise RuntimeError('Update-0 monitor needs gradient accumulation before the first step')
            due = 0
        elif synced:due = u
        else:return
        if due in self.scalar:self._scalar(batch, due, rates, warming)
        if due in self.fixed:self._fixed(due)
        if due == self.config['finalUpdate']:self.write(dict(kind='final', updates=due))

    def _scalar(self, batch, due, rates, warming):
        p = self.e.policy;device = self.device();g = self.config['deployedGammaIndex'];begin = time.monotonic()
        with Preserved(self._modules(), device), torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            p.eval()
            current = self._probs(self._primary(), batch)[..., -1:, :]
            reference = self._probs(self._reference(), batch)[..., -1:, :]
            valid = (~(batch.rl2s == p.pad_val).all(-1, keepdim=True))[:, 1:]
            valid = valid.unsqueeze(-1).expand(*current.shape[:-1], 1)
            valid = p.edit_actor_mask(batch, current[..., :1], valid)[..., 0].bool()
            choices = batch.actions.argmax(-1).unsqueeze(-1).expand_as(valid)
            if warming:
                if self.weights is not None:raise RuntimeError('Training weights computed during critic-only warmup')
                weights = None
            else:
                if self.weights is None:raise ValueError('Missing actual training weights after critic warmup')
                weights = self.weights[:, :current.shape[1], -1:, 0]
            filt = p.fbc_filter_func;bounds = (filt.clip_weights_low, filt.clip_weights_high)
            row = summarize(current, reference, choices, valid, weights, bounds)
            if weights is not None:row['trainingWeights'] = weight_stats(weights, valid, bounds)
            row['criticWeights'] = {label: weight_stats(self._critic_weights(label, batch)[:, :current.shape[1], -1:, 0], valid, bounds)
                                    for label in CRITIC_LABELS}
            if any(c['decisions'] != row['decisions'] for c in row['criticWeights'].values()):
                raise ValueError('Critic weight diagnostics used a different decision set')
        fields = SCALAR_FIELDS + (() if warming else WEIGHT_FIELDS)
        row.update(kind='scalar', updates=due, deployedGammaIndex=g, criticWarmup=bool(warming),
                   weightStatus='NOT_COMPUTED_CRITIC_ONLY_WARMUP' if warming else 'ACTUAL_PRE_STEP_TRAINING_WEIGHTS',
                   sampledSequencesThroughUpdate=due * self.e.batch_size * self.e.batches_per_update,
                   segmentNativeAuxiliaryForwards=self.auxiliary, segmentSkippedAuxiliaryMicrobatches=self.skipped,
                   evalSeconds=time.monotonic() - begin)
        if rates:row.update(actorLearningRate=rates['actor'], criticLearningRate=rates['critic']);fields += ('actorLearningRate',)
        self.write(check_row(row, fields))

    def _fixed(self, due):
        p = self.e.policy;device = self.device();g = self.config['deployedGammaIndex']
        report = dict(kind='fixed', updates=due, deployedGammaIndex=g);begin = time.monotonic()
        with Preserved(self._modules(), device), torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            p.eval()
            for name, rows in self.populations.items():
                clusters = {}
                for row, native in rows:
                    batch = _batch(native, device)
                    probs = self._probs(self._primary(), batch)[0, :, g]
                    valid = ~batch.obs['missing_action_mask'][0, :-1, 0].bool()
                    chosen = batch.actions[0].argmax(-1)
                    if batch.obs['illegal_actions'][0, :-1][torch.arange(len(chosen), device=device), chosen][valid].any():
                        raise ValueError('Illegal recorded action in fixed population: ' + row['path'])
                    nll = -probs.double().gather(-1, chosen.unsqueeze(-1)).squeeze(-1).log()[valid]
                    if not nll.numel() or not torch.isfinite(nll).all():raise ValueError('Nonfinite fixed NLL: ' + row['path'])
                    c = clusters.setdefault(row['battleId'], [0., 0, 0]);c[0] += float(nll.sum());c[1] += nll.numel();c[2] += 1
                result = cluster_interval([c[:2] for c in clusters.values()], self.config['intervalLevel'])
                result.update(povs=sum(c[2] for c in clusters.values()), battles=len(clusters),
                              decisions=int(sum(c[1] for c in clusters.values())))
                report[name] = check_row(result, FIXED_FIELDS)
                if self.decisions.setdefault(name, result['decisions']) != result['decisions']:
                    raise ValueError('Fixed population decisions changed')
        report['evalSeconds'] = time.monotonic() - begin
        self.write(report)

    def finish(self):
        for hook in self.hooks:hook.remove()
        cls, original = self._filter;cls.__call__ = original
        return dict(validate_journal(self.out, self.config), criticWeights=critic_weight_summary(self.out))


def _batch(native, device):
    from types import SimpleNamespace
    return SimpleNamespace(obs={k: v.to(device).unsqueeze(0) for k, v in native.obs.items()},
                           **{k: getattr(native, k).to(device).unsqueeze(0) for k in ('actions', 'rews', 'dones', 'rl2s', 'time_idxs')})


def read_journal(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()] if Path(path).exists() else []


def effective_rows(path):
    """Rows after each segment start supersede rows a crashed segment wrote past its checkpoint."""
    effective, segment = {}, set()
    for row in read_journal(path):
        if row['kind'] == 'segment':
            start = row['startUpdates'];segment = set()
            for key in [k for k in effective if start == 0 or k[1] > start]:del effective[key]
        elif row['kind'] in ('scalar', 'fixed'):
            key = (row['kind'], row['updates'])
            if key in segment:raise ValueError(f'Duplicate monitor row in one segment: {key}')
            segment.add(key);effective[key] = row
    return effective


def critic_weight_summary(path):
    """Pool each critic's valid-decision weights over every effective scalar row (each row normalizes its own
    microbatch, so pooled values describe the logged rows; they are not one global normalization)."""
    rows = [r for (kind, _), r in sorted(effective_rows(path).items()) if kind == 'scalar']
    if not rows:raise ValueError('No scalar monitor rows')
    groups = {label: [r['criticWeights'][label] for r in rows] for label in CRITIC_LABELS}
    groups['trainingWeights'] = [r['trainingWeights'] for r in rows if 'trainingWeights' in r]
    summary = {}
    for label, stats in groups.items():
        if not stats:continue
        for s in stats:check_row(s, WEIGHT_STAT_FIELDS)
        n = sum(s['decisions'] for s in stats);total = sum(s['sumWeights'] for s in stats)
        squares = sum(s['sumSquaredWeights'] for s in stats);fractions = sorted(s['essFraction'] for s in stats)
        summary[label] = dict(rows=len(stats), decisions=n, pooledKishESS=total * total / squares,
                              pooledESSFraction=total * total / squares / n, minRowESSFraction=fractions[0],
                              medianRowESSFraction=fractions[len(fractions) // 2],
                              clippedHighFraction=sum(s['clippedHighFraction'] * s['decisions'] for s in stats) / n,
                              clippedLowFraction=sum(s['clippedLowFraction'] * s['decisions'] for s in stats) / n,
                              maxRowMaxOverMean=max(s['maxOverMean'] for s in stats))
    return summary


def validate_journal(path, config, reached=None):
    """Exactly one effective row per registered update through the reached update."""
    effective = effective_rows(path)
    final = config['finalUpdate'] if reached is None else reached
    need = {('scalar', u) for u in scalar_updates(config) if u <= final} | {('fixed', u) for u in fixed_updates(config) if u <= final}
    missing = sorted(need - set(effective));extra = sorted(set(effective) - need)
    if missing or extra:raise ValueError(f'Monitor journal differs from registration: missing={missing[:5]} extra={extra[:5]}')
    return dict(scalarRows=sum(k[0] == 'scalar' for k in effective), fixedRows=sum(k[0] == 'fixed' for k in effective),
                finalUpdate=final, journalSha256=sha256(path))


if __name__ == '__main__':
    import sys
    print(json.dumps(critic_weight_summary(sys.argv[1]), indent=1))
