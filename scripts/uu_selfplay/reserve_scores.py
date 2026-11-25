"""Offline actor/critic diagnostics on complete native trajectories; no learning."""
from types import MethodType, SimpleNamespace


def _full_reference(backend, native):
    import torch
    import torch.nn.functional as functional
    from amago.nets.transformer import SlidingWindowFlexAttention

    def dense(module, qkv, key_cache=None, val_cache=None, cache_seqlens=None):
        if any(value is not None for value in (key_cache, val_cache, cache_seqlens)):
            raise ValueError('Full-sequence reference cannot use a cache')
        q, k, v = qkv.unbind(2)
        positions = torch.arange(q.shape[1], device=q.device)
        queries, keys = positions[:, None], positions[None, :]
        mask = module.mask_mod(0, 0, queries, keys) & module.causal_mask(0, 0, queries, keys)
        return functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=mask[None, None], dropout_p=0.).transpose(1, 2)

    changed = []
    try:
        for module in backend.policy.traj_encoder.modules():
            if isinstance(module, SlidingWindowFlexAttention):
                changed.append((module, module.forward))
                module.forward = MethodType(dense, module)
        if not changed:
            raise ValueError('Qualified sliding-window attention required')
        batch = SimpleNamespace(
            obs={key: value.to(backend.device).unsqueeze(0) for key, value in native.obs.items()},
            **{key: getattr(native, key).to(backend.device).unsqueeze(0)
               for key in ('actions', 'rews', 'dones', 'rl2s', 'time_idxs')})
        devices = [backend.device.index if backend.device.index is not None else torch.cuda.current_device()] if backend.device.type == 'cuda' else []
        with torch.no_grad(), torch.random.fork_rng(devices=devices), torch.compiler.set_stance('force_eager'):
            values = backend.policy.get_values(batch)
        return (backend.last_dist.probs[0, :-1, -1].float().cpu().numpy(),
                values['q_sa'][0, :, -1, 0].float().cpu().numpy())
    finally:
        for module, forward in changed:
            module.forward = forward


def score_native(backend, native, *, reference=False, include_series=False, full_sequence=False):
    """Score recorded actions on the native primary-gamma critic scale."""
    import numpy as np
    import torch

    count = len(native)
    if (count < 1 or len(native.actions) != count or len(native.rl2s) != count + 1
            or int(native.dones.sum()) != 1 or not bool(native.dones[-1])):
        raise ValueError('One complete native trajectory required')
    choices = native.actions.argmax(-1).cpu().numpy()
    if (native.obs['missing_action_mask'][:-1].any()
            or native.obs['illegal_actions'][:-1][torch.arange(count), native.actions.argmax(-1)].any()):
        raise ValueError('Missing or illegal recorded action cannot be scored')
    policy = backend.policy
    if policy.training:
        raise ValueError('Scoring requires evaluation mode')
    if full_sequence:
        p, q = _full_reference(backend, native)
    else:
        captured, original = [], policy.actor.forward
        def capture(state, *args, **kwargs):
            captured[:] = [state.detach()]
            return original(state, *args, **kwargs)
        probabilities, predictions = [], []
        policy.actor.forward = capture
        backend.reset()
        try:
            for index in range(count):
                with torch.compiler.set_stance('force_eager'):
                    probability = backend.step(
                        {key: value[index:index + 1].cpu().numpy() for key, value in native.obs.items()},
                        native.rl2s[index:index + 1].cpu().numpy(), native.time_idxs[index:index + 1].cpu().numpy())
                    action = native.actions[index].to(backend.device).reshape(1, 1, 1, 1, -1)
                    action = policy.actor.policy_dist.action_from_buffer(action.expand(1, 1, 1, len(policy.gammas), -1).clone())
                    with torch.no_grad():
                        q = policy.critics.bin_dist_to_raw_vals(policy.critics(captured[0], action))
                    if q.ndim != 6 or q.shape[:3] != (1, 1, 1) or q.shape[-1] != 1:
                        raise ValueError('Native bin-critic shape changed')
                    predictions.append(float(q[0, 0, 0, :, -1, 0].mean()))
                    probabilities.append(probability)
        finally:
            policy.actor.forward = original
        p, q = np.asarray(probabilities), np.asarray(predictions)
    if (p.ndim != 2 or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or not np.allclose(p.sum(-1), 1., atol=1e-5) or not np.isfinite(q).all()):
        raise ValueError('Finite normalized probabilities and critic predictions required')
    gamma, multiplier = float(policy.gammas[-1]), float(policy.reward_multiplier)
    rewards = native.rews[:, 0].cpu().numpy().astype(np.float64) * multiplier
    returns, value = np.empty_like(rewards), 0.
    for index in reversed(range(count)):
        value = rewards[index] + gamma * value
        returns[index] = value
    if not np.isfinite(returns).all():
        raise ValueError('Nonfinite native return target')
    chosen = p[np.arange(count), choices]
    result = dict(states=count, gamma=gamma, rewardMultiplier=multiplier,
                  actionNLL=float(-np.log(np.maximum(chosen, 1e-12)).mean()),
                  top1=float((p.argmax(-1) == choices).mean()),
                  probabilityFloor=1e-12, probabilitiesBelowFloor=int((chosen < 1e-12).sum()),
                  criticMSE=float(np.square(q - returns).mean()),
                  criticMAE=float(np.abs(q - returns).mean()), criticBias=float((q - returns).mean()))
    if reference:
        reference_p, reference_q = _full_reference(backend, native)
        if reference_p.shape != p.shape or reference_q.shape != q.shape:
            raise ValueError('Full-sequence/streaming shape mismatch')
        result['reference'] = dict(probabilityMaxAbs=float(np.abs(reference_p - p).max()),
                                   criticMaxAbs=float(np.abs(reference_q - q).max()),
                                   allArgmaxEqual=bool((reference_p.argmax(-1) == p.argmax(-1)).all()))
    if include_series:
        result.update(probabilities=p.tolist(), criticPredictions=q.tolist(), observedReturns=returns.tolist())
    return result
