"""uu_terminal_cf_teacher_v1: frozen e34 plus a rank-4 actor residual z'(h) = z_e34(h) + U V h + b.

Opt-in per policy member (`actorResidual`: {"path", "sha256"}); off by default. h is the 500-wide input of the actor's
output layer (actor.out: Linear(500, 7 gammas x 13)); the same 13-vector U V h + b is added to every gamma's masked
logits, so the result does not depend on which gamma the sampler reads. Illegal logits stay -inf, so the legal mask, the
worker's legal-only redraw and the trapped rechoice are unchanged. MetamonDiscrete then applies its own temperature,
softmax and clip to the adjusted logits, exactly as for the offsets hook. Parameters: 4 x (500 + 13) + 13 = 2,065.

`fit` trains only U, V, b on cached features: cross-entropy toward repeatable terminal-counterfactual targets over the
compared actions of labelled roots, plus KL(e34 || candidate) over every cached decision; backbone, actor and critics frozen.
"""
import hashlib
import json
from pathlib import Path

EXPERIMENT_ID = "uu_terminal_cf_teacher_v1"
WIDTH, ACTIONS, RANK = 500, 13, 4
PARAMETERS = RANK * (WIDTH + ACTIONS) + ACTIONS
assert PARAMETERS == 2065


def policy_id(sha256):
    return f"metamon:Kakuna:epoch34+{EXPERIMENT_ID}:{sha256[:16]}"


def check_actor(actor):
    """The pinned actor's output layer must be Linear(500, G x 13)."""
    w = actor.out.weight
    if w.shape[1] != WIDTH or w.shape[0] % ACTIONS:
        raise ValueError(f"Unexpected actor output layer {tuple(w.shape)}")
    return w.shape[0] // ACTIONS


def save(path, U, V, b, meta):
    import numpy as np
    U, V, b = (np.asarray(x, dtype=np.float32) for x in (U, V, b))
    if U.shape != (ACTIONS, RANK) or V.shape != (RANK, WIDTH) or b.shape != (ACTIONS,):
        raise ValueError("Residual shapes must be U 13x4, V 4x500, b 13")
    Path(path).write_text(json.dumps({"experiment": EXPERIMENT_ID, "U": U.tolist(), "V": V.tolist(), "b": b.tolist(), "meta": meta}) + "\n")
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, sha256):
    import torch
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("Residual file hash mismatch")
    d = json.loads(raw)
    U, V, b = (torch.tensor(d[k], dtype=torch.float32) for k in ("U", "V", "b"))
    if d["experiment"] != EXPERIMENT_ID or U.shape != (ACTIONS, RANK) or V.shape != (RANK, WIDTH) or b.shape != (ACTIONS,):
        raise ValueError("Not a rank-4 uu_terminal_cf_teacher_v1 residual")
    if sum(x.numel() for x in (U, V, b)) != PARAMETERS or not all(torch.isfinite(x).all() for x in (U, V, b)):
        raise ValueError("Residual parameters must be 2,065 finite values")
    return {"U": U, "V": V, "b": b, "sha256": sha256}


def delta(features, params):
    """(..., 500) features -> (..., 13) logit change."""
    return features.float() @ params["V"].T @ params["U"].T + params["b"]


def adjust_logits(logits, features, params):
    """Masked logits (B, L, G, 13) plus the residual on every gamma; -inf stays -inf."""
    return logits + delta(features, params).unsqueeze(-2).to(logits.dtype)


def residual_probabilities(distribution, logits, features, residuals, probabilities):
    """Per-row sampling probabilities from Metamon's own distribution; rows without a residual keep theirs."""
    if distribution.temperature != 1.:
        raise ValueError("The residual is defined at temperature 1")
    result = probabilities.clone()
    for i, params in enumerate(residuals):
        if params is not None:
            result[i:i + 1] = distribution(adjust_logits(logits[i:i + 1], features[i:i + 1], params)).probs
    return result


def install(policy, spec):
    """Attach the residual to a batched client policy (the Batcher reads policy.actor_residual)."""
    policy.actor_residual = load(spec["path"], spec["sha256"])


def masked_log_softmax(z):
    import torch
    return torch.log_softmax(z.masked_fill(~torch.isfinite(z), float("-inf")), -1)


def fit(H, Z, labelled, hp, seed):
    """H (N,500) float features, Z (N,13) e34 masked logits (-inf illegal). labelled: [(row, [indices], [target probs])].

    Loss = mean CE(target, candidate restricted to the compared indices) over labelled rows
         + hp.kl * mean KL(e34 || candidate) over all rows + hp.l2 * |params|^2.  Full-batch Adam, fixed steps.
    """
    import torch
    g = torch.Generator().manual_seed(seed)
    H, Z = torch.as_tensor(H, dtype=torch.float32), torch.as_tensor(Z, dtype=torch.float32)
    if H.shape[1] != WIDTH or Z.shape[1] != ACTIONS or H.shape[0] != Z.shape[0]:
        raise ValueError("Feature/logit shapes")
    U = torch.zeros(ACTIONS, RANK, requires_grad=True)
    V = (torch.randn(RANK, WIDTH, generator=g) * hp["initScale"]).requires_grad_()
    b = torch.zeros(ACTIONS, requires_grad=True)
    legal = torch.isfinite(Z)
    p0 = torch.softmax(Z.masked_fill(~legal, float("-inf")), -1)
    rows = torch.tensor([r for r, _, _ in labelled], dtype=torch.long)
    idx = [torch.tensor(i, dtype=torch.long) for _, i, _ in labelled]
    tgt = [torch.tensor(t, dtype=torch.float32) for _, _, t in labelled]
    opt = torch.optim.Adam([U, V, b], lr=hp["lr"])
    history = []
    for step in range(hp["steps"]):
        z = Z + (H @ V.T @ U.T + b).masked_fill(~legal, 0.)
        logp = masked_log_softmax(z)
        kl = (p0 * (torch.log(p0.clamp_min(1e-12)) - logp.masked_fill(~legal, 0.))).sum(-1).mean()
        ce = torch.stack([-(t * torch.log_softmax(z[r, i], -1)).sum() for r, i, t in zip(rows, idx, tgt)]).mean() if labelled else z.new_zeros(())
        loss = ce + hp["kl"] * kl + hp["l2"] * (U.square().sum() + V.square().sum() + b.square().sum())
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0 or step == hp["steps"] - 1:
            history.append({"step": step, "loss": loss.item(), "ce": ce.item(), "kl": kl.item()})
    return U.detach(), V.detach(), b.detach(), history
