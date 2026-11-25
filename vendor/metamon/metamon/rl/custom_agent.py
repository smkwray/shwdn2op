"""Finetuning agent with a slow-EMA tortoise shadow and optional IS correction.

Implements ``MetamonFinetuneAgent``, a ``MultiTaskAgent`` subclass that
maintains a slow exponential-moving-average (tortoise) copy of the full
online (hare) actor-critic.  Inference can be switched between hare and
tortoise via a flag, and iterative finetuning is supported by initialising
each new round's hare from the previous round's tortoise weights.

Optionally, an ``ISAdvantageFilter`` applies log-space clipped importance-
sampling corrections using a frozen base-policy snapshot and a trainable
behavioral-cloning head that estimates the data distribution.
"""

from __future__ import annotations

import bisect
import copy
import itertools
import math
from collections import deque
from typing import Any, Optional, Tuple

import gin
import torch
import torch.nn.functional as F
from einops import rearrange, repeat

import amago
from amago.agent import MultiTaskAgent, binary_filter
from amago.loading import Batch
from amago.nets.policy_dists import DiscreteLikeContinuous


@gin.configurable
class ISAdvantageFilter:
    """Batch-normalized exponential weighting with optional IS and sequence-level filtering.

    Per-timestep: ``w(s,a) = exp(beta * A_norm + delta_log_clipped)``

    Optionally multiplied by a per-sequence sigmoid weight based on the
    online percentile rank of each sequence's mean advantage.  Enabled when
    ``seq_p_low`` is not None.  The sequence sigmoid maps:

    * percentile ≈ ``seq_p_low``  →  weight ≈ ``seq_floor``
    * percentile ≈ ``seq_p_full`` →  weight ≈ 1.0

    Steepness is derived: ``k = 2·ln(99) / (seq_p_full − seq_p_low)``.
    The floor ramps from 1.0 (off) to ``seq_floor`` over
    ``seq_floor_warmup_steps`` calls.

    Injected tensors (``delta_log``, ``seq_mask``) are set externally
    before each ``__call__`` and cleared after use.

    Args:
        beta: Temperature for normalized advantages.
        clip_delta: Symmetric log-space clip bound for the IS ratio.
        eps: Numerical stability constant for std normalization.
        clip_weights_low: Floor for final per-timestep weights.
        clip_weights_high: Ceiling for final per-timestep weights.
        seq_p_low: Percentile where sequence weight ≈ floor (None = disabled).
        seq_p_full: Percentile where sequence weight ≈ 1.0.
        seq_floor: Minimum sequence weight.
        seq_floor_warmup_steps: Ramp floor from 1.0 to ``seq_floor`` over
            this many calls.  Match to LR warmup.
        seq_buffer_size: Circular buffer capacity for percentile estimation.
        seq_warmup: Min buffer entries before non-uniform sequence weights.
    """

    def __init__(
        self,
        beta: float = 2.0,
        clip_delta: float = 2.0,
        eps: float = 1e-8,
        clip_weights_low: Optional[float] = 1e-7,
        clip_weights_high: Optional[float] = 100.0,
        seq_p_low: Optional[float] = None,
        seq_p_full: Optional[float] = None,
        seq_floor: float = 0.1,
        seq_floor_warmup_steps: int = 2000,
        seq_buffer_size: int = 10_000,
        seq_warmup: int = 200,
    ):
        self.beta = beta
        self.clip_delta = clip_delta
        self.eps = eps
        self.clip_weights_low = clip_weights_low
        self.clip_weights_high = clip_weights_high
        self._mask: Optional[torch.Tensor] = None
        self._delta_log: Optional[torch.Tensor] = None

        # Sequence-level filter state
        self.seq_enabled = seq_p_low is not None
        self._seq_mask: Optional[torch.Tensor] = None
        self._seq_last_weights: Optional[torch.Tensor] = None
        self._seq_last_percentiles: Optional[torch.Tensor] = None
        self._seq_last_eff_floor: float = 1.0
        if self.seq_enabled:
            assert seq_p_full is not None, "seq_p_full required when seq_p_low is set"
            assert seq_p_full > seq_p_low, "seq_p_full must be greater than seq_p_low"
            self._seq_p_low = seq_p_low
            self._seq_p_full = seq_p_full
            self._seq_floor = seq_floor
            self._seq_warmup_steps = seq_floor_warmup_steps
            self._seq_warmup = seq_warmup
            self._seq_center = (seq_p_low + seq_p_full) / 2.0
            self._seq_k = 2.0 * math.log(99.0) / max(seq_p_full - seq_p_low, 1e-6)
            self._seq_buffer: deque[float] = deque(maxlen=seq_buffer_size)
            self._seq_sorted_cache: Optional[list[float]] = None
            self._seq_cache_dirty = True
            self._seq_step = 0

    def set_mask(self, mask: Optional[torch.Tensor]):
        """Inject boolean mask for BN statistics; cleared after use."""
        self._mask = mask

    def set_delta_log(self, delta_log: Optional[torch.Tensor]):
        """Inject IS correction tensor; cleared after use."""
        self._delta_log = delta_log

    def set_seq_mask(self, mask: Optional[torch.Tensor]):
        """Inject state-validity mask for sequence-level mean; cleared after use."""
        self._seq_mask = mask

    def _seq_sorted_buf(self) -> list[float]:
        if self._seq_cache_dirty:
            self._seq_sorted_cache = sorted(self._seq_buffer)
            self._seq_cache_dirty = False
        return self._seq_sorted_cache  # type: ignore[return-value]

    def _compute_seq_weights(self, adv: torch.Tensor) -> torch.Tensor:
        """Per-sequence sigmoid weights from per-timestep advantages."""
        self._seq_step += 1
        seq_mask = self._seq_mask
        self._seq_mask = None
        B, L, G, _ = adv.shape

        adv_f = adv.detach().float()
        if seq_mask is not None:
            m = seq_mask[:, :L, :].expand(B, L, G).unsqueeze(-1).bool()
            counts = m.float().sum(dim=(1, 2, 3)).clamp(min=1)
            mean_adv = (adv_f * m.float()).sum(dim=(1, 2, 3)) / counts
        else:
            mean_adv = adv_f.mean(dim=(1, 2, 3))

        mean_adv_list = mean_adv.cpu().tolist()
        self._seq_buffer.extend(mean_adv_list)
        self._seq_cache_dirty = True

        if len(self._seq_buffer) < self._seq_warmup:
            self._seq_last_weights = None
            self._seq_last_percentiles = None
            self._seq_last_eff_floor = 1.0
            return torch.ones(B, 1, 1, 1, device=adv.device)

        ramp = min(self._seq_step / max(self._seq_warmup_steps, 1), 1.0)
        eff_floor = 1.0 - (1.0 - self._seq_floor) * ramp
        self._seq_last_eff_floor = eff_floor

        sorted_buf = self._seq_sorted_buf()
        n = len(sorted_buf)
        pcts = [bisect.bisect_left(sorted_buf, v) / n for v in mean_adv_list]
        percentiles = torch.tensor(pcts, device=adv.device, dtype=adv.dtype)

        sigmoid_in = self._seq_k * (percentiles - self._seq_center)
        weights = eff_floor + (1.0 - eff_floor) * torch.sigmoid(sigmoid_in)

        self._seq_last_weights = weights
        self._seq_last_percentiles = percentiles
        return weights.view(B, 1, 1, 1)

    def __call__(self, adv: torch.Tensor) -> torch.Tensor:
        mask = self._mask
        self._mask = None
        delta_log = self._delta_log
        self._delta_log = None

        if mask is not None:
            mask = mask[:, : adv.shape[1], ...]
            while mask.ndim < adv.ndim:
                mask = mask.unsqueeze(-1)
            mask = mask.expand_as(adv)
            valid = adv[mask]
            mu = valid.mean()
            sigma = valid.std() + self.eps
        else:
            mu = adv.mean()
            sigma = adv.std() + self.eps

        adv_norm = (adv - mu) / sigma
        exponent = self.beta * adv_norm

        if delta_log is not None:
            delta_log = delta_log[:, : adv.shape[1], ...]
            exponent = exponent + torch.clamp(
                delta_log, -self.clip_delta, self.clip_delta
            )

        weights = torch.exp(exponent)
        if self.clip_weights_low is not None or self.clip_weights_high is not None:
            weights = torch.clamp(
                weights, min=self.clip_weights_low, max=self.clip_weights_high
            )

        if self.seq_enabled:
            weights = weights * self._compute_seq_weights(adv)

        return weights


_TORTOISE_PREFIX = "_tortoise_"
_BASE_PREFIX = "_base_"

_TORTOISE_MODULES = {
    "_tortoise_tstep_encoder": "tstep_encoder",
    "_tortoise_traj_encoder": "traj_encoder",
    "_tortoise_actor": "actor",
    "_tortoise_critics": "critics",
}
_BASE_MODULES = {
    "_base_tstep_encoder": "tstep_encoder",
    "_base_traj_encoder": "traj_encoder",
    "_base_actor": "actor",
}


@gin.configurable
class MetamonFinetuneAgent(MultiTaskAgent):
    """MultiTaskAgent with a slow-EMA tortoise shadow and optional IS correction.

    On top of the standard hare (online) and target networks, this agent
    maintains:

    * **Tortoise** — slow EMA of the full hare (encoder + actor + critics),
      usable for inference and as the starting point for iterative finetuning.
    * **Base model** — static frozen snapshot of the encoder + actor at
      training start, used for computing ``log pi_base(a|s)``.
    * **BC actor** — trainable actor head that estimates the data distribution
      ``pi_data`` on the frozen base representation.

    When ``fbc_filter_func`` is an :class:`ISAdvantageFilter`, the filter
    receives a per-sample IS correction
    ``delta_log = log pi_base - log pi_data`` before each training step.
    Sequence-level filtering is controlled via ``ISAdvantageFilter.seq_p_low``
    (set in gin); when enabled, the filter also multiplies per-timestep
    weights by a per-sequence sigmoid weight.

    Args:
        bc_coeff: Weight for the auxiliary BC loss on ``_bc_actor``.
        tortoise_tau: EMA rate for the tortoise update (smaller = slower).
        use_tortoise_for_inference: If True, ``get_actions`` runs the
            tortoise encoder + actor instead of the hare.
        use_is_correction: If False, skips the base-model / BC-actor IS
            correction and trains with plain batch-normalized advantages
            (while still maintaining the tortoise EMA shadow).
        exact_value_baseline: If True, the actor's advantage uses the exact
            value sum_a pi(a|s) Q(s, a) instead of the mean over
            ``num_actions_for_value_in_actor_loss`` sampled actions. False
            keeps amago's own forward unchanged.
    """

    def __init__(
        self,
        *args,
        bc_coeff: float = 1.0,
        tortoise_tau: float = 0.001,
        use_tortoise_for_inference: bool = False,
        use_is_correction: bool = True,
        exact_value_baseline: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.exact_value_baseline = exact_value_baseline
        self.bc_coeff = bc_coeff
        self.tortoise_tau = tortoise_tau
        self.use_tortoise_for_inference = use_tortoise_for_inference
        self.use_is_correction = use_is_correction
        self._checkpoint_loaded = False
        self._loaded_from_tortoise_agent = False

        # Tortoise (slow EMA of entire hare, frozen during training)
        self._tortoise_tstep_encoder = copy.deepcopy(self.tstep_encoder)
        self._tortoise_traj_encoder = copy.deepcopy(self.traj_encoder)
        self._tortoise_actor = copy.deepcopy(self.actor)
        self._tortoise_critics = copy.deepcopy(self.critics)
        for m in (
            self._tortoise_tstep_encoder,
            self._tortoise_traj_encoder,
            self._tortoise_actor,
            self._tortoise_critics,
        ):
            m.requires_grad_(False)

        # Base model (static frozen snapshot for IS correction)
        self._base_tstep_encoder = copy.deepcopy(self.tstep_encoder)
        self._base_traj_encoder = copy.deepcopy(self.traj_encoder)
        self._base_actor = copy.deepcopy(self.actor)
        for m in (
            self._base_tstep_encoder,
            self._base_traj_encoder,
            self._base_actor,
        ):
            m.requires_grad_(False)

        # BC actor (trainable, estimates pi_data on frozen base representation)
        self._bc_actor = copy.deepcopy(self.actor)

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        has_tortoise = any(k.startswith(_TORTOISE_PREFIX) for k in state_dict)
        self._loaded_from_tortoise_agent = has_tortoise

        if not has_tortoise:
            # Loading a standard (non-MetamonFinetuneAgent) checkpoint.
            # Fill tortoise, base, and bc_actor keys from the hare weights.
            extra = {}
            for tort_attr, hare_attr in _TORTOISE_MODULES.items():
                prefix = hare_attr + "."
                for k, v in state_dict.items():
                    if k.startswith(prefix):
                        extra[tort_attr + k[len(hare_attr) :]] = v.clone()
            for base_attr, hare_attr in _BASE_MODULES.items():
                prefix = hare_attr + "."
                for k, v in state_dict.items():
                    if k.startswith(prefix):
                        extra[base_attr + k[len(hare_attr) :]] = v.clone()
            # BC actor gets actor weights
            actor_prefix = "actor."
            for k, v in state_dict.items():
                if k.startswith(actor_prefix):
                    extra["_bc_actor" + k[len("actor") :]] = v.clone()
            state_dict = {**state_dict, **extra}

        super().load_state_dict(state_dict, strict=strict, **kwargs)

    def on_checkpoint_loaded(self, is_resume: bool = False):
        if is_resume:
            self._checkpoint_loaded = True
            return

        if self._loaded_from_tortoise_agent:
            # Iterative finetuning: initialise hare from the previous
            # round's tortoise (the stable, generalised weights).
            for tort_attr, hare_attr in _TORTOISE_MODULES.items():
                self._full_copy(getattr(self, hare_attr), getattr(self, tort_attr))
            # Base model = snapshot of the new hare (== previous tortoise)
            for base_attr, hare_attr in _BASE_MODULES.items():
                self._full_copy(getattr(self, base_attr), getattr(self, hare_attr))
            # BC actor restarts from the new hare's actor
            self._full_copy(self._bc_actor, self.actor)
            # Target networks must match the new hare
            self.hard_sync_targets()
            # Reset tortoise to the new hare (fresh EMA accumulation)
            for tort_attr, hare_attr in _TORTOISE_MODULES.items():
                self._full_copy(getattr(self, tort_attr), getattr(self, hare_attr))

        # Freeze tortoise and base
        for tort_attr in _TORTOISE_MODULES:
            getattr(self, tort_attr).requires_grad_(False)
        for base_attr in _BASE_MODULES:
            getattr(self, base_attr).requires_grad_(False)

        self._checkpoint_loaded = True

    def soft_sync_targets(self):
        super().soft_sync_targets()
        if self._checkpoint_loaded:
            for tort_attr, hare_attr in _TORTOISE_MODULES.items():
                self._ema_copy(
                    getattr(self, tort_attr),
                    getattr(self, hare_attr),
                    tau=self.tortoise_tau,
                )

    def hard_sync_targets(self):
        super().hard_sync_targets()
        if hasattr(self, "_tortoise_tstep_encoder"):
            for tort_attr, hare_attr in _TORTOISE_MODULES.items():
                self._full_copy(getattr(self, tort_attr), getattr(self, hare_attr))

    @property
    def trainable_params(self):
        return itertools.chain(super().trainable_params, self._bc_actor.parameters())

    def get_grad_norms(self) -> dict[str, float]:
        norms = super().get_grad_norms()
        norms["BC Actor Grad Norm"] = amago.utils.get_grad_norm(self._bc_actor)
        return norms

    def get_actions(
        self,
        obs: dict[str, torch.Tensor],
        rl2s: torch.Tensor,
        time_idxs: torch.Tensor,
        hidden_state: Optional[Any] = None,
        sample: bool = True,
    ) -> Tuple[torch.Tensor, Any]:
        if not self.use_tortoise_for_inference:
            return super().get_actions(
                obs, rl2s, time_idxs, hidden_state=hidden_state, sample=sample
            )

        with torch.no_grad():
            o = self._tortoise_tstep_encoder(obs=obs, rl2s=rl2s)
            s_rep, hidden_state = self._tortoise_traj_encoder(
                o, time_idxs=time_idxs, hidden_state=hidden_state
            )
            action_dists = self._tortoise_actor(
                s_rep,
                straight_from_obs={k: obs[k] for k in self.pass_obs_keys_to_actor},
            )
            if sample:
                actions = action_dists.sample()
            else:
                if self.discrete:
                    actions = torch.argmax(action_dists.probs, dim=-1, keepdim=True)
                else:
                    actions = action_dists.mean
            actions = actions[..., -1, :]
            dtype = (
                torch.uint8 if (self.discrete or self.multibinary) else torch.float32
            )
            return actions.to(dtype=dtype), hidden_state

    def _compute_log_probs(self, actor_head, s_rep, a_buffer, obs=None):
        """Run an actor head and return log pi(a|s) with shape (B, L, G, 1)."""
        straight_from_obs = (
            {k: obs[k] for k in self.pass_obs_keys_to_actor}
            if obs is not None
            else None
        )
        a_dist = actor_head(s_rep, straight_from_obs=straight_from_obs)
        if self.discrete:
            a_dist = DiscreteLikeContinuous(a_dist)
        if self.discrete:
            logp = a_dist.log_prob(a_buffer).unsqueeze(-1)
        elif self.multibinary:
            logp = a_dist.log_prob(a_buffer).mean(-1, keepdim=True)
        else:
            logp = a_dist.log_prob(a_buffer).sum(-1, keepdim=True)
        return logp

    def _multitask_forward(self, batch: Batch, log_step: bool) -> torch.Tensor:
        if not self.exact_value_baseline:
            return super().forward(batch, log_step)
        return self._amago_forward(batch, log_step, exact=True)

    def _amago_forward(self, batch: Batch, log_step: bool, exact: bool):
        """amago 3.4.0 ``MultiTaskAgent.forward`` (amago/agent.py, sha256 98c574610128201a...), copied verbatim except the
        offline (filtered BC) value term, which is the exact policy expectation when ``exact``. With
        ``exact=False`` it must equal ``MultiTaskAgent.forward`` bit for bit (test_exact_baseline)."""
        # fmt: off
        self.update_info = {}  # holds wandb stats

        ##################
        ## Timestep Emb ##
        ##################
        active_log_dict = self.update_info if log_step else None
        o = self.tstep_encoder(obs=batch.obs, rl2s=batch.rl2s, log_dict=active_log_dict)
        straight_from_obs = {k : batch.obs[k] for k in self.pass_obs_keys_to_actor}

        ###################
        ## Get Organized ##
        ###################
        B, L, D_o = o.shape
        a = batch.actions
        a = a.clamp(0, 1.0) if self.discrete else a.clamp(-1.0, 1.0)
        _B, _L, D_action = a.shape
        assert _L == L - 1
        G = len(self.gammas)
        K_c = self.num_actions_for_value_in_critic_loss
        a_buffer = F.pad(a, (0, 0, 0, 1), "replicate")
        a_buffer = repeat(a_buffer, f"b l a -> b l {G} a")
        a_buffer = self.actor.policy_dist.action_from_buffer(a_buffer)
        C = len(self.critics)
        assert batch.rews.shape == (B, L - 1, 1)
        assert batch.dones.shape == (B, L - 1, 1)
        r = repeat((self.reward_multiplier * batch.rews).float(), f"b l r -> b l 1 {G} r")
        d = repeat(batch.dones.float(), f"b l d -> b l 1 {G} d")
        gamma = self.gammas.to(r.device).unsqueeze(-1)
        D_emb = self.traj_encoder.emb_dim
        Bins = self.critics.num_bins
        state_mask = (~((batch.rl2s == self.pad_val).all(-1, keepdim=True))).bool()[:, 1:, ...]
        actor_mask = F.pad(state_mask.float(), (0, 0, 0, 1), "constant", 0.0)
        actor_mask = repeat(actor_mask, f"b l 1 -> b l {G} 1")
        critic_mask = repeat(state_mask.float(), f"b l 1 -> b l {C} {G} 1")

        ########################
        ## Sequence Embedding ##
        ########################
        s_rep, hidden_state = self.traj_encoder(seq=o, time_idxs=batch.time_idxs, hidden_state=None, log_dict=active_log_dict)
        assert s_rep.shape == (B, L, D_emb)

        ################
        ## a ~ \pi(s) ##
        ################
        a_dist = self.actor(s_rep, log_dict=active_log_dict, straight_from_obs=straight_from_obs)
        if self.discrete:
            a_dist = DiscreteLikeContinuous(a_dist)
        if log_step:
            policy_stats = self._policy_stats(actor_mask, a_dist)
            self.update_info.update(policy_stats)

        critic_loss = None
        if not self.fake_filter or self.online_coeff > 0: # if we use the critic to train the actor
            ################
            ## TD Targets ##
            ################
            with torch.no_grad():
                if self.use_target_actor:
                    a_prime_dist = self.target_actor(s_rep, straight_from_obs=straight_from_obs)
                    if self.discrete:
                        a_prime_dist = DiscreteLikeContinuous(a_prime_dist)
                else:
                    a_prime_dist = a_dist
                ap = a_prime_dist.sample((K_c,)) # a' ~ \pi(s')
                assert ap.shape == (K_c, B, L, G, D_action)
                sp_ap_gp = (s_rep[:, 1:, ...].detach(), ap[:, :, 1:, ...].detach())
                q_targ_sp_ap_gp = self.target_critics(*sp_ap_gp) # Q(s', a')
                assert q_targ_sp_ap_gp.probs.shape == (K_c, B, L - 1, C, G, Bins)
                q_targ_sp_ap_gp = self.target_critics.bin_dist_to_raw_vals(q_targ_sp_ap_gp).mean(0)
                assert q_targ_sp_ap_gp.shape == (B, L - 1, C, G, 1)
                q_reduced = self._reduce_critic_ensemble(q_targ_sp_ap_gp)
                assert q_reduced.shape == (B, L - 1, 1, G, 1)
                nstep_mask = state_mask.float().unsqueeze(-1).unsqueeze(-1)  # (B, L-1, 1, 1, 1)
                td_target = self._nstep_fn(r, d, q_reduced, gamma, mask=nstep_mask)
                assert td_target.shape == (B, L - 1, 1, G, 1)
                self.popart.update_stats(
                    td_target, mask=critic_mask.all(2, keepdim=True)
                )
                assert td_target.shape == (B, L - 1, 1, G, 1)
                td_target_labels = self.target_critics.raw_vals_to_labels(td_target)
                td_target_labels = repeat(
                    td_target_labels, f"b l 1 g bins -> b l {C} g bins"
                )
                assert td_target_labels.shape == (B, L - 1, C, G, Bins)

            #################
            ## Critic Loss ##
            #################
            s_a_g = (s_rep, a_buffer.unsqueeze(0))
            q_s_a_g = self.critics(*s_a_g, log_dict=active_log_dict) # Q(s, a)
            assert q_s_a_g.probs.shape == (1, B, L, C, G, Bins)
            # mean squared bellman error --> cross entropy w/ bin classification labels
            critic_loss = F.cross_entropy(
                rearrange(q_s_a_g.logits[0, :, :-1, ...], "b l c g u -> (b l c g) u"),
                rearrange(td_target_labels, "b l c g u -> (b l c g) u"),
                reduction="none",
            )
            critic_loss = rearrange(
                critic_loss, "(b l c g) -> b l c g 1", b=B, l=L - 1, c=C, g=G
            )
            assert critic_loss.shape == (B, L - 1, C, G, 1)
            scalar_q_s_a_g = self.critics.bin_dist_to_raw_vals(q_s_a_g).squeeze(0)
            if log_step:
                td_stats = self._td_stats(
                    critic_mask,
                    self.popart.normalize_values(scalar_q_s_a_g)[:, :-1, ...],
                    scalar_q_s_a_g[:, :-1, ...],
                    r=r,
                    d=d,
                    td_target=td_target,
                    raw_q_bins=q_s_a_g.probs[0, :, :-1],
                )
                popart_stats = self._popart_stats()
                self.update_info.update(td_stats | popart_stats)

        actor_loss = 0.0
        K_a = self.num_actions_for_value_in_actor_loss
        if self.offline_coeff > 0:
            #####################################################
            ## "Offline" (Advantage Weighted/Filtered BC) Loss ##
            #####################################################
            if not self.fake_filter:
                # f(A(s, a))
                with torch.no_grad():
                    a_agent = a_dist.sample((K_a,))
                    if exact:
                        # Exact V(s) = sum_a pi(a|s) mean_C Q(s, a) over every one-hot action. The K_a draw above is kept
                        # (and unused) so the RNG stream matches the four-draw path exactly.
                        probs = a_dist.probs
                        D = probs.shape[-1]
                        assert probs.shape == (B, L, G, D)
                        eye = torch.eye(D, device=probs.device, dtype=a_agent.dtype).reshape(D, 1, 1, 1, D).expand(D, B, L, G, D)
                        q_all = self.critics.bin_dist_to_raw_vals(self.critics(s_rep.detach(), eye))
                        assert q_all.shape == (D, B, L, C, G, 1)
                        v_s = (rearrange(probs, "b l g d -> d b l g 1").to(q_all.dtype) * q_all.mean(3)).sum(0)
                        assert v_s.shape == (B, L, G, 1)
                        advantage_s_a = scalar_q_s_a_g.mean(2) - v_s
                    else:
                        q_s_a_agent = self.critics(s_rep.detach(), a_agent)
                        assert q_s_a_agent.probs.shape == (K_a, B, L, C, G, Bins)
                        # mean over actions and critic ensemble
                        val_s = self.critics.bin_dist_to_raw_vals(q_s_a_agent)
                        assert val_s.shape == (K_a, B, L, C, G, 1)
                        # A(s, a) = Q(s, a) - V(s) = mean_over_critics(Q(s, a)) - mean_over_critics(mean_over_actions(Q(s, a ~ pi)))
                        advantage_s_a = scalar_q_s_a_g.mean(2) - val_s.mean((0, 3))
                    assert advantage_s_a.shape == (B, L, G, 1)
                    filter_ = self.fbc_filter_func(advantage_s_a)[:, :-1, ...].float()
                    binary_filter_ = binary_filter(advantage_s_a)[:, :-1, ...].float()
            else:
                # Behavior Cloning (f(A(s, a)) = 1)
                filter_ = binary_filter_ = torch.ones(
                    (B, L - 1, G, 1), dtype=torch.float32, device=s_rep.device
                )
            # log pi(a | s)
            if self.discrete:
                logp_a = a_dist.log_prob(a_buffer).unsqueeze(-1)
            elif self.multibinary:
                logp_a = a_dist.log_prob(a_buffer).mean(-1, keepdim=True)
            else:
                logp_a = a_dist.log_prob(a_buffer).sum(-1, keepdim=True)
            # throw away last action that was a duplicate
            logp_a = logp_a[:, :-1, ...]
            actor_loss += self.offline_coeff * -(filter_.detach() * logp_a)
            if log_step:
                filter_stats = self._filter_stats(actor_mask, logp_a, filter_)
                self.update_info.update(filter_stats)

        if self.online_coeff > 0:
            #########################
            ## "Online" (DPG) Loss ##
            #########################
            # TODO: possible to recycle this q_val for the FBC loss above, as is done in Agent.
            # For now, only call rsample when specifically using online_coeff > 0 (since it's usually turned off)
            assert self.actor.actions_differentiable, "online-style actor loss is not compatible with action distribution"
            a_agent_dpg = torch.stack([a_dist.rsample() for _ in range(K_a)], dim=0)
            q_s_a_agent = self.maximized_critics(s_rep.detach(), a_agent_dpg)
            q_s_a_agent = self.popart.normalize_values(
                self.maximized_critics.bin_dist_to_raw_vals(q_s_a_agent).mean(0).min(2).values
            )
            actor_loss += self.online_coeff * -(q_s_a_agent[:, :-1, ...])
        

        return self._compute_loss(
            batch=batch,
            actor_loss=actor_loss,
            critic_loss=critic_loss,
            state_mask=state_mask,
        )

    def forward(self, batch: Batch, log_step: bool) -> torch.Tensor:
        if not self._checkpoint_loaded:
            return self._multitask_forward(batch, log_step)

        delta_log = None
        auxiliary = self.use_is_correction or self.bc_coeff != 0.0 or log_step
        if auxiliary:
            # --- Prepare action buffer (mirrors parent) ---
            a = batch.actions
            a = a.clamp(0, 1.0) if self.discrete else a.clamp(-1.0, 1.0)
            G = len(self.gammas)
            a_buffer = F.pad(a, (0, 0, 0, 1), "replicate")
            a_buffer = repeat(a_buffer, f"b l a -> b l {G} a")

            # --- Frozen base model forward (pi_base) ---
            with torch.no_grad():
                o_base = self._base_tstep_encoder(obs=batch.obs, rl2s=batch.rl2s)
                s_rep_base, _ = self._base_traj_encoder(
                    seq=o_base, time_idxs=batch.time_idxs, hidden_state=None
                )
                logp_base = self._compute_log_probs(
                    self._base_actor, s_rep_base, a_buffer, obs=batch.obs
                )

            # --- BC actor forward (pi_data, trainable head on frozen repr) ---
            logp_data = self._compute_log_probs(
                self._bc_actor, s_rep_base.detach(), a_buffer, obs=batch.obs
            )

            # --- IS correction (optional) ---
            if self.use_is_correction:
                delta_log = logp_base - logp_data.detach()
                self.fbc_filter_func.set_delta_log(delta_log)

        # --- Sequence-level filter mask ---
        if self.fbc_filter_func.seq_enabled:
            seq_mask = (~(batch.rl2s == self.pad_val).all(-1, keepdim=True)).bool()
            self.fbc_filter_func.set_seq_mask(seq_mask)

        # --- Standard MultiTaskAgent forward ---
        total_loss = self._multitask_forward(batch, log_step)

        if auxiliary:
            # --- Auxiliary BC loss for _bc_actor (1:1 with parent masking) ---
            bc_loss_elems = -logp_data[:, :-1, ...]
            state_mask = (~(batch.rl2s == self.pad_val).all(-1, keepdim=True)).bool()[
                :, 1:, ...
            ]
            bc_mask = repeat(state_mask, f"b l 1 -> b l {G} 1")
            bc_mask = self.edit_actor_mask(batch, bc_loss_elems, bc_mask)
            bc_loss = amago.utils.masked_avg(bc_loss_elems, bc_mask)

            total_loss = total_loss + self.bc_coeff * bc_loss

        else:
            # Preserve zero BC gradients, AdamW decay and optimizer resume state.
            # Omitting these parameters would change grad=None into a new recipe.
            total_loss = total_loss + sum(
                p.reshape(-1)[0] * 0.0 for p in self._bc_actor.parameters() if p.requires_grad
            )

        if log_step:
            self.update_info["BC Loss"] = bc_loss.detach()
            self.update_info["Log Pi Base (mean)"] = logp_base.mean().detach()
            self.update_info["Log Pi Data (mean)"] = logp_data.mean().detach()
            f = self.fbc_filter_func
            if f.seq_enabled and f._seq_last_weights is not None:
                sw = f._seq_last_weights
                sp = f._seq_last_percentiles
                self.update_info["Seq Filter Weight (mean)"] = sw.mean()
                self.update_info["Seq Filter Weight (min)"] = sw.min()
                self.update_info["Seq Filter Weight (std)"] = sw.std()
                self.update_info["Seq Filter Percentile (mean)"] = sp.mean()
                self.update_info["Seq Filter Effective Floor"] = f._seq_last_eff_floor
                self.update_info["Seq Filter Buffer Size"] = float(len(f._seq_buffer))
                buf = f._seq_sorted_buf()
                n = len(buf)
                if n > 1:
                    self.update_info["Seq Filter Adv @ p_low"] = buf[
                        min(int(n * f._seq_p_low), n - 1)
                    ]
                    self.update_info["Seq Filter Adv @ p_full"] = buf[
                        min(int(n * f._seq_p_full), n - 1)
                    ]
            if delta_log is not None:
                dl = delta_log.detach()
                dl_clipped = torch.clamp(
                    dl,
                    -self.fbc_filter_func.clip_delta,
                    self.fbc_filter_func.clip_delta,
                )
                self.update_info["IS Delta Log (mean)"] = dl.mean()
                self.update_info["IS Delta Log (std)"] = dl.std()
                self.update_info["IS Delta Log Clipped (mean)"] = dl_clipped.mean()
                self.update_info["IS Delta Log Clipped (std)"] = dl_clipped.std()
                pct_clipped = (
                    (dl.abs() > self.fbc_filter_func.clip_delta).float().mean()
                )
                self.update_info["IS Pct Clipped"] = pct_clipped
                self.update_info["IS Ratio (mean)"] = torch.exp(dl_clipped).mean()
                self.update_info["IS Ratio (std)"] = torch.exp(dl_clipped).std()

        return total_loss
