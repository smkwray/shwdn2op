"""Synthetic tests for the uu_actor_ensemble_v1 mixture hook (no checkpoint; a native preflight covers the real models)."""
import contextlib
from concurrent.futures import Future
from types import SimpleNamespace
import unittest

import torch

import actor_ensemble as ae
from batched_inference import Batcher

A = "a" * 64
B = "b" * 64


def member(sha, name="m"):
    return {"name": name, "path": f"/x/{name}.pt", "epoch": 1, "sha256": sha, "policyId": f"metamon:UUFinetuned:{name}:1"}


class FakeComponent:
    """A component whose distribution is fixed per call and whose cache counts its own forwards."""
    def __init__(self, probs):
        self.probs, self.device = torch.tensor(probs, dtype=torch.float32), torch.device("cpu")
        self.calls = []
        self.policy = SimpleNamespace(traj_encoder=SimpleNamespace(init_hidden_state=lambda n, d: 0), get_actions=self.get_actions)

    def get_actions(self, obs, rl2s, time_idxs, hidden_state, sample):
        assert sample is False and obs["x"].shape[0] == 1
        self.calls.append((float(obs["x"][0]), hidden_state))
        self.last_dist = SimpleNamespace(probs=self.probs.reshape(1, 1, 1, -1))
        return None, hidden_state + 1


class TestMixture(unittest.TestCase):
    def test_mixture_is_arithmetic_not_a_product_of_experts(self):
        # E3 used a log-mean; this experiment must keep mass on an action only one member likes.
        p, q = torch.tensor([0.9, 0.1, 0.0]), torch.tensor([0.0, 0.1, 0.9])
        m = ae.mixture([p, q])
        self.assertTrue(torch.allclose(m, torch.tensor([0.45, 0.1, 0.45])))
        self.assertAlmostEqual(float(m.sum()), 1.0, places=6)

    def test_action_illegal_for_every_member_stays_zero(self):
        m = ae.mixture([torch.tensor([0.5, 0.5, 0.0]), torch.tensor([0.2, 0.8, 0.0])])
        self.assertEqual(float(m[2]), 0.0)

    def test_baseline_rows_in_a_shared_batch_are_untouched(self):
        # G0 (B0 arm) and the ensemble share the e34 batcher; B0 must keep e34's probabilities bit for bit.
        c1, c2 = FakeComponent([1., 0., 0.]), FakeComponent([0., 0., 1.])
        b0, ens = SimpleNamespace(), SimpleNamespace(actor_ensemble=[c1, c2])
        e34 = torch.tensor([[[[0.2, 0.3, 0.5]]], [[[0.6, 0.3, 0.1]]]])
        obs = {"x": torch.tensor([[7.], [8.]])}
        out = ae.ensemble_probabilities([b0, ens], obs, torch.zeros(2, 1), torch.zeros(2, 1), e34)
        self.assertTrue(torch.equal(out[0], e34[0]))
        self.assertTrue(torch.allclose(out[1, 0, 0], torch.tensor([0.5, 0., 0.5])))
        self.assertEqual([x for x, _ in c1.calls], [8.0])  # components saw only the ensemble client's row
        self.assertFalse(hasattr(b0, "ensemble_hidden"))

    def test_each_client_keeps_its_own_component_caches(self):
        # Two games on one server must never share recurrent state.
        c1, c2 = FakeComponent([1., 0.]), FakeComponent([0., 1.])
        g1, g2 = SimpleNamespace(actor_ensemble=[c1, c2]), SimpleNamespace(actor_ensemble=[c1, c2])
        step = lambda owner: ae.component_probabilities(owner, {"x": torch.tensor([[0.]])}, torch.zeros(1, 1), torch.zeros(1, 1))
        step(g1); step(g1); step(g2)
        self.assertEqual(g1.ensemble_hidden, [2, 2])
        self.assertEqual(g2.ensemble_hidden, [1, 1])
        self.assertEqual([h for _, h in c1.calls], [0, 1, 0])


def hidden(value=0.):
    return SimpleNamespace(key_cache=SimpleNamespace(data=torch.full((1, 1, 2), value)),
                           val_cache=SimpleNamespace(data=torch.full((1, 1, 2), value)), seq_lens=torch.tensor([int(value)]))


class FakeBase:
    """The shared e34 base: probabilities follow each row's input; every forward is recorded with the rows it saw."""
    def __init__(self, device="cpu"):
        self.forwards = []
        self.experiment = SimpleNamespace(DEVICE=torch.device(device), caster=contextlib.nullcontext, compiledFlex=False)
        dist = SimpleNamespace(forward=lambda vec, *a, **k: vec)
        self.policy = SimpleNamespace(actor=SimpleNamespace(policy_dist=dist, out=torch.nn.Identity()), get_actions=self.get_actions)

    @staticmethod
    def distribution(x):
        return torch.softmax(torch.stack([x, 2 * x, -x], -1), -1).reshape(-1, 1, 1, 3)

    def get_actions(self, *, obs, rl2s, time_idxs, hidden_state, sample):
        x = obs["x"][:, 0]
        self.forwards.append([float(v) for v in x])
        self.last_dist = SimpleNamespace(probs=self.distribution(x))
        hidden_state.key_cache.data += 1; hidden_state.val_cache.data += 1; hidden_state.seq_lens += 1
        return None, hidden_state


class Seat:
    def __init__(self, seed, members=None):
        self.generator = torch.Generator().manual_seed(seed)
        if members is not None:self.actor_ensemble = members


class BatcherRouting(unittest.TestCase):
    """An ensemble decision needs its members only. Running the e34 base on it too was a third network pass per
    ensemble decision (about a quarter of the neural work of an ensemble-versus-e34 game) whose output was discarded.
    Skipping it must leave every distribution, seeded draw and recurrent state the client uses unchanged."""

    def run_batch(self, seats, xs, base=None):
        base = base or FakeBase()
        batcher = Batcher(base, max_batch=8)
        jobs = [(seat, {"obs": {"x": torch.tensor([[x]])}, "rl2s": torch.zeros(1, 1, 2), "time_idxs": torch.zeros(1, 1, 1),
                        "hidden_state": hidden()}, Future()) for seat, x in zip(seats, xs)]
        batcher._forward(jobs)
        return base, jobs

    def members(self):
        return [FakeComponent([0.7, 0.2, 0.1]), FakeComponent([0.1, 0.3, 0.6])]

    def test_a_mixed_batch_runs_the_base_on_e34_rows_only(self):
        members = self.members()
        base, jobs = self.run_batch([Seat(1), Seat(2, members), Seat(3)], [0.5, 0.75, -0.25])
        self.assertEqual(base.forwards, [[0.5, -0.25]])
        self.assertEqual([x for x, _ in members[0].calls], [0.75])

    def test_an_all_ensemble_batch_makes_no_base_forward(self):
        base, _ = self.run_batch([Seat(1, self.members()), Seat(2, self.members())], [0.1, 0.2])
        self.assertEqual(base.forwards, [])

    def test_distributions_and_seeded_draws_match_the_reference_computation(self):
        # e34 rows get the base distribution of their own input, ensemble rows the arithmetic member mean, and each
        # client draws from its own generator exactly as a lone client would.
        seats, xs = [Seat(11), Seat(12, self.members()), Seat(13)], [0.5, 0.75, -0.25]
        _, jobs = self.run_batch(seats, xs)
        mix = torch.tensor([0.4, 0.25, 0.35]).reshape(1, 1, 1, 3)
        expected = [FakeBase.distribution(torch.tensor([0.5])), mix, FakeBase.distribution(torch.tensor([-0.25]))]
        for (seat, _, future), want, seed in zip(jobs, expected, (11, 12, 13)):
            self.assertTrue(torch.allclose(seat.last_dist.probs, want, atol=1e-7, rtol=0))
            draw = torch.multinomial(seat.last_dist.probs.reshape(-1, 3), 1, generator=torch.Generator().manual_seed(seed))
            self.assertEqual(int(future.result()[0].item()), int(draw[-1].item()))
        self.assertEqual(seats[1].last_dist.probs.dtype, torch.float32)

    def test_recurrent_state_advances_only_where_it_is_read(self):
        members = self.members()
        _, jobs = self.run_batch([Seat(1), Seat(2, members)], [0.3, 0.6])
        (e34, x0, f0), (ens, x1, f1) = jobs
        self.assertEqual(float(x0["hidden_state"].key_cache.data[0, 0, 0]), 1.)   # base cache advanced once
        self.assertIs(f0.result()[1], x0["hidden_state"])
        self.assertEqual(float(x1["hidden_state"].key_cache.data[0, 0, 0]), 0.)   # never read for an ensemble client
        self.assertEqual(ens.ensemble_hidden, [1, 1])                             # each member advanced once

    def test_the_ensemble_refuses_hooks_and_a_non_cpu_base(self):
        with self.assertRaises(ValueError):
            seat = Seat(1, self.members()); seat.temperature = 0.5
            self.run_batch([seat], [0.1])
        with self.assertRaises(ValueError):
            self.run_batch([Seat(1, self.members())], [0.1], base=FakeBase("cuda"))


class TestIdentity(unittest.TestCase):
    def test_members_validated(self):
        with self.assertRaises(ValueError):ae.check_members([member(A)])  # one member is not an ensemble
        with self.assertRaises(ValueError):ae.check_members([member(A, "x"), member(A, "y")])  # duplicate weights
        with self.assertRaises(ValueError):ae.check_members([dict(member(A), extra=1), member(B)])
        self.assertEqual(len(ae.check_members([member(A, "x"), member(B, "y")])), 2)

    def test_policy_id_binds_rule_and_ordered_members(self):
        ab, ba = [member(A, "x"), member(B, "y")], [member(B, "y"), member(A, "x")]
        self.assertRegex(ae.policy_id(ab), r"^metamon:ActorEnsemble:uu_actor_ensemble_v1:[0-9a-f]{16}$")
        self.assertNotEqual(ae.policy_id(ab), ae.policy_id(ba))
        self.assertNotEqual(ae.typed_identity(["1", "2"]), ae.typed_identity(["2", "1"]))
        # The typed identity carries the rule, so a log-mean mixture of the same members could never share it.
        original = ae.RULE
        try:
            ae.RULE = "log-mean"
            other = ae.typed_identity(["1", "2"])
        finally:
            ae.RULE = original
        self.assertNotEqual(other, ae.typed_identity(["1", "2"]))


if __name__ == "__main__":
    unittest.main()
