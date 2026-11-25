"""uu_switch_tera_offsets_v2 contract on the fork's seeded public-simulator streams (no checkpoint needed).

Why it matters: the screen compares e34 with e34 whose sampling shifts mass toward or away from voluntary switches and
tera. If an offset reached a move, a forced switch or an illegal action, changed the legal mask, leaked into another
client sharing the batch, or were on by default, the screen would measure a different change, or the live advisor and
running cohorts would silently change. Action type must come from the legal structure, never a fixed slot identity.
"""
import contextlib
import gzip
import json
import logging
from pathlib import Path
import re
import tempfile
from concurrent.futures import Future
from types import SimpleNamespace
import unittest
import warnings

import gate_inputs

warnings.filterwarnings("ignore")

import torch  # noqa: E402

import candidate_worker  # noqa: E402
import switch_tera_offsets as sto  # noqa: E402
from batched_inference import Batcher  # noqa: E402
from metamon.env.metamon_battle import MetamonBackendBattle  # noqa: E402
from metamon.interface import UniversalAction, UniversalState  # noqa: E402
from metamon.rl.metamon_to_amago import MetamonDiscrete  # noqa: E402
from metamon.rl.pretrained import Kakuna  # noqa: E402
from poke_env.environment.pokemon import Pokemon  # noqa: E402

FIXTURE = Path(candidate_worker.__file__).resolve().parents[2] / "vendor/metamon/tests/streams.json.gz"
SEAT = Path(candidate_worker.__file__).resolve().parent / "candidate_seat.ts"
MODEL = Kakuna()


def decisions(frames, side):
    """Actionable (state, executed order types, legal) triples in the worker's parse order (types taken at decision time)."""
    battle = MetamonBackendBattle("battle-gen9uu-offline", "Offline " + side, logging.getLogger("offsets"), False, 9)
    for data in frames:
        request = None
        for line in data.split("\n"):
            if not line:continue
            kind = line.split("|", 2)[1]
            if kind == "request":request = json.loads(line[9:])
            battle.parse_message(line.split("|"))
            if kind == "request":battle.parse_request(request)
            elif kind == "turn":battle._mm_battle.turnlist = battle._mm_battle.turnlist[-2:]
        if not request or request.get("wait") or request.get("teamPreview"):continue
        state = UniversalState.from_Battle(battle)
        legal = sorted(MODEL.action_space.action_to_agent_output(state, a)
                       for a in UniversalAction.definitely_valid_actions(state, battle))
        orders = {i: UniversalAction.action_idx_to_BattleOrder(battle, i) for i in legal}
        yield state, {i: (isinstance(o.order, Pokemon), bool(o.terastallize)) for i, o in orders.items()}, legal


def illegal_of(legal):
    mask = torch.ones(13, dtype=torch.bool); mask[legal] = False
    return mask


def masked_logits(legal, seed, gammas=3):
    raw = torch.randn((1, 1, gammas, 13), generator=torch.Generator().manual_seed(seed))
    return raw.masked_fill(illegal_of(legal).reshape(1, 1, 1, 13), -float("inf"))


@gate_inputs.needs_data
class Types(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        streams = json.loads(gzip.decompress(FIXTURE.read_bytes()))
        cls.rows = [row for s in streams for side in ("p1", "p2") for row in decisions(s["frames"][side], side)]

    def test_action_space_is_the_13_index_layout(self):
        self.assertEqual((type(MODEL.action_space).__name__, MODEL.action_space.gym_space.n), ("DefaultActionSpace", 13))

    def test_types_come_from_the_legal_structure_and_match_the_executed_order(self):
        counts = dict(voluntary=0, forced=0, tera=0)
        for state, types, legal in self.rows:
            self.assertEqual(sorted(types), legal)
            for i, (switch_order, tera_order) in types.items():
                self.assertEqual(switch_order, 4 <= i <= 8, i)
                self.assertEqual(tera_order, i >= 9, i)
            switch, tera = sto.type_masks(illegal_of(legal))
            nonswitch = [i for i in legal if not 4 <= i <= 8]
            self.assertEqual(switch.nonzero().flatten().tolist(), [i for i in legal if 4 <= i <= 8] if nonswitch else [])
            self.assertEqual(tera.nonzero().flatten().tolist(), [i for i in legal if i >= 9])
            if state.forced_switch:
                self.assertFalse(nonswitch); self.assertFalse(switch.any()); counts["forced"] += 1
            elif any(4 <= i <= 8 for i in legal):
                counts["voluntary"] += 1
            if tera.any():
                self.assertTrue(state.can_tera); counts["tera"] += 1
        self.assertTrue(all(counts[k] > 0 for k in ("voluntary", "forced", "tera")), counts)

    def test_zero_is_byte_identical_and_offsets_touch_only_legal_switch_or_tera(self):
        dist = MetamonDiscrete(13)
        checked = 0
        for k, (state, _, legal) in enumerate(self.rows[:400]):
            illegal = illegal_of(legal).reshape(1, 1, 13)
            logits = masked_logits(legal, k)
            base = dist(logits).probs
            zero = sto.offset_probabilities(dist, logits, illegal, [(0., 0.)], base)
            self.assertEqual(zero.numpy().tobytes(), dist(logits).probs.numpy().tobytes())
            self.assertEqual(sto.adjust_logits(logits, illegal, (0., 0.)).numpy().tobytes(), logits.numpy().tobytes())
            switch, tera = sto.type_masks(illegal[0, 0])
            for pair in sto.settings():
                out = sto.adjust_logits(logits, illegal, pair)
                expected = switch * pair[0] + tera * pair[1]
                diff = (out - logits).nan_to_num(0.)[0, 0]
                for g in range(3):torch.testing.assert_close(diff[g], expected.float(), rtol=0, atol=1e-6)
                self.assertTrue(torch.isneginf(out[..., illegal[0, 0]]).all())
                self.assertTrue(torch.isfinite(out[..., ~illegal[0, 0]]).all())
                q = sto.offset_probabilities(dist, logits, illegal, [pair], base)
                if state.forced_switch or not (switch.any() or tera.any()):
                    self.assertEqual(q.numpy().tobytes(), base.numpy().tobytes())
                # The illegal entries keep one shared clip floor: the legal-only conditional is unchanged in support.
                floor = q[..., illegal[0, 0]]
                if floor.numel():self.assertTrue(torch.equal(floor, floor[..., :1].expand_as(floor)))
                checked += 1
        self.assertGreater(checked, 1000)


class Owner:
    def __init__(self, seed, offsets=None):
        self.generator = torch.Generator().manual_seed(seed)
        if offsets is not None:self.logit_offsets = offsets


def fake_base(dist, logits):
    base = SimpleNamespace(experiment=SimpleNamespace(DEVICE=torch.device("cpu"), caster=contextlib.nullcontext, compiledFlex=False))
    def get_actions(*, obs, rl2s, time_idxs, hidden_state, sample):
        rows = logits[:obs["illegal_actions"].shape[0]]
        masked = rows.masked_fill(obs["illegal_actions"].unsqueeze(-2), -float("inf"))
        base.last_dist = base.policy.actor.policy_dist(masked)
        return None, hidden_state
    base.policy = SimpleNamespace(actor=SimpleNamespace(policy_dist=dist, out=torch.nn.Identity()), get_actions=get_actions)
    return base


def hidden():
    return SimpleNamespace(key_cache=SimpleNamespace(data=torch.zeros(1, 1, 1)), val_cache=SimpleNamespace(data=torch.zeros(1, 1, 1)),
                           seq_lens=torch.zeros(1))


class BatcherHook(unittest.TestCase):
    def run_batch(self, owners, legal):
        dist = MetamonDiscrete(13)
        logits = torch.randn((1, 1, 3, 13), generator=torch.Generator().manual_seed(5)).expand(len(owners), 1, 3, 13).clone()
        batcher = Batcher(fake_base(dist, logits), max_batch=8)
        jobs = []
        for owner in owners:
            inputs = {"obs": {"illegal_actions": illegal_of(legal).reshape(1, 1, 13)}, "rl2s": torch.zeros(1, 1, 2),
                      "time_idxs": torch.zeros(1, 1, 1, dtype=torch.int64), "hidden_state": hidden()}
            jobs.append((owner, inputs, Future()))
        batcher.forward(jobs)
        return [(o.last_dist.probs, int(f.result()[0].item())) for o, _, f in jobs], logits, dist

    def test_offsets_apply_per_client_and_zero_matches_e34(self):
        legal = [0, 1, 2, 3, 4, 5, 9, 10, 11, 12]
        (plain, a), (zero, b), (on, c) = self.run_batch([Owner(7), Owner(7, (0., 0.)), Owner(7, (0.25, -0.25))], legal)[0]
        alone = self.run_batch([Owner(7)], legal)[0][0]
        self.assertEqual(plain.numpy().tobytes(), zero.numpy().tobytes())
        self.assertEqual(plain.numpy().tobytes(), alone[0].numpy().tobytes())
        self.assertEqual((a, b), (alone[1], alone[1]))
        self.assertFalse(torch.equal(plain, on))
        g = torch.Generator().manual_seed(7)
        self.assertEqual(sto.draw(plain, g), a)

    def test_offset_client_matches_the_replay_computation(self):
        legal = [0, 1, 4, 5, 6, 9, 10]
        owners = [Owner(3, (-0.25, 0.25))]
        (probs, action), = self.run_batch(owners, legal)[0]
        dist = MetamonDiscrete(13)
        logits = torch.randn((1, 1, 3, 13), generator=torch.Generator().manual_seed(5))
        masked = logits.masked_fill(illegal_of(legal).reshape(1, 1, 1, 13), -float("inf"))
        expected = dist(sto.adjust_logits(masked, illegal_of(legal).reshape(1, 1, 13), (-0.25, 0.25))).probs
        self.assertEqual(probs.numpy().tobytes(), expected.numpy().tobytes())
        self.assertEqual(sto.draw(expected, torch.Generator().manual_seed(3)), action)

    def test_forced_switch_is_untouched(self):
        legal = [4, 5, 7]
        (plain, a), (on, b) = self.run_batch([Owner(9), Owner(9, (0.25, 0.25))], legal)[0]
        self.assertEqual(plain.numpy().tobytes(), on.numpy().tobytes())
        self.assertEqual(a, b)


class Members(unittest.TestCase):
    def test_member_is_opt_in_grid_and_identity_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy_epoch_34.pt"; path.write_bytes(b"x")
            original = candidate_worker.digest
            candidate_worker.digest = lambda p: candidate_worker.BASE_SHA
            try:
                base = {"name": "G0", "path": str(path), "epoch": 34, "sha256": candidate_worker.BASE_SHA,
                        "policyId": "metamon:Kakuna:epoch34"}
                rows = [dict(base)] + [{**base, "name": sto.member_name(s, t), "policyId": sto.policy_id(s, t),
                                        "logitOffsets": {"switch": s, "tera": t}} for s, t in sto.settings()]
                self.assertEqual(len(candidate_worker.validate_members(json.loads(json.dumps(rows)), path)), len(rows))
                good = rows[1]
                s0 = good["logitOffsets"]["switch"]
                for bad in ({**good, "policyId": "metamon:Kakuna:epoch34"}, {**good, "logitOffsets": {"switch": 0., "tera": 0.}},
                            {**good, "logitOffsets": {"switch": 0.3, "tera": 0.}}, {**good, "logitOffsets": {"switch": s0}},
                            {**good, "logitOffsets": {"switch": s0, "tera": 0}},
                            {**good, "observationAlias": "uu_format_alias_v1"}, {**good, "sampler": "e3_common"},
                            {**base, "name": "X1", "policyId": good["policyId"]}):
                    with self.assertRaises(ValueError):
                        candidate_worker.validate_members([dict(base), bad], path)
            finally:
                candidate_worker.digest = original

    def test_install_ids_and_seat_pattern(self):
        policy = SimpleNamespace(temperature=1.)
        pair = sto.settings()[0]
        value = dict(zip(("switch", "tera"), pair))
        self.assertEqual(sto.install(policy, value).logit_offsets, pair)
        for bad in (policy, SimpleNamespace(temperature=0.5)):
            with self.assertRaises(ValueError):sto.install(bad, value)
        pattern = re.search(r"if \(!/(.+)/\.test\(launch\.policyId\)\)", SEAT.read_text())[1]
        ids = [sto.policy_id(*p) for p in sto.settings()]
        n = (len(sto.GRID["switch"]) * len(sto.GRID["tera"])) - 1
        self.assertEqual(len(set(ids)), n)
        self.assertEqual(len({sto.member_name(*p) for p in sto.settings()}), n)
        for i in ids:self.assertRegex(i, pattern)
        self.assertNotRegex(sto.policy_id(0.3, 0.), pattern)  # off-grid ids never reach a seat
        self.assertNotRegex("metamon:Kakuna:epoch34+uu_switch_tera_offsets_v1:s+0.25:t+0.00", pattern)
        self.assertEqual(sto.policy_id(pair[0], pair[1]), f"metamon:Kakuna:epoch34+uu_switch_tera_offsets_v2:s{pair[0]:+.2f}:t{pair[1]:+.2f}")


class Rules(unittest.TestCase):
    def test_winner_rule(self):
        row = lambda s, t, m, v=True: {"name": sto.member_name(s, t), "offsets": {"switch": s, "tera": t}, "pairedMean": m, "valid": v}
        self.assertEqual(sto.winner([row(0.25, 0.25, .05), row(0.25, 0., .05), row(-0.25, 0., .06, False)]), "SpTz")
        self.assertEqual(sto.winner([row(-0.25, 0., .05), row(0.25, 0., .05)]), "SmTz")
        self.assertIsNone(sto.winner([row(0.25, 0., .1, False)]))

    def test_diagnostics_count_switch_backs_hazards_and_forced_switches(self):
        def obs(legal):
            return {"illegal_actions": {"dtype": "bool", "data": illegal_of(legal).reshape(1, 1, 13).tolist()}}
        def mon(name, hp=1.):
            return {"name": name, "hp_pct": hp}
        def state(active, conditions="noconditions", bench=()):
            return {"player_active_pokemon": mon(active), "player_conditions": conditions, "available_switches": list(bench)}
        steps = [(state("a", "stealthrock", [mon("b", 1.)]), [0, 1, 4], 4),   # voluntary a->b into rocks
                 (state("b", bench=[mon("a")]), [0, 4], 4),                    # voluntary b->a: a switch-back
                 (state("a"), [0, 9], 9),                                      # tera
                 (state("a"), [4, 5], 5),                                      # forced switch: never voluntary
                 (state("c"), [0], 0)]
        steps[1][0]["player_active_pokemon"]["hp_pct"] = 0.875
        rows = []
        for st, legal, commit in steps:
            rows += [{"event": "state", "state": st}, {"event": "forward", "obs": obs(legal)}, {"event": "commit", "index": commit}]
        d = sto.pov_diagnostics(rows)
        self.assertEqual({k: d[k] for k in ("decisions", "voluntaryDecisions", "voluntarySwitches", "switchBacks",
                                            "hazardSwitchIns", "teraDecision")},
                         {"decisions": 5, "voluntaryDecisions": 4, "voluntarySwitches": 2, "switchBacks": 1,
                          "hazardSwitchIns": 1, "teraDecision": 2})
        self.assertAlmostEqual(d["hazardEntryHpLoss"], 0.125)
        base = {"switchBackRate": .01, "hazardEntryHpLossPerGame": .2}
        self.assertEqual(sto.veto({"switchBackRate": .035, "hazardEntryHpLossPerGame": .3}, base),
                         {"switchCycling": True, "hazardLosses": False})
        self.assertEqual(sto.veto({"switchBackRate": .015, "hazardEntryHpLossPerGame": .5}, base),
                         {"switchCycling": False, "hazardLosses": True})

    def test_reach_time_degeneracy_rule(self):
        # Why: a magnitude that only reaches by making e34 switch on most turns, re-switch right after switching, switch
        # into hazards, or never switch is excluded before any game; a modest shift must stay eligible.
        sums = dict.fromkeys(sto.MASS, 0.)
        probs = torch.zeros(13); probs[0], probs[4], probs[9] = .6, .3, .1
        sto.add_mass(sums, dict(voluntary=True, after=True, hazard=False, teraLegal=True), probs, 4)
        sto.add_mass(sums, dict(voluntary=True, after=False, hazard=True, teraLegal=False), probs, 0)
        r = sto.mass_rates(sums)
        self.assertAlmostEqual(r["V"], .3); self.assertAlmostEqual(r["A"], .3); self.assertAlmostEqual(r["H"], .3)
        self.assertAlmostEqual(r["teraMass"], .1)
        self.assertEqual((r["voluntaryExecRate"], r["afterExecRate"], r["hazardExecRate"], r["teraExecRate"]), (.5, 1., 0., 0.))
        base = {"V": .15, "A": .10, "H": .12}
        none = {"overSwitching": False, "switchLoops": False, "hazardSwitching": False, "switchSuppression": False}
        self.assertEqual(sto.degenerate({"V": .20, "A": .15, "H": .16}, base), none)
        self.assertEqual(sto.degenerate({"V": .31, "A": .26, "H": .27}, base), dict(none, overSwitching=True,
                         switchLoops=True, hazardSwitching=True))
        self.assertEqual(sto.degenerate({"V": .29, "A": .19, "H": .24}, base), none)  # 2x but under +0.15
        self.assertEqual(sto.degenerate({"V": .04, "A": .02, "H": .03}, base), dict(none, switchSuppression=True))
        self.assertFalse(sto.degenerate({"V": .06, "A": .02, "H": .03}, base)["switchSuppression"])


if __name__ == "__main__":
    unittest.main()
