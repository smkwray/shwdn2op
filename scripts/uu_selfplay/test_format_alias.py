"""uu_format_alias_v1 contract on the fork's seeded public-simulator streams (no checkpoint needed).

Why it matters: the screen compares e34 with e34-seeing-<gen9ou>. If the alias leaked into anything but
the format token (legal masks, other tokens, the env/preview/usage-stat format) or were on by default,
the screen would measure a different change, or the live advisor and running cohorts would silently change.
"""
import copy
import gzip
import json
import logging
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import warnings

import gate_inputs

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import candidate_worker  # noqa: E402
import format_alias  # noqa: E402
from batch_collect import progress_subset  # noqa: E402
from progress_eval import slots  # noqa: E402
from metamon.config import format_for_agent  # noqa: E402
from metamon.env.metamon_battle import MetamonBackendBattle  # noqa: E402
from metamon.interface import UniversalAction, UniversalState  # noqa: E402
from metamon.rl.metamon_to_amago import make_placeholder_env  # noqa: E402
from metamon.rl.pretrained import Kakuna  # noqa: E402
from metamon.tokenizer.tokenizer import PokemonTokenizer, get_tokenizer  # noqa: E402

FIXTURE = Path(candidate_worker.__file__).resolve().parents[2] / "vendor/metamon/tests/streams.json.gz"
MODEL = Kakuna()


def states(frames, side):
    """Actionable (state, legal) pairs in the worker's parse order."""
    battle = MetamonBackendBattle("battle-gen9uu-offline", "Offline " + side, logging.getLogger("alias"), False, 9)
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
        yield state, sorted(MODEL.action_space.action_to_agent_output(state, a)
                            for a in UniversalAction.definitely_valid_actions(state, battle))


def client():
    space = copy.deepcopy(MODEL.observation_space); space.reset()
    return SimpleNamespace(model=SimpleNamespace(observation_space=space))


class FormatAlias(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        streams = json.loads(gzip.decompress(FIXTURE.read_bytes()))
        cls.streams = [(s["frames"][side], side) for s in streams[:4] for side in ("p1", "p2")]

    def test_token_abort_conditions(self):
        ids = format_alias.check_tokens(get_tokenizer("DefaultObservationSpace-v1"))
        self.assertEqual(ids, {"actual": -1, "presented": 1454, "unknown": -1})
        self.assertEqual(MODEL.observation_space.tokenizer.name, "DefaultObservationSpace-v1")
        for tokens in ({"<gen9uu>": 0, "<gen9ou>": 1}, {"<blank>": 0}):
            with self.assertRaises(ValueError):
                format_alias.check_tokens(PokemonTokenizer().load_tokens(tokens))

    @gate_inputs.needs_data
    def test_disabled_is_byte_identical_enabled_changes_only_the_format_token(self):
        wrapper = make_placeholder_env(MODEL.observation_space, MODEL.action_space)
        checked = 0
        for frames, side in self.streams:
            reference, disabled, enabled = client(), client(), format_alias.install(client())
            for state, legal in states(frames, side):
                self.assertEqual(state.format, "gen9uu")
                ref = reference.model.observation_space.state_to_obs(state)
                off = disabled.model.observation_space.state_to_obs(state)
                on = enabled.model.observation_space.state_to_obs(state)
                for obs in (ref, off, on):wrapper.add_illegal_action_mask_to_obs(obs, {"legal_actions": legal})
                self.assertEqual(set(ref), set(off)); self.assertEqual(set(ref), set(on))
                for key in ref:
                    self.assertEqual(ref[key].tobytes(), off[key].tobytes(), key)
                np.testing.assert_array_equal(ref["illegal_actions"], on["illegal_actions"])
                self.assertEqual(np.flatnonzero(ref["text_tokens"] != on["text_tokens"]).tolist(), [0])
                self.assertEqual((int(ref["text_tokens"][0]), int(on["text_tokens"][0])), (-1, 1454))
                for key in set(ref) - {"text_tokens"}:
                    self.assertEqual(ref[key].tobytes(), on[key].tobytes(), key)
                checked += 1
        self.assertGreater(checked, 50)

    @gate_inputs.needs_data
    def test_untokenized_field_is_word_zero_and_other_format_paths_stay_uu(self):
        frames, side = self.streams[0]
        state, _ = next(states(frames, side))
        base = copy.deepcopy(MODEL.observation_space.base_obs_space); base.reset()
        aliased = format_alias.FormatAliasBase(copy.deepcopy(base))
        plain, on = base.state_to_obs(state)["text"].item().split(" "), aliased.state_to_obs(state)["text"].item().split(" ")
        self.assertEqual((plain[0], on[0]), ("<gen9uu>", "<gen9ou>"))
        self.assertEqual(plain[1:], on[1:])
        self.assertNotIn("<gen9uu>", plain[1:])
        self.assertEqual((format_for_agent("gen9uu"), state.agent_format), ("gen9uu", "gen9uu"))

    @gate_inputs.needs_data
    def test_refuses_other_formats_and_double_install(self):
        frames, side = self.streams[0]
        state, _ = next(states(frames, side))
        state.format = "gen9ou"
        with self.assertRaises(ValueError):
            format_alias.install(client()).model.observation_space.state_to_obs(state)
        with self.assertRaises(ValueError):
            format_alias.install(format_alias.install(client()))

    def test_member_is_opt_in_and_identity_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy_epoch_34.pt"; path.write_bytes(b"x")
            original = candidate_worker.digest
            candidate_worker.digest = lambda p: candidate_worker.BASE_SHA
            try:
                base = {"name": "G0", "path": str(path), "epoch": 34, "sha256": candidate_worker.BASE_SHA,
                        "policyId": "metamon:Kakuna:epoch34"}
                alias = {**base, "name": "A1", "policyId": format_alias.POLICY_ID, "observationAlias": format_alias.ALIAS_ID}
                rows = candidate_worker.validate_members([dict(base), dict(alias)], path)
                self.assertNotIn("observationAlias", rows[0])
                for bad in ({**alias, "policyId": "metamon:Kakuna:epoch34"}, {**alias, "observationAlias": "other"},
                            {**base, "name": "A1", "policyId": format_alias.POLICY_ID}):
                    with self.assertRaises(ValueError):
                        candidate_worker.validate_members([dict(base), bad], path)
            finally:
                candidate_worker.digest = original

    def test_block_subsets_must_be_registered_slots(self):
        panel = {"schema": "uu-progress-panel@1", "certification": False, "collection": [],
                 "excludedCertificationFamilies": [], "progress": [{"family": f"f{i}"} for i in range(4)]}
        registered = slots(panel, "A1", "G0", 7, 2)
        self.assertEqual(progress_subset(registered, registered[:3]), registered[:3])
        for bad in ([], registered[:1] * 2, [{**registered[0], "policySeed": 1}]):
            with self.assertRaises(ValueError):
                progress_subset(registered, bad)


class FakeClient:
    """Deterministic redraw stream with a real generator for coupling hashes."""
    def __init__(self, redraws):
        self.generator = torch.Generator().manual_seed(1)
        self.queue = list(redraws)

    def redraw(self, legal):
        torch.rand(1, generator=self.generator)
        return self.queue.pop(0)


class TraceAndEmulation(unittest.TestCase):
    def test_trace_leaves_actions_and_rng_untouched(self):
        policy = SimpleNamespace(generator=torch.Generator().manual_seed(3))
        def get_actions(**kw):
            policy.last_dist = SimpleNamespace(probs=torch.full((1, 1, 1, 13), 1 / 13))
            return torch.tensor([[[int(torch.randint(13, (1,), generator=policy.generator))]]]), "hidden"
        policy.policy = SimpleNamespace(get_actions=get_actions)
        policy.redraw = lambda legal: legal[0]
        policy.resolve_index = lambda choice: 4
        policy.commit = lambda choice: "committed"
        policy.propose = lambda battle, request, rechoose=False: ("proposed", rechoose)
        reference = torch.Generator().manual_seed(3)
        expected = int(torch.randint(13, (1,), generator=reference))
        with tempfile.TemporaryDirectory() as tmp:
            format_alias.install_trace(policy, Path(tmp) / "t/g-p1.jsonl", state=lambda battle: {"turn": battle})
            self.assertEqual(policy.propose(7, None), ("proposed", False))
            obs = {"text_tokens": torch.zeros((1, 1, 3), dtype=torch.int32)}
            action, hidden = policy.policy.get_actions(obs=obs, rl2s=torch.zeros(1, 1, 2), time_idxs=torch.zeros(1, 1, 1, dtype=torch.int64))
            self.assertEqual((int(action.item()), hidden), (expected, "hidden"))
            self.assertEqual(policy.redraw([5, 6]), 5)
            self.assertEqual(policy.propose(7, None, True), ("proposed", True))
            self.assertEqual(policy.commit("c"), "committed")
            policy.trace_stream.close()
            rows = [json.loads(x) for x in (Path(tmp) / "t/g-p1.jsonl").read_text().splitlines()]
        self.assertEqual([r["event"] for r in rows], ["state", "forward", "redraw", "commit"])
        self.assertEqual(rows[0]["state"], {"turn": 7})
        self.assertEqual(format_alias.decode(rows[1]["obs"]["text_tokens"]).dtype, torch.int32)
        step = format_alias.decisions(rows)[0]
        self.assertEqual((step["forward"]["action"], step["commit"]), (expected, 4))

    def test_live_path_and_emulation_follow_the_worker_rule(self):
        legal = [0, 1, 2]
        # Illegal first draw, legal redraw 2, simulator rejects 2 (trapped), rechoice gives 1.
        step = {"forward": {"action": 9}, "redraws": [{"legal": [2, 0, 1], "action": 2}, {"legal": [0, 1], "action": 1}]}
        proposals, rechoices, rejected = format_alias.live_path(step, legal)
        self.assertEqual((proposals, rejected, len(rechoices)), ([9, 2, 1], [2], 1))
        self.assertEqual(format_alias.emulate(FakeClient([2, 1]), 9, legal, rechoices, rejected)[0], 1)
        # A candidate whose redraw is a different, accepted choice stops before the live rechoice.
        self.assertEqual(format_alias.emulate(FakeClient([0, 1]), 9, legal, rechoices, rejected), (0, [9, 0]))
        # A legal, accepted first draw needs no redraw.
        self.assertEqual(format_alias.emulate(FakeClient([]), 1, legal, [], []), (1, [1]))
        with self.assertRaises(ValueError):
            format_alias.live_path({"forward": {"action": 9}, "redraws": []}, legal)


if __name__ == "__main__":
    unittest.main()
