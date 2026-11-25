"""The lead model's team-preview inputs, through the real decoder (MetamonBackendBattle.parse_request).

A cosmetic forme (Gastrodon-East, Minior-Violet, Vivillon-Icy Snow, ...) is a colour only. Showdown keeps it in the
request details while the decoder stores the dex entry's species, so the comparison used to fail ("team_unmatched"):
the live advisor silently fell back to a random lead and a harness that requires the prediction failed the game. Every
Gen 9 cosmetic forme must give exactly the inputs its base species gives, in the request's slot order.

    tmp/metamon-port/.venv/bin/python -m unittest scripts/metamon_port/test_lead_model.py
"""
import json
import logging
import os
from pathlib import Path
import sys
import unittest
import warnings

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(os.environ.get("SHWDN2OP_MLX_SOURCE", ROOT / "tmp/metamon-port/fork"))
DEX = SOURCE / "metamon/backend/showdown_dex/static/pokemon/gen9pokedex.json"
FILLERS = ["Blissey", "Skarmory", "Toxapex", "Garchomp", "Rotom-Wash", "Polteageist-Antique", "Minior-Meteor"]
OPPONENTS = ["Gastrodon-East", "Hippowdon", "Corviknight", "Clefable", "Heatran", "Volcarona"]


def request(details):
    mon = lambda d: {"ident": "p1: " + d.split("-")[0], "details": d + ", L80", "condition": "100/100", "active": False,
                     "stats": {"atk": 100, "def": 100, "spa": 100, "spd": 100, "spe": 100},
                     "moves": ["protect", "rest", "sleeptalk", "substitute"], "baseAbility": "pressure",
                     "item": "leftovers", "pokeball": "pokeball", "ability": "pressure", "teraType": "Normal",
                     "terastallized": ""}
    return {"teamPreview": True, "side": {"name": "me", "id": "p1", "pokemon": [mon(d) for d in details]}, "rqid": 1}


@unittest.skipUnless(DEX.exists(), f"pinned metamon fork not assembled at {SOURCE} (scripts/metamon_port/README.md)")
class PreviewInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter("ignore", SyntaxWarning)
        sys.path[:0] = [str(SOURCE), str(Path(__file__).parent)]
        import lead_model
        from metamon.env.metamon_battle import MetamonBackendBattle
        cls.lead_model, cls.Battle = lead_model, MetamonBackendBattle
        dex = json.loads(DEX.read_bytes())
        cls.cosmetic = [(entry["name"], f) for entry in dex.values() for f in entry.get("cosmeticFormes", [])]

    def inputs(self, details):
        battle = self.Battle("battle-gen9uu-1", "me", logging.getLogger("test"), False, 9)
        for line in (["", "player", "p1", "me", "1", ""], ["", "player", "p2", "op", "1", ""],
                     *(["", "poke", "p2", f"{o}, L80", ""] for o in OPPONENTS)):
            battle.parse_message(line)
        req = request(details)
        battle.parse_request(req)
        return self.lead_model.preview_inputs(battle, req)

    def test_every_gen9_cosmetic_forme_gives_its_base_species_inputs_in_request_slot_order(self):
        # 107 formes in the pinned dex, a superset of Showdown's 105 Gen 9 cosmeticFormes. The forme moves through all
        # six slots so a slot mix-up (a lead put on the wrong party member) cannot pass.
        self.assertGreaterEqual(len(self.cosmetic), 100)
        for n, (base, forme) in enumerate(self.cosmetic):
            fillers = [f for f in FILLERS if f.split("-")[0] != base.split("-")[0]][:5]
            slot = n % 6
            with self.subTest(forme=forme):
                as_forme = self.inputs(fillers[:slot] + [forme] + fillers[slot:])
                as_base = self.inputs(fillers[:slot] + [base] + fillers[slot:])
                self.assertIsNone(as_forme[2])
                self.assertEqual([p.name for p in as_forme[0]], [p.name for p in as_base[0]])
                self.assertEqual(sorted(as_forme[1]), sorted(as_base[1]))   # the decoder keeps the preview as a set

    def test_real_formes_stay_distinct_and_a_genuine_mismatch_is_still_refused(self):
        team, opponents, reason = self.inputs(["Rotom-Wash", "Minior-Meteor", "Polteageist-Antique", "Blissey",
                                               "Skarmory", "Gastrodon-East"])
        self.assertIsNone(reason)
        self.assertEqual([p.name for p in team][:3], ["rotomwash", "miniormeteor", "polteageistantique"])
        self.assertEqual(len(opponents), 6)
        battle = self.Battle("battle-gen9uu-1", "me", logging.getLogger("test"), False, 9)
        for line in (["", "player", "p1", "me", "1", ""], *(["", "poke", "p2", f"{o}, L80", ""] for o in OPPONENTS)):
            battle.parse_message(line)
        battle.parse_request(request(FILLERS[:6]))
        self.assertEqual(self.lead_model.preview_inputs(battle, request(FILLERS[:5] + ["Rotom-Heat"]))[2], "team_unmatched")

    def test_the_worker_maps_a_switch_to_every_gen9_cosmetic_forme_to_its_own_party_slot(self):
        # The pinned worker refused (official_action) any switch to a cosmetic-forme teammate, so the live advisor lost
        # sync at the first move of every game with one on our side.
        import importlib.util
        from poke_env.player import BattleOrder
        spec = importlib.util.spec_from_file_location("pinned_worker", ROOT / "scripts/metamon-worker.py")
        worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
        for n, (base, forme) in enumerate(self.cosmetic):
            fillers = [f for f in FILLERS if f.split("-")[0] != base.split("-")[0]][:5]
            slot = 1 + n % 5   # never the active slot 0
            details = fillers[:slot] + [forme] + fillers[slot:]
            battle = self.Battle("battle-gen9uu-1", "me", logging.getLogger("test"), False, 9)
            battle.parse_message(["", "player", "p1", "me", "1", ""])
            req = request(details); req.pop("teamPreview"); req["side"]["pokemon"][0]["active"] = True
            battle.parse_request(req)
            mon = next(p for p in battle.team.values() if p.species == self.lead_model_species(forme))
            with self.subTest(forme=forme):
                self.assertEqual(worker.structural_choice(BattleOrder(mon), req), {"kind": "switch", "switchSlot": slot + 1})

    def test_the_worker_switches_back_to_a_teammate_whose_temporary_battle_forme_reverted_on_switch_out(self):
        # Relic Song turns Meloetta into Meloetta-Pirouette; Showdown reverts her on switch-out, but the decoder keeps the
        # Pirouette species, so the pinned worker found no slot for the switch back and refused (official_action). The
        # same holds for every temporary forme change.
        import importlib.util
        from poke_env.player import BattleOrder
        spec = importlib.util.spec_from_file_location("pinned_worker_forme", ROOT / "scripts/metamon-worker.py")
        worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
        cases = [("Meloetta", "Meloetta-Pirouette"), ("Morpeko", "Morpeko-Hangry"), ("Aegislash", "Aegislash-Blade"),
                 ("Darmanitan", "Darmanitan-Zen"), ("Wishiwashi", "Wishiwashi-School"), ("Cramorant", "Cramorant-Gulping"),
                 ("Minior-Meteor", "Minior"), ("Cherrim", "Cherrim-Sunshine")]
        for base, forme in cases:
            with self.subTest(forme=forme):
                name = base.split("-")[0]
                team = [base, "Blissey", "Skarmory", "Toxapex", "Garchomp", "Rotom-Wash"]
                def req(active):
                    r = request(team); r.pop("teamPreview")
                    for i, m in enumerate(r["side"]["pokemon"]):
                        m["ident"] = f"p1: {team[i].split('-')[0]}"; m["active"] = i == active
                    return r
                battle = self.Battle("battle-gen9uu-1", "me", logging.getLogger("test"), False, 9)
                battle.parse_message(["", "player", "p1", "me", "1", ""])
                battle.parse_message(["", "player", "p2", "op", "1", ""])
                battle.parse_request(req(0))
                for line in (f"|switch|p1a: {name}|{base}, L80|100/100", f"|-formechange|p1a: {name}|{forme}|[msg]",
                             "|switch|p1a: Blissey|Blissey, L80|100/100"):
                    battle.parse_message(line.split("|"))
                after = req(1)
                battle.parse_request(after)
                mon = next(p for p in battle.team.values() if p.species.startswith(name.lower()))
                self.assertEqual(worker.structural_choice(BattleOrder(mon), after), {"kind": "switch", "switchSlot": 1})

    def test_lead_probabilities_land_on_the_official_slots_for_asymmetric_forme_teams_in_both_seats(self):
        # The model scores its alphabetical team; the worker maps each name back to a request slot and leads with the
        # argmax slot. Cosmetic aliases (request "Gastrodon-East", decoder "gastrodon"), distinct permanent formes and
        # ordinary species sit at different slots in two different teams, read from each seat. A slot mix-up would send
        # out a different Pokemon than the one the model chose; a failed alias match loses the lead prediction.
        from types import SimpleNamespace
        teams = {"p1": ["Rotom-Wash", "Gastrodon-East", "Skarmory", "Arcanine-Hisui", "Maushold-Four", "Blissey"],
                 "p2": ["Thundurus-Therian", "Toxapex", "Sinistcha-Masterpiece", "Ninetales-Alola", "Garchomp", "Vivillon-Fancy"]}
        for side, other in (("p1", "p2"), ("p2", "p1")):
            for favourite in range(6):
                battle = self.Battle("battle-gen9uu-1", "me", logging.getLogger("test"), False, 9)
                battle.parse_message(["", "player", side, "me", "1", ""])
                battle.parse_message(["", "player", other, "op", "1", ""])
                for o in teams[other]:
                    battle.parse_message(["", "poke", other, f"{o}, L80", ""])
                req = request(teams[side]); req["side"]["id"] = side
                for m in req["side"]["pokemon"]:m["ident"] = side + m["ident"][2:]
                battle.parse_request(req)
                target = self.lead_model_species(teams[side][favourite])
                seen = {}

                def predict_lead(names, moves, abilities, items, opponents, battle_format=None, device="cpu"):
                    seen.update(names=list(names), opponents=list(opponents))
                    ordered = sorted(names)
                    scores = [6. if n == target else 1. + i / 10 for i, n in enumerate(ordered)]
                    total = sum(scores)
                    return None, __import__("torch").tensor([s / total for s in scores]), ordered

                lead = self.lead_model.LeadModel("unused")
                lead.model = SimpleNamespace(predict_lead=predict_lead)
                with self.subTest(side=side, favourite=teams[side][favourite]):
                    out = lead.predict(battle, req)
                    self.assertEqual(out["status"], "ok", out)
                    self.assertEqual(seen["names"], [self.lead_model_species(t) for t in teams[side]])
                    self.assertEqual(len(seen["opponents"]), 6)
                    order = self.lead_model.preview_order(out)
                    self.assertEqual(order[0], favourite + 1)
                    self.assertEqual(sorted(order), list(range(1, 7)))
                    # Every slot carries exactly the probability the model gave that slot's own Pokemon.
                    ordered = sorted(seen["names"])
                    scores = {n: 6. if n == target else 1. + i / 10 for i, n in enumerate(ordered)}
                    expected = [scores[n] / sum(scores.values()) for n in seen["names"]]
                    for got, want in zip(out["leadProbabilities"], expected):
                        self.assertAlmostEqual(got, want, places=6)

    def lead_model_species(self, name):
        from metamon.backend.replay_parser.str_parsing import pokemon_name
        from poke_env.data import GenData
        dex = GenData.from_gen(9).pokedex
        return pokemon_name(dex[pokemon_name(name)]["name"]) if pokemon_name(name) in dex else pokemon_name(name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
