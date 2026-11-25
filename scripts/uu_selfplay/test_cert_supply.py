"""cert_supply.py / cert_sets.mjs: the certification supply admits only matchups the registration allows.

Why: attempt 1 spends its whole alpha on one held-out block. A misattributed revealed field produces a team the replay's
player never had; a skipped exclusion leaks a family the candidate trained or was selected on; two pairs sharing a
player, family or team lineage are not independent; and applying the registered seed before the outcome-blind cutoff
would fix the panel early. Each test below fails if one of those guarantees breaks. Synthetic logs, no network.
Run:  python3 -m unittest test_cert_supply   (needs node and the pinned pokemon-showdown package; set CERT_PS to it)
"""
import contextlib
import datetime
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import cert_supply as cs

REGISTRATION_FIXTURE = {"supply": {"window": {"fromEt": "2026-08-19T00:00:00-04:00", "toEt": "2026-11-17T23:59:59-05:00"}},
                        "design": {"pairs": {"orderSeed": 7, "floor": 1, "max": 2}}}

ROOT = pathlib.Path(__file__).resolve().parents[2]
PS = os.environ.get("CERT_PS") or str(ROOT / "node_modules/pokemon-showdown")
NODE = os.environ.get("CERT_NODE") or shutil.which("node") or "node"

P1 = ["Hydrapple", "Cobalion", "Zoroark-Hisui", "Mandibuzz", "Slowking-Galar", "Keldeo-Resolute"]
P2 = ["Rotom-Wash", "Rhyperior", "Toxapex", "Excadrill", "Cresselia", "Hatterene"]


def log(events, p1=P1, p2=P2):
    head = ["|t:|1790000000", "|gametype|singles", "|gen|9", "|tier|[Gen 9] UU", "|rated|"]
    head += [f"|poke|p1|{s}|" for s in p1] + [f"|poke|p2|{s}|" for s in p2]
    return "\n".join(head + events + ["|win|uaaaa"])


STATS = {"species": {
    "Hydrapple": {"abilities": {"regenerator": 9}, "items": {"leftovers": 9, "assaultvest": 3},
                  "moves": {"dracometeor": 9, "earthpower": 8, "gigadrain": 7, "nastyplot": 6, "fickleblast": 5},
                  "spreads": {"Modest:252/0/0/252/4/0": 9}, "teras": {"steel": 9}},
    "Keldeo-Resolute": {"abilities": {"justified": 9}, "items": {"leftovers": 9},
                        "moves": {"surf": 9, "calmmind": 8, "vacuumwave": 7, "icywind": 6},
                        "spreads": {"Timid:0/0/0/252/4/252": 9}, "teras": {"steel": 9}}}}


def run_sets(records, stats=STATS):
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)
        (d / "stats").mkdir()
        (d / "stats/stats.json").write_text(json.dumps(stats))
        return cs.run_sets(d, records, PS, NODE)


@unittest.skipUnless(pathlib.Path(PS, "dist/sim").exists() and shutil.which(NODE), "needs node + pinned pokemon-showdown")
class RevealedSets(unittest.TestCase):
    def seat(self, events, side="p1", **kw):
        return run_sets([{"id": "gen9uu-1", "log": log(events, **kw)}])["gen9uu-1"]["seats"][side]

    def revealed(self, seat, species):
        return next(r for r in seat["revealed"] if r["species"] == species)

    def test_illusion_events_move_to_the_illusionist(self):
        # Zoroark-Hisui enters disguised as Mandibuzz; its move must not become a Mandibuzz move.
        s = self.seat(["|switch|p1a: Bird|Mandibuzz, F|100/100", "|move|p1a: Bird|Shadow Ball|p2a: X",
                       "|replace|p1a: Fox|Zoroark-Hisui, M"])
        self.assertEqual(self.revealed(s, "Zoroark-Hisui")["moves"], ["Shadow Ball"])
        self.assertEqual(self.revealed(s, "Mandibuzz")["moves"], [])

    def test_effect_owner_follows_of_except_for_heals(self):
        # Rocky Helmet belongs to the [of] holder; Water Absorb heals its owner even though [of] names the attacker.
        s2 = self.seat(["|switch|p1a: A|Hydrapple|100/100", "|switch|p2a: W|Rotom-Wash|100/100",
                        "|-damage|p1a: A|90/100|[from] item: Rocky Helmet|[of] p2a: W",
                        "|-heal|p2a: W|100/100|[from] ability: Levitate|[of] p1a: A"], side="p2")
        self.assertEqual(self.revealed(s2, "Rotom-Wash")["item"], "Rocky Helmet")
        self.assertEqual(self.revealed(s2, "Rotom-Wash")["ability"], "Levitate")
        s1 = self.seat(["|switch|p1a: A|Hydrapple|100/100", "|switch|p2a: W|Rotom-Wash|100/100",
                        "|-damage|p1a: A|90/100|[from] item: Rocky Helmet|[of] p2a: W"])
        self.assertIsNone(self.revealed(s1, "Hydrapple")["item"])

    def test_tricked_item_is_not_the_original(self):
        s = self.seat(["|switch|p1a: A|Hydrapple|100/100", "|-item|p1a: A|Choice Scarf|[from] move: Trick",
                       "|-heal|p1a: A|100/100|[from] item: Choice Scarf"])
        self.assertIsNone(self.revealed(s, "Hydrapple")["item"])

    def test_five_distinct_moves_is_a_contradiction(self):
        moves = ["Draco Meteor", "Earth Power", "Giga Drain", "Nasty Plot", "Fickle Beam"]
        s = self.seat(["|switch|p1a: A|Hydrapple|100/100"] + [f"|move|p1a: A|{m}|p2a: X" for m in moves])
        self.assertEqual(s["reason"], "revealed_contradiction")

    def test_wildcard_forme_comes_only_from_the_log(self):
        wild = ["Urshifu-*"] + P1[1:]
        s = self.seat(["|switch|p1a: U|Urshifu-Rapid-Strike, M|100/100"], p1=wild)
        self.assertIn("Urshifu-Rapid-Strike", s["species"])
        self.assertEqual(s["familySha256"], cs.sha_text("|".join(sorted(s["species"]))))
        self.assertEqual(self.seat([], p1=wild)["reason"], "wildcard_forme_unresolved")

    def test_completion_keeps_revealed_fields_and_flags_imputed(self):
        s = run_sets([{"id": "x", "log": log(["|switch|p1a: A|Hydrapple|100/100", "|move|p1a: A|Giga Drain|p2a: X",
                                               "|-enditem|p1a: A|Assault Vest|[from] move: Knock Off"],
                                              p1=["Hydrapple", "Keldeo-Resolute"] + P2[:4])}])["x"]["seats"]["p1"]
        # Only two species have usage data here, so the seat fails on the third; check the per-mon completion instead.
        out = subprocess.run([NODE, "--input-type=module", "-e", f"""
import {{loadSim, complete}} from {json.dumps(str(cs.HERE / 'cert_sets.mjs'))};
const sim = loadSim({json.dumps(PS)}); const v = sim.TeamValidator.get('gen9uu'); const stats = {json.dumps(STATS)};
const h = complete({{species: 'Hydrapple', level: 100, gender: '', moves: ['Giga Drain'], item: 'Assault Vest', ability: null, tera: null}}, stats, sim, v);
const k = complete({{species: 'Keldeo-Resolute', level: 100, gender: '', moves: ['Surf'], item: null, ability: null, tera: null}}, stats, sim, v);
console.log(JSON.stringify({{h, k}}));"""], capture_output=True, text=True, check=True)
        r = json.loads(out.stdout)
        h, k = r["h"], r["k"]
        self.assertEqual(h["set"]["item"], "Assault Vest")
        self.assertEqual(h["set"]["moves"][0], "Giga Drain")
        self.assertEqual(h["imputed"]["moves"][0], False)
        self.assertTrue(all(h["imputed"]["moves"][1:]) and h["imputed"]["ability"] and not h["imputed"]["item"])
        self.assertIn("Secret Sword", k["set"]["moves"])  # the forme cannot exist without it
        self.assertEqual(s["reason"], "no_usage_data")


def cand(i, players, fams, species):
    return {"id": i, "players": players, "families": fams, "species": species}


class SubprocessFailure(unittest.TestCase):
    def test_a_failed_subprocess_prints_its_captured_stderr(self):
        # A final supply refresh failed twice with only "exit status 1": the missing-module error was captured and lost.
        err = subprocess.CalledProcessError(1, ["node", "cert_sets.mjs"], stderr="Error: Cannot find module 'ts-chacha20'")
        out = io.StringIO()
        with patch.object(cs, "cmd_stats", side_effect=err), patch.object(sys, "argv", ["cert_supply.py", "stats", "--dir", "x", "--months", "2026-10"]), \
                patch.object(sys, "stderr", out), self.assertRaises(subprocess.CalledProcessError):
            cs.main()
        self.assertIn("Cannot find module 'ts-chacha20'", out.getvalue())
        self.assertIn("exited 1", out.getvalue())


class Independence(unittest.TestCase):
    def test_selected_pairs_share_no_player_family_or_lineage(self):
        base = ["A", "B", "C", "D", "E", "F"]
        cands = [cand("r1", ["u1", "u2"], ["f1", "f2"], [base, list("GHIJKL")]),
                 cand("r2", ["u1", "u3"], ["f3", "f4"], [list("MNOPQR"), list("STUVWX")]),  # shares player u1
                 cand("r3", ["u4", "u5"], ["f2", "f5"], [list("abcdef"), list("ghijkl")]),  # shares family f2
                 cand("r4", ["u6", "u7"], ["f6", "f7"], [base[:5] + ["Z"], list("mnopqr")]),  # lineage of r1 (5/6)
                 cand("r5", ["u8", "u9"], ["f8", "f9"], [list("stuvwx"), list("yz0123")])]
        chosen, graph, _ = cs.independent_set(cands, "salt")
        by = {c["id"]: c for c in cands}
        for i in chosen:
            for j in chosen:
                if i < j:
                    a, b = by[i], by[j]
                    self.assertFalse(set(a["players"]) & set(b["players"]))
                    self.assertFalse(set(a["families"]) & set(b["families"]))
                    self.assertFalse(any(len(set(x) & set(y)) >= 5 for x in a["species"] for y in b["species"]))
        self.assertIn("r5", chosen)
        self.assertEqual(chosen, cs.independent_set(cands, "salt")[0])  # deterministic
        self.assertEqual(graph["edgesByFirstKind"], {"player": 1, "family": 1, "lineage": 1})
        self.assertEqual(len(cs.independent_set(cands, "salt", near=7)[0]), 4)  # lineage rule dropped: r1 and r4 coexist


class Exclusion(unittest.TestCase):
    def test_either_seat_excludes_and_near_duplicates_of_member_rosters_are_excluded(self):
        # A family the candidate trained on must not enter the held-out block from either seat, and a one-species swap
        # of a training roster is the same familiar team for this purpose.
        member = set("ABCDEF")
        fresh = {"familySha256": "f1", "species": list("GHIJKL")}
        trained = {"familySha256": "f2", "species": list("MNOPQR")}
        deny = {"f2": "memberCollection103", "f9": "historical191"}
        self.assertEqual(cs.exclusion_reason([fresh, trained], deny, [member]), "excluded:memberCollection103")
        self.assertEqual(cs.exclusion_reason([trained, fresh], deny, [member]), "excluded:memberCollection103")
        both = [{"familySha256": "f9", "species": list("STUVWX")}, trained]
        self.assertEqual(cs.exclusion_reason(both, deny, [member]), "excluded:historical191")  # registered order
        swap = {"familySha256": "f3", "species": list("ABCDEZ")}
        self.assertEqual(cs.exclusion_reason([fresh, swap], deny, [member]), "excluded:nearDuplicateOfMemberFamily")
        four = {"familySha256": "f4", "species": list("ABCDYZ")}
        self.assertIsNone(cs.exclusion_reason([fresh, four], deny, [member]))


@unittest.skipUnless((ROOT / "scripts/uu_eval/attempt.py").exists(), "controller attempt.py not present in this checkout")
class Order(unittest.TestCase):
    def test_final_order_is_the_controllers_pair_order(self):
        # One registered order: the supply manifest and the controller's layout must rank pairs identically.
        import sys
        sys.path.insert(0, str(ROOT / "scripts/uu_eval"))
        import attempt
        fams = {f"r{i}": (cs.sha_text(f"a{i}"), cs.sha_text(f"b{i}")) for i in range(40)}
        key = lambda i: "|".join(sorted(fams[i]))
        mine = [key(i) for i in cs.registered_order(list(fams), key, 2026110401)]
        self.assertEqual(mine, attempt.order(list(fams.values()), 2026110401))


class RevivalBlessing(unittest.TestCase):
    def test_either_team_carrying_revival_blessing_excludes_the_matchup(self):
        # Supply rule: the advisor refuses Revival Blessing requests, so such a matchup has no displayed pick to test,
        # whether the move was revealed or only imputed by the completion.
        def seat(moves, revealed):
            return {"sets": [{"moves": moves}], "revealed": [{"moves": revealed}]}
        clean = seat(["Surf"], ["Surf"])
        self.assertIsNone(cs.revival_blessing_reason([clean, clean]))
        self.assertEqual(cs.revival_blessing_reason([clean, seat(["Revival Blessing", "Surf"], ["Revival Blessing"])]),
                         "revival_blessing:revealed")
        self.assertEqual(cs.revival_blessing_reason([seat(["Surf", "Revival Blessing"], ["Surf"]), clean]),
                         "revival_blessing:imputed")


class Simulator(unittest.TestCase):
    def test_only_a_private_copy_matching_the_controller_pin_is_used(self):
        # Legality must come from the pinned simulator, and validate-team must never write into the shared install.
        with tempfile.TemporaryDirectory() as t:
            t = pathlib.Path(t)
            shared = t / "deps/node_modules/pokemon-showdown"
            for rel, body in (("dist/sim/index.js", "x"), ("data/a.js", "y"), ("config/config-example.js", "z"),
                              ("dist/sim/index.js.map", "ignored"), ("package.json", '{"version": "0.11.11"}')):
                (shared / rel).parent.mkdir(parents=True, exist_ok=True)
                (shared / rel).write_text(body)
            pin = cs.package_digest(shared)
            bindings = t / "bindings.json"
            bindings.write_text(json.dumps({"simulator": {"nativeDistDataConfigDigest": {"sha256": pin}}}))
            old = cs.CONTROLLER_BINDINGS, os.environ.get("NODE_PATH")
            cs.CONTROLLER_BINDINGS = bindings
            try:
                path, ident = cs.private_showdown(t / "supply", str(shared))
                self.assertNotEqual(pathlib.Path(path).resolve(), shared.resolve())
                self.assertEqual(ident["verifiedDigest"], pin)
                (pathlib.Path(path) / "config/config.js").write_text("cli first-use write")  # tolerated in the copy only
                cs.private_showdown(t / "supply", str(shared))
                (pathlib.Path(path) / "data/a.js").write_text("drifted")
                with self.assertRaises(SystemExit):
                    cs.private_showdown(t / "supply", str(shared))
                (shared / "data/a.js").write_text("drifted")
                with self.assertRaises(SystemExit):  # a drifted shared install is never copied
                    cs.private_showdown(t / "other", str(shared))
            finally:
                cs.CONTROLLER_BINDINGS = old[0]
                if old[1] is None:
                    os.environ.pop("NODE_PATH", None)
                else:
                    os.environ["NODE_PATH"] = old[1]


    def test_every_qualify_and_audit_pass_resolves_dependencies_from_the_shared_install(self):
        # Why: refresh --final runs qualify twice on one argument namespace. If a pass rebinds a.showdown to
        # the private copy, the next pass points NODE_PATH at ps-private/node_modules, which holds pokemon-showdown without
        # its dependencies (ts-chacha20), so cert_sets.mjs dies and the final supply cannot be built. Drives the production
        # functions twice on the same namespace; each pass must start from the shared install, set NODE_PATH to its
        # parent, and hand the private copy (never the shared install) to the node steps.
        class Stop(Exception):
            pass
        with tempfile.TemporaryDirectory() as t:
            t = pathlib.Path(t)
            shared = t / "deps/node_modules/pokemon-showdown"
            for rel, body in (("dist/sim/index.js", "x"), ("data/a.js", "y"), ("package.json", '{"version": "0.11.11"}')):
                (shared / rel).parent.mkdir(parents=True, exist_ok=True)
                (shared / rel).write_text(body)
            bindings = t / "bindings.json"
            bindings.write_text(json.dumps({"simulator": {"nativeDistDataConfigDigest": {"sha256": cs.package_digest(shared)}}}))
            priv = (t / "supply/ps-private/node_modules/pokemon-showdown").resolve()
            seen, node_steps = [], []
            real = cs.private_showdown

            def spy(d, sh, b=None):
                seen.append(str(sh));out = real(d, sh, b);seen.append(os.environ["NODE_PATH"]);return out

            def stop_at_node_step(d, records, ps, node):
                node_steps.append((ps, os.environ["NODE_PATH"]));raise Stop()

            def stop_registration(a):
                raise Stop()
            old = os.environ.get("NODE_PATH")
            try:
                with patch.object(cs, "private_showdown", spy), patch.object(cs, "registration", stop_registration), \
                        patch.object(cs, "run_sets", stop_at_node_step):
                    a = types.SimpleNamespace(dir=str(t / "supply"), final=False, showdown=str(shared), bindings=str(bindings),
                                              node="node", pslogs=[], limit=10)
                    for fn in (cs.cmd_qualify, cs.cmd_qualify, cs.cmd_audit, cs.cmd_audit):
                        with self.assertRaises(Stop):
                            fn(a)
                        self.assertEqual(a.showdown, str(shared))  # the shared install stays the argument
                self.assertEqual(seen, [str(shared), str(shared.resolve().parent)] * 4)
                self.assertEqual(node_steps, [(str(priv), str(shared.resolve().parent))] * 2)
            finally:
                if old is None:
                    os.environ.pop("NODE_PATH", None)
                else:
                    os.environ["NODE_PATH"] = old

    def test_refresh_final_runs_both_qualify_passes_to_a_final_manifest(self):
        # Why: before the cutoff `refresh --final` refuses at once, so a pre-cutoff run exercises neither qualify
        # pass and a broken dependency path in the second would surface only at the real lock. This drives the
        # production `refresh --final` after the cutoff (network and prior-use steps stubbed) through both qualify
        # passes: each must clear the cutoff, resolve dependencies from the shared install, hand the private copy to
        # the node steps and write the final, seed-ordered manifest.
        with tempfile.TemporaryDirectory() as t:
            t = pathlib.Path(t)
            shared = t / "deps/node_modules/pokemon-showdown"
            for rel, body in (("dist/sim/index.js", "x"), ("data/a.js", "y"), ("package.json", '{"version": "0.11.11"}')):
                (shared / rel).parent.mkdir(parents=True, exist_ok=True)
                (shared / rel).write_text(body)
            bindings = t / "bindings.json"
            bindings.write_text(json.dumps({"simulator": {"nativeDistDataConfigDigest": {"sha256": cs.package_digest(shared)}}}))
            registration = t / "registration.json"
            registration.write_text(json.dumps(REGISTRATION_FIXTURE))
            addendum = t / "addendum.json"
            addendum.write_text("{}")
            d = t / "supply"
            for sub in ("stats", "raw"):
                (d / sub).mkdir(parents=True)
            (d / "stats/stats.json").write_text(json.dumps({"sources": []}))
            (d / "raw/manifest.jsonl").write_text("")
            (d / "validate-cache.jsonl").write_text("")  # validate-team is stubbed; its cache is still an output
            (d / "exclusions.json").write_text(json.dumps({"families": {}, "familyCount": 0, "sources": []}))
            priv = str((d / "ps-private/node_modules/pokemon-showdown").resolve())
            steps, node_steps = [], []

            def stub(name):
                return lambda a: steps.append(name)

            def qualify(a):
                steps.append("qualify");return real_qualify(a)

            def sets(d_, records, ps, node):
                node_steps.append(("sets", ps, os.environ["NODE_PATH"]));return {}

            def validate(d_, teams, ps, node, digest):
                node_steps.append(("validate", ps, os.environ["NODE_PATH"]));return {}
            real_qualify = cs.cmd_qualify
            after_cutoff = cs.WINDOW_TO.astimezone(datetime.timezone.utc) + datetime.timedelta(days=1)
            old = os.environ.get("NODE_PATH")
            try:
                with patch.multiple(cs, cmd_index=stub("index"), cmd_fetch=stub("fetch"), cmd_exclusions=stub("exclusions"),
                                    cmd_scan=stub("scan"), cmd_qualify=qualify, run_sets=sets, validate_cli=validate,
                                    member_species_sets=lambda: [], now_utc=lambda: after_cutoff), \
                        contextlib.redirect_stdout(io.StringIO()):
                    a = types.SimpleNamespace(dir=str(d), final=True, showdown=str(shared), bindings=str(bindings), node="node",
                                              registration=str(registration), addendum=[str(addendum)])
                    self.assertIsNone(cs.cmd_refresh(a))
            finally:
                if old is None:
                    os.environ.pop("NODE_PATH", None)
                else:
                    os.environ["NODE_PATH"] = old
            self.assertEqual(steps, ["index", "fetch", "exclusions", "qualify", "scan", "exclusions", "qualify"])
            dep = str(shared.resolve().parent)
            self.assertEqual(node_steps, [("sets", priv, dep), ("validate", priv, dep)] * 2)
            self.assertEqual(a.showdown, str(shared))
            status = json.loads((d / "status.json").read_bytes())
            self.assertEqual(status["phase"], "FINAL_AT_CUTOFF")
            self.assertEqual((status["inputs"]["registrationSha256"], status["inputs"]["addenda"]),
                             (cs.sha_file(registration), {str(addendum): cs.sha_file(addendum)}))
            self.assertTrue(json.loads((d / "manifest-final.json").read_bytes())["seedOrderApplied"])


class CliInputs(unittest.TestCase):
    def test_registration_and_historical_uses_are_required_inputs(self):
        # Why: the registration, its addenda and the historical-uses registry are the operator's private inputs; the
        # tool must take them as arguments and refuse to run without them, never fall back to a path of its own.
        self.assertNotIn("do/", pathlib.Path(cs.__file__).read_text())
        for argv in (["qualify", "--dir", "x", "--showdown", "ps"], ["exclusions", "--dir", "x"],
                     ["refresh", "--dir", "x", "--salt-file", "s", "--showdown", "ps", "--registration", "r"],
                     ["refresh-a2", "--dir", "x", "--salt-file", "s", "--showdown", "ps"]):
            with patch.object(sys, "argv", ["cert_supply.py", *argv]), contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as stop:
                    cs.main()
            self.assertEqual(stop.exception.code, 2, argv)
            self.assertIn("required", err.getvalue())


class A2Worker(unittest.TestCase):
    def test_worker_argv_carries_every_input_and_never_needs_historical_uses(self):
        # Why: refresh-a2 relaunches itself as a nice-19 worker that does all the data work. If the relaunch drops
        # --registration or an --addendum, the worker dies on a missing argument (or records the wrong addenda) after
        # admission, every day, with nothing but a failed status. The worker path also never takes --historical-uses
        # (attempt 2 inherits attempt 1's exclusions), so it must never read it.
        class Stop(Exception):
            pass
        launched = []

        def popen(cmd, **kw):
            launched.append(cmd);raise Stop()
        with tempfile.TemporaryDirectory() as t:
            a2 = pathlib.Path(t) / "cert-a2-supply"
            argv = ["refresh-a2", "--dir", str(a2), "--salt-file", "salt.txt", "--showdown", "ps", "--node", "node",
                    "--bindings", "bindings.json", "--registration", "reg.json", "--addendum", "add-1.json",
                    "--addendum", "add-2.json"]
            with patch.object(cs, "A2_DIR", a2), patch.object(sys, "argv", ["cert_supply.py", *argv]), \
                    patch.object(cs.subprocess, "Popen", popen), patch.object(cs, "a2_resource_reason", lambda *x: None), \
                    patch("psutil.Process") as proc, patch("psutil.cpu_percent", lambda interval=None: 0.0):
                proc.return_value.nice.return_value = 19
                with self.assertRaises(Stop):
                    cs.main()
        self.assertEqual(len(launched), 1)
        cmd = launched[0]
        self.assertEqual(cmd[:3], [sys.executable, "-I", str(cs.HERE / "cert_supply.py")])
        w = cs.parser().parse_args(cmd[3:])
        self.assertTrue(w.a2_worker)
        self.assertEqual((w.cmd, w.dir, w.salt_file, w.showdown, w.node, w.bindings, w.registration, w.addendum),
                         ("refresh-a2", str(a2), "salt.txt", "ps", "node", "bindings.json", "reg.json",
                          ["add-1.json", "add-2.json"]))
        self.assertFalse(hasattr(w, "historical_uses"))
        with patch.object(cs, "a2_exclusions", lambda a: "a2"):  # the worker's exclusions step, as it runs it
            self.assertEqual(cs.cmd_exclusions(types.SimpleNamespace(**vars(w), attempt2=True)), "a2")


class ValidateReceipts(unittest.TestCase):
    def test_every_receipt_carries_the_simulator_it_ran_under(self):
        # Why: the controller admits a team only with a pass receipt under the pinned simulator; a cached
        # receipt from another or an unrecorded simulator must never stand in for one.
        with tempfile.TemporaryDirectory() as tmp:
            d, ps = pathlib.Path(tmp), pathlib.Path(tmp) / "ps"
            ps.mkdir()
            calls = d / "calls.txt"
            (ps / "pokemon-showdown").write_text(
                "import sys\nopen(%r, 'a').write('x')\nsys.exit(1 if 'Spore' in sys.stdin.read() else 0)\n" % str(calls))
            good, bad = "Azumarill|||hugepower|aquajet|||||||]", "Azumarill|||hugepower|spore,Spore|||||||]"
            (d / "validate-cache.jsonl").write_text(  # an old receipt without a digest and one from another simulator
                json.dumps({"teamSha256": cs.sha_text(good), "exit": 0, "problems": ""}) + "\n"
                + json.dumps({"teamSha256": cs.sha_text(bad), "simulatorDigest": "b" * 64, "exit": 0, "problems": ""}) + "\n")
            out = cs.validate_cli(d, [good, bad], str(ps), sys.executable, "a" * 64, workers=1)
            self.assertEqual({k: (v["simulatorDigest"], v["exit"]) for k, v in out.items()},
                             {cs.sha_text(good): ("a" * 64, 0), cs.sha_text(bad): ("a" * 64, 1)})
            self.assertEqual(calls.read_text(), "xx")  # neither stale receipt was reused
            cs.validate_cli(d, [good, bad], str(ps), sys.executable, "a" * 64, workers=1)
            self.assertEqual(calls.read_text(), "xx")  # receipts under this digest are reused
            rows = cs.read_jsonl(d / "validate-cache.jsonl")
            self.assertEqual(len(rows), 4)  # append-only: the old receipts stay, never rewritten


class Window(unittest.TestCase):
    def test_window_is_registered_et_days(self):
        # Why: the supply filters by this module's window; a registration that declares another window must stop
        # qualify, never be read for its seed and cap while the replays are filtered by a different window.
        with tempfile.TemporaryDirectory() as t:
            reg = pathlib.Path(t) / "registration.json"
            reg.write_text(json.dumps(REGISTRATION_FIXTURE))
            self.assertEqual(cs.registration(types.SimpleNamespace(registration=str(reg)))["design"]["pairs"]["max"], 2)
            moved = json.loads(json.dumps(REGISTRATION_FIXTURE))
            moved["supply"]["window"]["toEt"] = "2026-11-24T23:59:59-05:00"
            reg.write_text(json.dumps(moved))
            with self.assertRaisesRegex(SystemExit, "not this supply's window"):
                cs.registration(types.SimpleNamespace(registration=str(reg)))
        self.assertEqual(cs.LO, int(datetime.datetime(2026, 8, 19, 4, tzinfo=datetime.timezone.utc).timestamp()))
        self.assertEqual(cs.HI, int(datetime.datetime(2026, 11, 18, 4, 59, 59, tzinfo=datetime.timezone.utc).timestamp()))

    def test_final_refused_before_cutoff(self):
        if cs.now_utc() > cs.WINDOW_TO:
            self.skipTest("cutoff passed")
        with self.assertRaises(SystemExit) as e:
            cs.cmd_qualify(types.SimpleNamespace(dir="/nonexistent", final=True))
        self.assertIn("refused", str(e.exception))

    def test_rated_line_must_be_bare(self):
        self.assertTrue(cs.rated_in_log("|t:|1\n|rated|\n|tier|x"))
        self.assertFalse(cs.rated_in_log("|t:|1\n|rated|Tournament battle\n"))
        self.assertFalse(cs.rated_in_log("|t:|1\n|tier|x"))

    def test_union_index_drops_rows_outside_window(self):
        with tempfile.TemporaryDirectory() as t:
            d = pathlib.Path(t)
            (d / "index").mkdir()
            rows = [{"id": "gen9uu-1", "uploadtime": cs.LO - 1, "rating": 1200, "private": False},
                    {"id": "gen9uu-2", "uploadtime": cs.LO, "rating": 1200, "private": False},
                    {"id": "gen9uu-3", "uploadtime": cs.HI + 1, "rating": 1200, "private": False}]
            (d / "index/index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (d / "index/hf-index.jsonl").write_text(json.dumps(dict(rows[1], rating=0)) + "\n")
            u = cs.union_index(d)
            self.assertEqual(list(u), ["gen9uu-2"])
            self.assertEqual(u["gen9uu-2"]["rating"], 1200)
            self.assertEqual(sorted(u["gen9uu-2"]["sources"]), ["api", "hf"])


class Attempt2(unittest.TestCase):
    def test_default_scan_roots_never_read_attempt2(self):
        with tempfile.TemporaryDirectory() as t, patch.object(cs, "ROOT", pathlib.Path(t)):
            root = pathlib.Path(t)
            (root / cs.F / "training").mkdir(parents=True)
            (root / cs.F / "cert-a1-supply").mkdir()
            own = root / "tmp/cert-a2-supply"
            own.mkdir()
            (own / "forbidden-family.json").write_text('"' + 'a' * 64 + '"')
            (own / "sets.jsonl").write_text(json.dumps({"seats": {"p1": {"familySha256": "a" * 64}}}) + "\n")
            (root / "tmp/uu-training").mkdir()
            self.assertEqual(set(cs.scan_roots()), {root / cs.F / "training", root / "tmp/uu-training"})
            cs.cmd_scan(types.SimpleNamespace(dir=str(own)))
            self.assertEqual(json.loads((own / "prior-use-scan.json").read_text())["familyHits"], {})

    def test_default_window_and_final_stay_attempt1(self):
        future = cs.WINDOW_TO + datetime.timedelta(days=10)
        with patch.object(cs, "now_utc", return_value=future):
            self.assertEqual(cs.window(), (cs.LO, cs.HI))
            self.assertEqual(cs.window(types.SimpleNamespace(attempt2=True)), (cs.LO, int(future.timestamp())))
            with self.assertRaisesRegex(SystemExit, "preparation only"):
                cs.cmd_qualify(types.SimpleNamespace(dir="unused", final=True, attempt2=True))

    def test_namespace_refuses_attempt1_and_arbitrary_paths_before_writes(self):
        for p in (cs.A1_DIR, cs.ROOT / cs.F / "cert-a2-supply", cs.ROOT / "tmp/uu-supply"):
            with self.assertRaisesRegex(ValueError, "outside attempt-1"):
                cs.cmd_refresh_a2(types.SimpleNamespace(dir=str(p)))

    def test_cumulative_both_seats_lineage_and_nomination_coverage(self):
        with tempfile.TemporaryDirectory() as t:
            root = pathlib.Path(t).resolve()   # cs.ROOT is a resolved path in production (macOS temp dirs sit behind a /var symlink)
            a1, a2, nom = root / "old", root / "new", root / "model/nomination-families.json"
            a1.mkdir(); a2.mkdir(); nom.parent.mkdir()
            seats = [{"species": list(s), "familySha256": cs.sha_text("|".join(sorted(s)))}
                     for s in ("ABCDEF", "GHIJKL")]
            (a1 / "exclusions.json").write_text(json.dumps({"families": {"b" * 64: "old"}, "sources": []}))
            man = a1 / "manifest-interim.json"
            man.write_text(json.dumps({"pairs": [{"seats": seats}]}))
            with patch.object(cs, "ROOT", root), patch.object(cs, "A1_DIR", a1), \
                    patch.object(cs, "NOMINATIONS", [nom]), patch.object(cs, "member_species_sets", return_value=[]):
                snapshots = a2 / "attempt1-manifests"
                snapshots.mkdir()
                (snapshots / "earlier.json").write_text(man.read_text())
                a = types.SimpleNamespace(dir=os.path.relpath(a2))
                cs.a2_exclusions(a)
                first = json.loads((a2 / "exclusions.json").read_text())
                self.assertTrue(any("missing" in g for g in first["openGaps"]))
                for seat in seats:
                    self.assertIn(seat["familySha256"], first["families"])
                swap = {"species": list("ABCDEZ"), "familySha256": "c" * 64}
                self.assertEqual(cs.exclusion_reason([swap], first["families"],
                                                    [set(r) for r in first["lineageRosters"]]),
                                 "excluded:nearDuplicateOfMemberFamily")
                replacement = [{"species": list(s), "familySha256": cs.sha_text("|".join(sorted(s)))}
                               for s in ("MNOPQR", "STUVWX")]
                man.write_text(json.dumps({"pairs": [{"seats": replacement}]}))
                (a1 / "manifest-final.json").write_text(man.read_text())
                ref = root / "training.json"
                ref.write_text("{}")
                declaration = {"schema": "uu-nomination-families@1", "candidate": "example", "complete": True,
                               "sources": [{"path": "training.json", "sha256": cs.sha_file(ref)}],
                               "familyKeys": [seats[0]["familySha256"], "f" * 64]}
                nom.write_text(json.dumps(declaration))
                cs.a2_exclusions(a)
                second = json.loads((a2 / "exclusions.json").read_text())
                self.assertTrue(all(s["familySha256"] in second["families"] for s in seats + replacement))
                self.assertTrue(any("1 family rosters unresolved" in g for g in second["openGaps"]))
                self.assertFalse(any("final manifest" in g for g in second["openGaps"]))
                declaration["familyKeys"] = [seats[0]["familySha256"]]
                nom.write_text(json.dumps(declaration))
                cs.a2_exclusions(a)
                third = json.loads((a2 / "exclusions.json").read_text())
                self.assertFalse(any("nomination" in g or "unresolved" in g for g in third["openGaps"]))
                ref.write_text("changed")
                with self.assertRaisesRegex(ValueError, "digest drift"):
                    cs.a2_exclusions(a)

    def test_archive_download_failure_deletes_username_bearing_shard(self):
        with tempfile.TemporaryDirectory() as t:
            d = pathlib.Path(t)
            (d / "index").mkdir()
            shard = {"path": "[Gen 9] UU_part1.parquet", "size": 100, "lfs": {"oid": "0" * 64}}
            arrow = types.ModuleType("pyarrow")
            parquet = types.ModuleType("pyarrow.parquet")
            with patch.dict(sys.modules, {"pyarrow": arrow, "pyarrow.parquet": parquet}), \
                    patch.object(cs, "get", side_effect=[b'{"sha":"revision"}', json.dumps([shard]).encode()]), \
                    patch.object(cs.urllib.request, "urlopen", return_value=io.BytesIO(b"synthetic raw data")), \
                    patch.object(cs.time, "sleep"):
                with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                    cs.a2_hf(types.SimpleNamespace(dir=str(d), sleep=2))
            self.assertFalse(list((d / "hf-download").iterdir()))
            self.assertFalse((d / "index/hf-refresh.json").exists())

    def test_resource_and_quiet_window_boundaries(self):
        when = datetime.datetime(2026, 11, 5, tzinfo=cs.ET)
        self.assertIsNone(cs.a2_resource_reason(when, 40, 85, .16))
        self.assertEqual(cs.a2_resource_reason(when, 39.9, 0, .5), "YIELD_RESOURCES")
        self.assertEqual(cs.a2_resource_reason(when, 80, 85.1, .5), "YIELD_RESOURCES")
        self.assertEqual(cs.a2_resource_reason(when, 80, 0, .15), "DISK_FLOOR")
        start = datetime.datetime(2026, 11, 17, 23, tzinfo=cs.ET)
        self.assertEqual(cs.a2_resource_reason(start, 80, 0, .5), "CERTIFICATION_QUIET_WINDOW")
        self.assertIsNone(cs.a2_resource_reason(start - datetime.timedelta(seconds=1), 80, 0, .5))
        self.assertEqual(cs.a2_resource_reason(datetime.datetime(2026, 11, 26, 23, tzinfo=cs.ET), 80, 0, .5),
                         "CERTIFICATION_QUIET_WINDOW")

    def test_incremental_index_stops_at_known_page_without_losing_history(self):
        with tempfile.TemporaryDirectory() as t:
            d = pathlib.Path(t)
            (d / "index").mkdir()
            rows = [{"id": f"gen9uu-{i}", "uploadtime": cs.LO + i, "rating": 1400, "private": False}
                    for i in range(55)]
            (d / "index/index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            with patch.object(cs, "get", return_value=json.dumps(rows[4:]).encode()) as get:
                cs.cmd_index(types.SimpleNamespace(dir=str(d), attempt2=True, sleep=2, max_pages=400))
                self.assertEqual(get.call_count, 1)
            self.assertEqual(len(cs.read_jsonl(d / "index/index.jsonl")), 55)


if __name__ == "__main__":
    unittest.main()
