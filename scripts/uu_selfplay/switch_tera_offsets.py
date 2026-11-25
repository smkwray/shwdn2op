"""uu_switch_tera_offsets_v2: frozen e34 plus two scalar logit offsets, one for legal voluntary switches, one for legal tera.

Successor of v1 (+/-0.25 grid, parked at its reach pre-screen with 0 games; its frozen copy stays in its workspace). v2's
per-axis magnitudes were chosen from reach alone on B0 replays (`reach --settings`) before any v2 game.
Opt-in per policy member (`logitOffsets`: {"switch": a, "tera": b}, both on the fixed grid, not both zero); off by default.
Where it acts: the actor masks illegal logits to -inf (MetamonMaskedActor) and MetamonDiscrete then applies temperature,
softmax and the [0.001, 0.99] clip. Batcher captures those masked logits; for an offset client the offsets are added at
legal positions only (identical to adding them before the -inf mask) and the same distribution recomputes the sampling
probabilities. Illegal logits stay -inf, so the legal mask, the worker's legal-only redraw and the trapped rechoice are
unchanged. Action type comes from the DefaultActionSpace layout (0-3 moves, 4-8 switches, 9-12 tera moves; slot
identities within a range are state-dependent and never used). A switch is voluntary only when a move or tera index is
also legal; a forced switch (only switches legal) is untouched.

`reach` replays every complete home POV from its live decision trace under identical policy randomness: a B0 trace yields
per-setting counterfactual decision changes; a candidate trace must reproduce its own live draws through the real path.
`analyze` scores each candidate arm against the shared B0 arm with progress_eval.summarize and applies the winner rule.
`diagnostics` counts switching, switch-backs, hazard switch-ins and tera use on home POVs from the decision traces.
`degenerate` is the pre-declared reach-time rule on counterfactual switch mass (overall, after own switch, under hazards).
"""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

EXPERIMENT_ID = "uu_switch_tera_offsets_v2"
# Per axis, from the magnitude scan (F/uu-switch-tera-offsets-v2/magnitude-scan.json): the smallest scanned magnitude
# per axis/sign reaching >= 20% of the 160 B0 replays, none degenerate. Sealed before any v2 game.
GRID = {"switch": (-0.75, 0.0, 0.75), "tera": (-2.0, 0.0, 1.5)}
SWITCHES, TERA, MOVES = slice(4, 9), slice(9, 13), slice(0, 4)
HAZARDS = {"stealthrock", "spikes", "toxicspikes", "stickyweb"}


def check_offsets(value, allow_zero=False):
    if not isinstance(value, dict) or set(value) != {"switch", "tera"}:
        raise ValueError("logitOffsets needs exactly switch and tera")
    pair = (value["switch"], value["tera"])
    if (any(type(x) is not float or x not in GRID[axis] for x, axis in zip(pair, ("switch", "tera")))
            or (pair == (0., 0.) and not allow_zero)):
        raise ValueError("Offsets must be a non-baseline point of the fixed grid")
    return pair


def policy_id(switch, tera):
    return f"metamon:Kakuna:epoch34+{EXPERIMENT_ID}:s{switch:+.2f}:t{tera:+.2f}"


def member_name(switch, tera):
    code = lambda x: "m" if x < 0 else "p" if x > 0 else "z"
    return f"S{code(switch)}T{code(tera)}"


def settings():
    return [(s, t) for s in GRID["switch"] for t in GRID["tera"] if (s, t) != (0., 0.)]


def type_masks(illegal):
    """(voluntary switch, tera) masks over the 13 DefaultActionSpace indices, from the legal mask alone."""
    import torch
    if illegal.shape[-1] != 13 or illegal.dtype != torch.bool:
        raise ValueError("A 13-action boolean illegal mask is required")
    legal = ~illegal
    switch, tera = torch.zeros_like(legal), torch.zeros_like(legal)
    other = legal[..., MOVES].any(-1, keepdim=True) | legal[..., TERA].any(-1, keepdim=True)
    switch[..., SWITCHES] = legal[..., SWITCHES] & other
    tera[..., TERA] = legal[..., TERA]
    return switch, tera


def adjust_logits(logits, illegal, offsets):
    """Masked logits (B, L, G, 13) plus the offsets at legal voluntary-switch and legal tera positions only."""
    import torch
    switch, tera = (m.unsqueeze(-2).expand_as(logits) for m in type_masks(illegal.bool()))
    out = logits
    for mask, value in zip((switch, tera), offsets):
        if value:out = torch.where(mask, out + value, out)
    return out


def offset_probabilities(distribution, logits, illegal, offsets, probabilities):
    """Per-row sampling probabilities from Metamon's own distribution; rows without offsets keep theirs."""
    if distribution.temperature != 1.:
        raise ValueError("Offsets are defined at temperature 1")
    result = probabilities.clone()
    for i, pair in enumerate(offsets):
        if pair is not None:
            result[i:i + 1] = distribution(adjust_logits(logits[i:i + 1], illegal[i:i + 1], pair)).probs
    return result


def install(policy, value):
    """One client's offsets; e34 weights, observations and every other client are untouched."""
    if getattr(policy, "logit_offsets", None) is not None or getattr(policy, "temperature", 1.) != 1.:
        raise ValueError("One temperature-1 client without offsets required")
    policy.logit_offsets = check_offsets(value)
    return policy


def draw(probs, generator):
    """Batcher's own draw: one multinomial per gamma, the primary (last) gamma executes."""
    import torch
    draws = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1, generator=generator)
    return int(draws.reshape(*probs.shape[:-1], 1)[..., -1, :].item())


def kind(index):
    return "switch" if 4 <= index <= 8 else "tera" if index >= 9 else "move"


def replay_pov(worker, batcher, trace_rows, seed, live, counterfactuals):
    """Coupled replay of one complete POV on its live history. `live` is the trace's own offsets (None for e34): its
    draws must reproduce through the real Batcher path. Each counterfactual setting draws from the same decision-start
    generator state; on a B0 history every decision's history is identical, so a change is a first change in its game."""
    import numpy as np
    import torch
    from batched_inference import client_policy
    from format_alias import decisions, decode, emulate, generator_sha, live_path, torch_tensor
    steps = decisions(trace_rows)
    base, cand = client_policy(worker, batcher, seed), client_policy(worker, batcher, seed)
    if live is not None:base.logit_offsets = live
    distribution = batcher.base.policy.actor.policy_dist
    stats = {name: {"changed": 0, "first": None, "tv": [], "shift": {}, "mass": dict.fromkeys(MASS, 0.)}
             for name in [*counterfactuals, "G0"]}
    eligible, previous = 0, False
    for t, step in enumerate(steps):
        row = step["forward"]
        obs = {k: decode(v) for k, v in row["obs"].items()}
        legal = [int(i) for i in np.flatnonzero(~obs["illegal_actions"].reshape(-1).numpy().astype(bool))]
        if generator_sha(base.generator) != row["generatorSha256"]:
            return {"status": "generator_mismatch", "decision": t}
        start = base.generator.get_state()
        action, base.hidden = base.policy.get_actions(obs=obs, hidden_state=base.hidden, rl2s=decode(row["rl2s"]),
                                                      time_idxs=decode(row["timeIdx"]), sample=True)
        raw = batcher.logits.clone()
        p = base.last_dist.probs
        proposals, rechoices, rejected = live_path(step, legal)
        gap = float((p[0, -1, -1].double() - torch_tensor(row["probs"])).abs().max())
        if int(action.item()) != proposals[0]:
            return {"status": "draw_mismatch", "decision": t, "liveProbabilityMaxAbs": gap}
        if gap != 0.:
            return {"status": "probability_mismatch", "decision": t, "liveProbabilityMaxAbs": gap}
        switch, tera = type_masks(obs["illegal_actions"].reshape(-1).bool())
        eligible += bool(switch.any() or tera.any())
        voluntary = bool(set(legal) - set(range(4, 9)))
        where = dict(voluntary=voluntary, after=voluntary and previous,
                     hazard=voluntary and step["state"]["player_conditions"] in HAZARDS, teraLegal=bool(tera.any()))
        check = torch.Generator().manual_seed(0); check.set_state(start.clone())
        if draw(p, check) != proposals[0]:
            return {"status": "draw_helper_mismatch", "decision": t}
        final_b, replayed = emulate(base, proposals[0], legal, rechoices, rejected, step["redraws"])
        if replayed != proposals:
            return {"status": "redraw_mismatch", "decision": t}
        add_mass(stats["G0"]["mass"], where, p[0, -1, -1], final_b)
        previous = voluntary and 4 <= step["commit"] <= 8
        for name, pair in counterfactuals.items():
            q = distribution(adjust_logits(raw, obs["illegal_actions"].bool(), pair)).probs
            s = stats[name]
            s["tv"].append(float((p[0, -1, -1].double() - q[0, -1, -1].double()).abs().sum() / 2))
            cand.generator.set_state(start.clone()); cand.last_dist = SimpleNamespace(probs=q)
            final_c, _ = emulate(cand, draw(q, cand.generator), legal, rechoices, rejected)
            add_mass(s["mass"], where, q[0, -1, -1], final_c)
            if final_c != final_b:
                s["changed"] += 1
                if s["first"] is None:s["first"] = t
                key = f"{kind(final_b)}->{kind(final_c)}"
                s["shift"][key] = s["shift"].get(key, 0) + 1
    return {"status": "reproduced", "decisions": len(steps), "offsetEligibleDecisions": eligible,
            "settings": {name: {"changedDecisions": s["changed"], "firstChange": s["first"], "shift": s["shift"],
                                "meanTV": float(np.mean(s["tv"])) if s["tv"] else 0., "mass": s["mass"]}
                         for name, s in stats.items()}}


MASS = ("voluntary", "voluntaryMass", "voluntaryExec", "after", "afterMass", "afterExec", "hazard", "hazardMass",
        "hazardExec", "teraLegal", "teraMass", "teraExec")


def add_mass(sums, where, probs, executed):
    """Switch probability mass and executed switches at voluntary / after-own-switch / hazard decisions; tera likewise."""
    switch, tera = float(probs[SWITCHES].sum()), float(probs[TERA].sum())
    for key, flag in where.items():
        if not flag:continue
        sums[key] += 1
        mass, hit = (tera, executed >= 9) if key == "teraLegal" else (switch, 4 <= executed <= 8)
        prefix = "tera" if key == "teraLegal" else key
        sums[prefix + "Mass"] += mass; sums[prefix + "Exec"] += hit


def mass_rates(sums):
    rate = lambda k, n: sums[k] / sums[n] if sums[n] else None
    return {"V": rate("voluntaryMass", "voluntary"), "A": rate("afterMass", "after"), "H": rate("hazardMass", "hazard"),
            "teraMass": rate("teraMass", "teraLegal"), "voluntaryExecRate": rate("voluntaryExec", "voluntary"),
            "afterExecRate": rate("afterExec", "after"), "hazardExecRate": rate("hazardExec", "hazard"),
            "teraExecRate": rate("teraExec", "teraLegal"), "counts": {k: sums[k] for k in ("voluntary", "after", "hazard", "teraLegal")}}


def degenerate(rates, base):
    """Pre-declared reach-time rule (magnitude-rule.json): obvious over-switching, switch loops, hazard switching or
    switch suppression, from counterfactual switch mass on B0 histories relative to e34 itself."""
    up = lambda k: rates[k] is not None and base[k] is not None and rates[k] >= 2 * base[k] and rates[k] >= base[k] + 0.15
    return {"overSwitching": up("V"), "switchLoops": up("A"), "hazardSwitching": up("H"),
            "switchSuppression": bool(base["V"] and rates["V"] <= base["V"] / 3)}


def offset_members(members):
    return {m["name"]: check_offsets(m["logitOffsets"]) for m in members if m.get("logitOffsets") is not None}


def reach(runs, checkpoint, source, out, policies=None, scan=None):
    """Every home POV of the given runs; e34 (G0) histories get every setting of `policies` (default: the runs' own
    registration) as counterfactuals, or of `scan` ({name: [switch, tera]}, any finite offsets: replay only, never a
    game); a candidate history must reproduce its own live path."""
    import torch
    torch.set_num_threads(1)
    from batch_server import load_policy
    from candidate_worker import policy_members
    members = policy_members(runs[0] / "policies.json", checkpoint)
    offsets = (offset_members(policy_members(policies or runs[0] / "policies.json", checkpoint)) if scan is None else
               {name: tuple(float(x) for x in pair) for name, pair in scan.items()})
    if scan is not None and (not offsets or any(len(p) != 2 or not all(math.isfinite(x) for x in p) for p in offsets.values())):
        raise ValueError("Scan settings need finite (switch, tera) pairs")
    live_offsets = offset_members(members)
    out.mkdir(parents=True, exist_ok=False)
    worker, batcher = load_policy(SimpleNamespace(out=out, checkpoint=checkpoint, backend="torch-cpu", source=source,
                                                  max_batch=1), next(m for m in members if m["name"] == "G0"))
    rows = []
    for run in runs:
        for line in (run / "worker-0/games.jsonl").read_text().splitlines():
            game = json.loads(line); slot = game["slot"]; model = slot["models"][slot["home"]]
            row = {"run": run.name, "id": game["id"], "slot": slot["slot"], "family": slot["family"], "home": slot["home"],
                   "model": model}
            if not (game["status"] == "completed" and not game["errors"] and not game["fallbacks"]):
                rows.append({**row, "status": "incomplete_game"}); continue
            trace = run / "server/decision-traces" / f"{game['id']}-{slot['home']}.jsonl"
            live = live_offsets.get(model)
            if live is None and model != "G0":raise ValueError("Unknown home model")
            try:
                result = replay_pov(worker, batcher, [json.loads(x) for x in trace.read_text().splitlines()],
                                    worker.side_seed(game["policySeed"], slot["home"]), live, offsets if live is None else {})
            except Exception as error:
                result = {"status": "replay_error", "error": f"{type(error).__name__}: {error}"}
            rows.append({**row, **result})
            print(json.dumps({k: v for k, v in rows[-1].items() if k != "settings"}), flush=True)
    done = [r for r in rows if r["status"] == "reproduced"]
    b0 = [r for r in done if r["model"] == "G0"]
    per = {}
    for name in offsets:
        decisions_ = sum(r["decisions"] for r in b0)
        per[name] = {"offsets": dict(zip(("switch", "tera"), offsets[name])), "policyId": policy_id(*offsets[name]),
                     "games": len(b0), "gamesChanged": sum(r["settings"][name]["changedDecisions"] > 0 for r in b0),
                     "decisions": decisions_, "changedDecisions": sum(r["settings"][name]["changedDecisions"] for r in b0),
                     "meanTV": (sum(r["settings"][name]["meanTV"] * r["decisions"] for r in b0) / decisions_) if decisions_ else None}
        per[name]["reachFraction"] = per[name]["gamesChanged"] / len(b0) if b0 else None
        per[name]["decisionChangeRate"] = per[name]["changedDecisions"] / decisions_ if decisions_ else None
        shift = {}
        for r in b0:
            for k, v in r["settings"][name]["shift"].items():shift[k] = shift.get(k, 0) + v
        per[name]["shift"] = shift
    total = lambda name: {k: sum(r["settings"][name]["mass"][k] for r in b0) for k in MASS}
    base = mass_rates(total("G0")) if b0 else None
    for name in per:
        rates = mass_rates(total(name)) if b0 else None
        per[name]["mass"] = rates
        per[name]["degenerate"] = degenerate(rates, base) if b0 else None
    report = {"schema": "uu-switch-tera-offsets-reach@1", "experiment": EXPERIMENT_ID, "games": len(rows),
              "reproduced": len(done), "statusCounts": {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})},
              "settings": per, "G0": base, "rows": rows}
    (out / "reach.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def winner(rows):
    """Pre-declared: highest family-weighted paired mean among valid settings; ties to the smaller |s|+|t|, then grid order."""
    order = [member_name(*pair) for pair in settings()]
    valid = [r for r in rows if r["valid"] and r["pairedMean"] is not None]
    if not valid:return None
    return min(valid, key=lambda r: (-r["pairedMean"], abs(r["offsets"]["switch"]) + abs(r["offsets"]["tera"]),
                                     order.index(r["name"])))["name"]


def analyze(runs, seed):
    """Each candidate arm against the shared B0 arm of the same slots."""
    from format_alias import screen
    groups = {}
    for run in runs:
        job = json.loads((run / "job.json").read_bytes())
        arms = {(s["arm"], s["models"][s["home"]]) for s in job["progressSlots"]}
        if len(arms) != 1:raise ValueError("One arm and home model per block")
        groups.setdefault(arms.pop(), []).append(run)
    b0 = groups.pop(("B0", "G0"))
    members = offset_members(json.loads((runs[0] / "policies.json").read_bytes()))
    rows = []
    for (arm, name), arm_runs in sorted(groups.items(), key=lambda kv: kv[0][1]):
        if arm != "B1" or name not in members:raise ValueError("Unknown candidate arm")
        s = screen(b0 + arm_runs, seed)
        rows.append({"name": name, "offsets": dict(zip(("switch", "tera"), members[name])), "policyId": policy_id(*members[name]),
                     "runs": [r.name for r in b0 + arm_runs], "valid": bool(s.get("validProgressScreen")),
                     "pairedMean": s["paired"]["mean"], "ci95": s["paired"]["ci95"], "families": s["paired"]["families"],
                     "pairs": s["paired"]["pairs"], "permutationP": s["paired"]["permutationP"],
                     "candidateScore": s["candidateScore"], "failedGames": s["failedGames"],
                     "censoredGames": s.get("censoredGames"), "conservative": s.get("conservative", {}).get("paired"),
                     "summary": s})
    return {"schema": "uu-switch-tera-offsets-analysis@1", "experiment": EXPERIMENT_ID, "seed": seed, "arms": rows,
            "winner": winner(rows)}


def pov_diagnostics(rows):
    """Switching and tera on one home POV, from the forward-time states and committed indices. Hazards are read from
    the state's side-condition field, which keeps only the most recent condition (an undercount, equal across arms)."""
    from format_alias import decisions, decode
    steps = decisions(rows)
    out = dict(decisions=len(steps), voluntaryDecisions=0, voluntarySwitches=0, switchBacks=0, hazardSwitchIns=0,
               hazardEntryHpLoss=0., teraDecision=None)
    switched = []
    for step in steps:
        illegal = decode(step["forward"]["obs"]["illegal_actions"]).reshape(-1).bool()
        voluntary = bool((~illegal[MOVES]).any() or (~illegal[TERA]).any())
        out["voluntaryDecisions"] += voluntary
        switched.append(voluntary and 4 <= step["commit"] <= 8)
    active = [step["state"]["player_active_pokemon"]["name"] for step in steps]
    for t, step in enumerate(steps):
        if step["commit"] >= 9 and out["teraDecision"] is None:out["teraDecision"] = t
        if not switched[t]:continue
        out["voluntarySwitches"] += 1
        if t + 1 < len(steps) and step["state"]["player_conditions"] in HAZARDS:
            out["hazardSwitchIns"] += 1
            target = steps[t + 1]["state"]["player_active_pokemon"]
            entry = next((p["hp_pct"] for p in step["state"]["available_switches"] if p["name"] == target["name"]), None)
            if entry is not None:out["hazardEntryHpLoss"] += max(0., entry - target["hp_pct"])
        if t + 2 < len(steps) and switched[t + 1] and active[t + 1] != active[t] and active[t + 2] == active[t]:
            out["switchBacks"] += 1
    return out


def diagnostics(runs):
    """Per arm (home model): rates over complete home POVs; never a strength surrogate."""
    arms = {}
    for run in runs:
        for line in (run / "worker-0/games.jsonl").read_text().splitlines():
            game = json.loads(line); slot = game["slot"]
            if not (game["status"] == "completed" and not game["errors"] and not game["fallbacks"]):continue
            trace = run / "server/decision-traces" / f"{game['id']}-{slot['home']}.jsonl"
            d = pov_diagnostics([json.loads(x) for x in trace.read_text().splitlines()])
            key = ("confirm:" if run.name.startswith("C") else "search:") + slot["models"][slot["home"]]
            a = arms.setdefault(key, dict(games=0, decisions=0, voluntaryDecisions=0, voluntarySwitches=0, switchBacks=0,
                                          hazardSwitchIns=0, hazardEntryHpLoss=0., teraGames=0, teraDecisionSum=0))
            a["games"] += 1
            for k in ("decisions", "voluntaryDecisions", "voluntarySwitches", "switchBacks", "hazardSwitchIns", "hazardEntryHpLoss"):
                a[k] += d[k]
            if d["teraDecision"] is not None:a["teraGames"] += 1; a["teraDecisionSum"] += d["teraDecision"]
    for a in arms.values():
        a.update(voluntarySwitchRate=a["voluntarySwitches"] / max(a["voluntaryDecisions"], 1),
                 switchBackRate=a["switchBacks"] / max(a["voluntaryDecisions"], 1),
                 hazardSwitchInsPerGame=a["hazardSwitchIns"] / max(a["games"], 1),
                 hazardEntryHpLossPerGame=a["hazardEntryHpLoss"] / max(a["games"], 1),
                 teraGameRate=a["teraGames"] / max(a["games"], 1),
                 meanTeraDecision=a["teraDecisionSum"] / a["teraGames"] if a["teraGames"] else None)
    return {"schema": "uu-switch-tera-offsets-diagnostics@1", "experiment": EXPERIMENT_ID, "arms": arms}


def veto(candidate, baseline):
    """Pre-declared diagnostic veto on the confirmation arms: systematic switch cycling or hazard losses."""
    cycling = (candidate["switchBackRate"] >= 2 * baseline["switchBackRate"]
               and candidate["switchBackRate"] - baseline["switchBackRate"] >= 0.02)
    hazard = (candidate["hazardEntryHpLossPerGame"] >= 1.5 * baseline["hazardEntryHpLossPerGame"]
              and candidate["hazardEntryHpLossPerGame"] - baseline["hazardEntryHpLossPerGame"] >= 0.25)
    return {"switchCycling": bool(cycling), "hazardLosses": bool(hazard)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("reach")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--checkpoint", required=True, type=Path)
    r.add_argument("--source", required=True, type=Path)
    r.add_argument("--policies", type=Path, help="counterfactual settings (default: the runs' own policies.json)")
    r.add_argument("--settings", type=Path, help="scan only: JSON {name: [switch, tera]} replayed instead of members")
    r.add_argument("runs", nargs="+", type=Path)
    s = sub.add_parser("analyze")
    s.add_argument("--seed", required=True, type=int)
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("runs", nargs="+", type=Path)
    d = sub.add_parser("diagnostics")
    d.add_argument("--out", required=True, type=Path)
    d.add_argument("runs", nargs="+", type=Path)
    a = parser.parse_args()
    if a.command == "reach":
        report = reach(a.runs, a.checkpoint, a.source, a.out, a.policies,
                       json.loads(a.settings.read_bytes()) if a.settings else None)
        print(json.dumps({k: v for k, v in report.items() if k != "rows"}))
    else:
        report = analyze(a.runs, a.seed) if a.command == "analyze" else diagnostics(a.runs)
        with a.out.open("x") as stream:json.dump(report, stream, indent=2)
        print(json.dumps({k: v for k, v in report.items() if k != "arms"} | (
            {"arms": [{k: x[k] for k in ("name", "pairedMean", "ci95", "valid")} for x in report["arms"]]}
            if a.command == "analyze" else {})))
