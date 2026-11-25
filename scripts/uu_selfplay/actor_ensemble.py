"""uu_actor_ensemble_v1: a fixed equal-weight mixture of fine-tuned actor policies; no learned parameter, no critic, no router.

Opt-in per policy member (`actorEnsemble`: {"members": [{name, path, epoch, sha256, policyId}, ...]}); off by default.
The client keeps the e34 base worker, so observation, legal mask, sampling, legal-only redraw and trapped rechoice code are
unchanged. At each forward, after the e34 distribution, the client's sampling probabilities become mean_k p_k: p_k is
component k's own MetamonDiscrete distribution (its own MetamonMaskedActor on the shared legal mask, temperature 1,
Metamon's own clip), from the same observation, rl2 and time index and the component's own recurrent state for this client.
The Batcher's multinomial (every gamma, primary executes) then reads the mixed probabilities, as for the offsets hook.
Components load once per process (`preload`); each client keeps its own component caches.

`reach` replays complete home POVs: on a B0 (e34) history the mixture draws from the same decision-start generator
(coupled counterfactual, first change is a first change in the game); a candidate history must reproduce its own live
probabilities and draws through the real path. It also reports member disagreement and per-decision CPU latency/memory.
`analyze` scores the candidate arm against the shared B0 arm with progress_eval.summarize.
"""
import argparse
import hashlib
import json
import resource
import time
from pathlib import Path
from types import SimpleNamespace

EXPERIMENT_ID = "uu_actor_ensemble_v1"
RULE = "uu-actor-ensemble@1:equal-weight-arithmetic-mean-of-member-probabilities"
KEYS = {"name", "path", "epoch", "sha256", "policyId"}
COMPONENTS = {}  # sha256 -> loaded component (one copy per process)


def check_members(members):
    if (not isinstance(members, list) or len(members) not in (2, 3) or any(not isinstance(m, dict) or set(m) != KEYS for m in members)
            or len({m["sha256"] for m in members}) != len(members)):
        raise ValueError("Two or three distinct checkpoint members with name/path/epoch/sha256/policyId required")
    return members


def digest(members):
    return hashlib.sha256(json.dumps([RULE, [m["sha256"] for m in check_members(members)]], separators=(",", ":")).encode()).hexdigest()


def policy_id(members):
    return f"metamon:ActorEnsemble:{EXPERIMENT_ID}:{digest(members)[:16]}"


def typed_identity(member_weights):
    """Candidate identity from the ordered member tensor identities (uu-model-tensors@1) and the rule."""
    return hashlib.sha256(b"uu-actor-ensemble@1\0" + json.dumps([RULE, member_weights], separators=(",", ":")).encode()).hexdigest()


def preload(spec, source):
    """Load each component once (CPU, one thread), hash-checked immediately before load."""
    import torch
    from export_candidate import digest as file_digest
    from torch_backend import TorchBackend
    for m in check_members(spec["members"]):
        if m["sha256"] in COMPONENTS:continue
        if file_digest(Path(m["path"])) != m["sha256"]:
            raise ValueError("Ensemble member checkpoint hash mismatch")
        backend = TorchBackend("torch-cpu", Path(m["path"]), source, 0)
        torch.set_num_threads(1)
        if backend.device.type != "cpu":raise ValueError("Ensemble members run on CPU")
        COMPONENTS[m["sha256"]] = backend
    return [COMPONENTS[m["sha256"]] for m in spec["members"]]


def install(policy, spec):
    """Attach preloaded components to a batched client policy (the Batcher reads policy.actor_ensemble)."""
    policy.actor_ensemble = [COMPONENTS[m["sha256"]] for m in check_members(spec["members"])]
    return policy


def component_probabilities(owner, obs, rl2s, time_idxs):
    """Each component's own distribution for one client row; advances that client's component caches."""
    import torch
    components = owner.actor_ensemble
    if not hasattr(owner, "ensemble_hidden"):
        owner.ensemble_hidden = [c.policy.traj_encoder.init_hidden_state(1, c.device) for c in components]
    result = []
    with torch.no_grad():
        for k, c in enumerate(components):
            _, owner.ensemble_hidden[k] = c.policy.get_actions(obs=obs, rl2s=rl2s, time_idxs=time_idxs,
                                                               hidden_state=owner.ensemble_hidden[k], sample=False)
            result.append(c.last_dist.probs.detach().float())
    return result


def mixture(probabilities):
    import torch
    return torch.stack(probabilities).mean(0)


def ensemble_probabilities(owners, obs, rl2s, time_idxs, probabilities):
    """Batcher hook: rows of ensemble clients get the member mixture; other rows keep theirs."""
    result = probabilities.clone()
    for i, owner in enumerate(owners):
        if getattr(owner, "actor_ensemble", None) is None:continue
        row = component_probabilities(owner, {k: v[i:i + 1] for k, v in obs.items()}, rl2s[i:i + 1], time_idxs[i:i + 1])
        result[i:i + 1] = mixture(row).to(result.dtype)
    return result


def tv(p, q):
    return float((p.double() - q.double()).abs().sum() / 2)


def replay_pov(worker, batcher, components, trace_rows, seed, live):
    """Coupled replay of one complete POV (see module doc). `live` marks a candidate history."""
    import numpy as np
    import torch
    from batched_inference import client_policy
    from format_alias import decisions, decode, emulate, generator_sha, live_path, torch_tensor
    from switch_tera_offsets import draw, kind
    steps = decisions(trace_rows)
    base, cand = client_policy(worker, batcher, seed), client_policy(worker, batcher, seed)
    if live:base.actor_ensemble = components
    shadow = SimpleNamespace(actor_ensemble=components)
    s = dict(changed=0, first=None, tv=[], memberTV=[], memberArgmaxDiffer=0, mixArgmaxDiffer=0, shift={}, seconds=[])
    for t, step in enumerate(steps):
        row = step["forward"]
        obs = {k: decode(v) for k, v in row["obs"].items()}
        rl2s, times = decode(row["rl2s"]), decode(row["timeIdx"])
        legal = [int(i) for i in np.flatnonzero(~obs["illegal_actions"].reshape(-1).numpy().astype(bool))]
        if generator_sha(base.generator) != row["generatorSha256"]:
            return {"status": "generator_mismatch", "decision": t}
        start = base.generator.get_state()
        action, base.hidden = base.policy.get_actions(obs=obs, hidden_state=base.hidden, rl2s=rl2s, time_idxs=times, sample=True)
        p = base.last_dist.probs
        proposals, rechoices, rejected = live_path(step, legal)
        gap = float((p[0, -1, -1].double() - torch_tensor(row["probs"])).abs().max())
        if int(action.item()) != proposals[0]:
            return {"status": "draw_mismatch", "decision": t, "liveProbabilityMaxAbs": gap}
        if gap != 0.:
            return {"status": "probability_mismatch", "decision": t, "liveProbabilityMaxAbs": gap}
        check = torch.Generator().manual_seed(0); check.set_state(start.clone())
        if draw(p, check) != proposals[0]:
            return {"status": "draw_helper_mismatch", "decision": t}
        final_b, replayed = emulate(base, proposals[0], legal, rechoices, rejected, step["redraws"])
        if replayed != proposals:
            return {"status": "redraw_mismatch", "decision": t}
        if live:continue
        clock = time.perf_counter()
        members = component_probabilities(shadow, obs, rl2s, times)
        s["seconds"].append(time.perf_counter() - clock)
        q = mixture(members)
        e34, last = p[0, -1, -1], [m[0, -1, -1] for m in members]
        s["tv"].append(tv(e34, q[0, -1, -1]))
        s["memberTV"].append(sum(tv(a, b) for i, a in enumerate(last) for b in last[i + 1:]) / max(len(last) * (len(last) - 1) / 2, 1))
        s["memberArgmaxDiffer"] += len({int(m.argmax()) for m in last}) > 1
        s["mixArgmaxDiffer"] += int(q[0, -1, -1].argmax()) != int(e34.argmax())
        cand.generator.set_state(start.clone()); cand.last_dist = SimpleNamespace(probs=q)
        final_c, _ = emulate(cand, draw(q, cand.generator), legal, rechoices, rejected)
        if final_c != final_b:
            s["changed"] += 1
            if s["first"] is None:s["first"] = t
            key = f"{kind(final_b)}->{kind(final_c)}"
            s["shift"][key] = s["shift"].get(key, 0) + 1
    out = {"status": "reproduced", "decisions": len(steps)}
    if not live:
        out.update(changedDecisions=s["changed"], firstChange=s["first"], shift=s["shift"], memberArgmaxDiffer=s["memberArgmaxDiffer"],
                   mixArgmaxDiffer=s["mixArgmaxDiffer"], meanTV=float(np.mean(s["tv"])) if s["tv"] else 0.,
                   memberMeanTV=float(np.mean(s["memberTV"])) if s["memberTV"] else 0., memberSeconds=s["seconds"])
    return out


def ensemble_member(members):
    found = [m for m in members if m.get("actorEnsemble") is not None]
    if len(found) != 1:raise ValueError("Exactly one registered ensemble member required")
    return found[0]


def reach(runs, checkpoint, source, out, policies=None):
    """Every home POV of the runs: e34 (G0) histories get the registered mixture as counterfactual; a candidate history
    must reproduce its own live path."""
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from batch_server import load_policy
    from candidate_worker import policy_members
    members = policy_members(runs[0] / "policies.json", checkpoint)
    spec = ensemble_member(policy_members(policies or runs[0] / "policies.json", checkpoint))
    out.mkdir(parents=True, exist_ok=False)
    worker, batcher = load_policy(SimpleNamespace(out=out, checkpoint=checkpoint, backend="torch-cpu", source=source, max_batch=1),
                                  next(m for m in members if m["name"] == "G0"))
    components = preload(spec["actorEnsemble"], source)
    live_names = {m["name"] for m in members if m.get("actorEnsemble") is not None}
    rows = []
    for run in runs:
        for line in (run / "worker-0/games.jsonl").read_text().splitlines():
            game = json.loads(line); slot = game["slot"]; model = slot["models"][slot["home"]]
            row = {"run": run.name, "id": game["id"], "slot": slot["slot"], "family": slot["family"], "home": slot["home"], "model": model}
            if not (game["status"] == "completed" and not game["errors"] and not game["fallbacks"]):
                rows.append({**row, "status": "incomplete_game"}); continue
            if model != "G0" and model not in live_names:raise ValueError("Unknown home model")
            trace = run / "server/decision-traces" / f"{game['id']}-{slot['home']}.jsonl"
            try:
                result = replay_pov(worker, batcher, components, [json.loads(x) for x in trace.read_text().splitlines()],
                                    worker.side_seed(game["policySeed"], slot["home"]), model != "G0")
            except Exception as error:
                result = {"status": "replay_error", "error": f"{type(error).__name__}: {error}"}
            rows.append({**row, **result})
            print(json.dumps({k: v for k, v in rows[-1].items() if k != "memberSeconds"}), flush=True)
    b0 = [r for r in rows if r["status"] == "reproduced" and r["model"] == "G0"]
    decisions_ = sum(r["decisions"] for r in b0)
    seconds = [x for r in b0 for x in r.pop("memberSeconds")]
    weighted = lambda key: sum(r[key] * r["decisions"] for r in b0) / decisions_ if decisions_ else None
    shift = {}
    for r in b0:
        for k, v in r["shift"].items():shift[k] = shift.get(k, 0) + v
    summary = {"name": spec["name"], "policyId": spec["policyId"], "members": [m["sha256"] for m in spec["actorEnsemble"]["members"]],
               "games": len(b0), "gamesChanged": sum(r["changedDecisions"] > 0 for r in b0), "decisions": decisions_,
               "changedDecisions": sum(r["changedDecisions"] for r in b0), "meanTV": weighted("meanTV"),
               "memberMeanTV": weighted("memberMeanTV"), "memberArgmaxDisagreementRate": sum(r["memberArgmaxDiffer"] for r in b0) / decisions_ if decisions_ else None,
               "mixtureVsE34ArgmaxRate": sum(r["mixArgmaxDiffer"] for r in b0) / decisions_ if decisions_ else None, "shift": shift}
    summary["reachFraction"] = summary["gamesChanged"] / len(b0) if b0 else None
    summary["decisionChangeRate"] = summary["changedDecisions"] / decisions_ if decisions_ else None
    cost = {"decisions": len(seconds), "componentForwardSecondsMedian": float(np.median(seconds)) if seconds else None,
            "componentForwardSecondsP95": float(np.percentile(seconds, 95)) if seconds else None,
            "componentForwardSecondsMax": max(seconds) if seconds else None, "torchThreads": torch.get_num_threads(),
            "peakRssGiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}
    report = {"schema": "uu-actor-ensemble-reach@1", "experiment": EXPERIMENT_ID, "games": len(rows),
              "reproduced": sum(r["status"] == "reproduced" for r in rows),
              "statusCounts": {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})},
              "ensemble": summary, "cost": cost, "rows": rows}
    (out / "reach.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def analyze(runs, seed):
    """The candidate arm against the shared B0 arm of the same slots."""
    from format_alias import screen
    groups = {}
    for run in runs:
        job = json.loads((run / "job.json").read_bytes())
        arms = {(s["arm"], s["models"][s["home"]]) for s in job["progressSlots"]}
        if len(arms) != 1:raise ValueError("One arm and home model per block")
        groups.setdefault(arms.pop(), []).append(run)
    b0 = groups.pop(("B0", "G0"))
    if len(groups) != 1 or next(iter(groups))[0] != "B1":raise ValueError("Exactly one candidate arm")
    (arm, name), arm_runs = next(iter(groups.items()))
    s = screen(b0 + arm_runs, seed)
    return {"schema": "uu-actor-ensemble-analysis@1", "experiment": EXPERIMENT_ID, "seed": seed, "arms": [{
        "name": name, "runs": [r.name for r in b0 + arm_runs], "valid": bool(s.get("validProgressScreen")),
        "pairedMean": s["paired"]["mean"], "ci95": s["paired"]["ci95"], "families": s["paired"]["families"],
        "pairs": s["paired"]["pairs"], "permutationP": s["paired"]["permutationP"], "candidateScore": s["candidateScore"],
        "failedGames": s["failedGames"], "censoredGames": s.get("censoredGames"),
        "conservative": s.get("conservative", {}).get("paired"), "summary": s}]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("reach")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--checkpoint", required=True, type=Path)
    r.add_argument("--source", required=True, type=Path)
    r.add_argument("--policies", type=Path, help="registered ensemble (default: the runs' own policies.json)")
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
        report = reach(a.runs, a.checkpoint, a.source, a.out, a.policies)
        print(json.dumps({k: v for k, v in report.items() if k != "rows"}))
    else:
        if a.command == "analyze":report = analyze(a.runs, a.seed)
        else:
            from switch_tera_offsets import diagnostics
            report = dict(diagnostics(a.runs), schema="uu-actor-ensemble-diagnostics@1", experiment=EXPERIMENT_ID)
        with a.out.open("x") as stream:json.dump(report, stream, indent=2)
        print(json.dumps({k: v for k, v in report.items() if k != "arms"} | (
            {"arms": [{k: x[k] for k in ("name", "pairedMean", "ci95", "valid")} for x in report["arms"]]} if a.command == "analyze" else {})))
