"""uu_format_alias_v1: frozen e34 sees the existing <gen9ou> format token in its policy observation only.

Opt-in per policy member (`observationAlias`); off by default. The battle, teams, legal actions,
simulator, usage stats and team preview stay Gen 9 UU: only word 0 of the client's own observation
text (the format field) is renamed before the unchanged tokenizer runs. Never alias via
metamon.config.FORMAT_ALIASES, which also feeds the env format, preview and usage-stat loading.

`reach` replays the candidate on complete B0 histories under identical policy randomness.
`screen` scores the registered paired B0/B1 screen with the existing progress analyzer.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ALIAS_ID = "uu_format_alias_v1"
POLICY_ID = "metamon:Kakuna:epoch34+" + ALIAS_ID
ACTUAL, PRESENTED = "gen9uu", "gen9ou"


class FormatAliasBase:
    """Wraps one client's untokenized observation space; delegates everything else."""
    def __init__(self, base):
        self._base = base

    def __getattr__(self, name):
        return getattr(self._base, name)

    def reset(self):
        self._base.reset()

    def state_to_obs(self, state):
        import numpy as np
        obs = self._base.state_to_obs(state)
        words = obs["text"].item().split(" ")
        if state.format != ACTUAL or state.agent_format != ACTUAL or words[0] != f"<{ACTUAL}>":
            raise ValueError("Format alias requires a Gen 9 UU battle with its format field at word 0")
        words[0] = f"<{PRESENTED}>"
        obs["text"] = np.array(" ".join(words), dtype=np.str_)
        return obs


def check_tokens(tokenizer):
    """Abort conditions: the presented token must be known and the actual one unknown."""
    from metamon.tokenizer.tokenizer import UNKNOWN_TOKEN
    actual, presented = tokenizer[f"<{ACTUAL}>"], tokenizer[f"<{PRESENTED}>"]
    if presented == UNKNOWN_TOKEN or actual != UNKNOWN_TOKEN:
        raise ValueError(f"Alias abort: <{PRESENTED}>={presented}, <{ACTUAL}>={actual}")
    return {"actual": actual, "presented": presented, "unknown": UNKNOWN_TOKEN}


def install(policy):
    """Alias one client policy's own (deep-copied) observation space in place."""
    from metamon.interface import TokenizedObservationSpace
    space = policy.model.observation_space
    if type(space) is not TokenizedObservationSpace or isinstance(space.base_obs_space, FormatAliasBase):
        raise ValueError("One unaliased tokenized client observation space required")
    check_tokens(space.tokenizer)
    space.base_obs_space = FormatAliasBase(space.base_obs_space)
    return policy


def generator_sha(generator):
    return hashlib.sha256(bytes(generator.get_state().numpy())).hexdigest()


def encode(tensor):
    return {"dtype": str(tensor.dtype).removeprefix("torch."), "data": tensor.cpu().tolist()}


def decode(value):
    import torch
    return torch.tensor(value["data"], dtype=getattr(torch, value["dtype"]))


def snapshot(battle):
    from metamon.interface import UniversalState
    return UniversalState.from_Battle(battle).to_dict()


def install_trace(policy, path, state=snapshot):
    """Log each proposal's state, model input, draw, redraw and commit for one session; behavior is unchanged."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("x")
    def write(row):
        stream.write(json.dumps(row, allow_nan=False) + "\n"); stream.flush()
    submit, redraw, commit, propose = policy.policy.get_actions, policy.redraw, policy.commit, policy.propose

    def traced_propose(battle, request, rechoose=False):
        if not rechoose:write({"event": "state", "state": state(battle)})
        return propose(battle, request, rechoose)

    def get_actions(**kw):
        row = {"event": "forward", "generatorSha256": generator_sha(policy.generator),
               "obs": {k: encode(v) for k, v in kw["obs"].items()},
               "rl2s": encode(kw["rl2s"]), "timeIdx": encode(kw["time_idxs"])}
        action, hidden = submit(**kw)
        row.update(action=int(action.item()), probs=policy.last_dist.probs[0, -1, -1].float().cpu().tolist())
        write(row)
        return action, hidden

    def traced_redraw(legal):
        row = {"event": "redraw", "legal": [int(x) for x in legal], "generatorSha256": generator_sha(policy.generator)}
        row["action"] = int(redraw(legal))
        write(row)
        return row["action"]

    def traced_commit(choice):
        write({"event": "commit", "index": int(policy.resolve_index(choice))})
        return commit(choice)

    policy.policy.get_actions, policy.redraw, policy.commit = get_actions, traced_redraw, traced_commit
    policy.propose = traced_propose
    policy.trace_stream = stream
    return policy


def decisions(rows):
    """Group one session trace into committed decisions: forward-time state, forward, redraws, commit."""
    result, current = [], None
    for row in rows:
        if row["event"] == "state":
            if current is not None:raise ValueError("Proposal before the previous decision committed")
            current = {"state": row["state"], "redraws": []}
        elif current is None or (row["event"] == "forward") == ("forward" in current):
            raise ValueError("Trace events out of order")
        elif row["event"] == "forward":
            current["forward"] = row
        elif row["event"] == "redraw":
            current["redraws"].append(row)
        elif row["event"] == "commit":
            current["commit"] = row["index"]; result.append(current); current = None
        else:
            raise ValueError("Unknown trace event")
    if current is not None:raise ValueError("Uncommitted final decision")
    return result


def live_path(step, legal):
    """Live proposals; the illegal-draw redraw (if any) precedes simulator rechoices of rejected picks."""
    first = step["forward"]["action"]
    proposals = [first] + [row["action"] for row in step["redraws"]]
    offset = int(first not in legal)
    if offset and (not step["redraws"] or sorted(step["redraws"][0]["legal"]) != sorted(legal)):
        raise ValueError("Illegal first draw lacks its legal-mask redraw")
    return proposals, step["redraws"][offset:], proposals[offset:-1]


def emulate(client, first, legal, rechoices, rejected, expected=None):
    """The worker's own draw/redraw rule; a different accepted choice ends the rechoice chain."""
    proposals, action = [first], first
    rows = iter(expected or ())
    def draw(allowed):
        row = next(rows, None)
        if row is not None and generator_sha(client.generator) != row["generatorSha256"]:
            raise ValueError("Redraw generator state differs from live")
        proposals.append(int(client.redraw(allowed)))
        return proposals[-1]
    if action not in legal:action = draw(legal)
    for row, refused in zip(rechoices, rejected):
        if action != refused:break
        action = draw(row["legal"])
    return action, proposals


def replay_pov(worker, batcher, trace_rows, seed):
    """Coupled baseline/candidate replay of one complete POV. Each decision restores the candidate's
    generator to the baseline's decision-start state; histories stay identical until the first change."""
    import numpy as np
    from batched_inference import client_policy
    from metamon.interface import UniversalState
    steps = decisions(trace_rows)
    base, cand = client_policy(worker, batcher, seed), install(client_policy(worker, batcher, seed))
    plain = base.model.observation_space
    tv = []
    for t, step in enumerate(steps):
        row, raw = step["forward"], step["state"]
        state = UniversalState.from_dict(raw)
        live = {k: decode(v) for k, v in row["obs"].items()}
        legal = [int(i) for i in np.flatnonzero(~live["illegal_actions"].reshape(-1).numpy().astype(bool))]
        rebuilt, aliased = plain.state_to_obs(state), cand.model.observation_space.state_to_obs(state)
        for key, value in rebuilt.items():
            if not np.array_equal(value, live[key].reshape(value.shape).numpy()):
                return {"status": "disabled_identity_mismatch", "decision": t, "key": key}
        if ({k for k in aliased if not np.array_equal(aliased[k], rebuilt[k])} != {"text_tokens"}
                or np.flatnonzero(aliased["text_tokens"] != rebuilt["text_tokens"]).tolist() != [0]):
            return {"status": "alias_scope_violation", "decision": t}
        if generator_sha(base.generator) != row["generatorSha256"]:
            return {"status": "generator_mismatch", "decision": t}
        start = base.generator.get_state()
        cinputs = dict(live); cinputs["text_tokens"] = live["text_tokens"].clone()
        cinputs["text_tokens"][..., 0] = int(aliased["text_tokens"][0])
        common = {"rl2s": decode(row["rl2s"]), "time_idxs": decode(row["timeIdx"]), "sample": True}
        draws = {}
        for name, client, obs in (("base", base, live), ("cand", cand, cinputs)):
            client.generator.set_state(start.clone())
            action, client.hidden = client.policy.get_actions(obs=obs, hidden_state=client.hidden, **common)
            draws[name] = int(action.item())
            if name == "base":
                p = client.last_dist.probs[0, -1, -1].double()
                proposals, rechoices, rejected = live_path(step, legal)
                if draws["base"] != proposals[0]:
                    return {"status": "baseline_draw_mismatch", "decision": t,
                            "liveProbabilityMaxAbs": float((p - torch_tensor(row["probs"])).abs().max())}
                final_b, replayed = emulate(base, draws["base"], legal, rechoices, rejected, step["redraws"])
                if replayed != proposals:
                    return {"status": "baseline_redraw_mismatch", "decision": t}
        q = cand.last_dist.probs[0, -1, -1].double()
        tv.append(float((p - q).abs().sum() / 2))
        final_c, _ = emulate(cand, draws["cand"], legal, rechoices, rejected)
        if final_c != final_b:
            return {"status": "diverged", "decision": t, "decisions": len(steps), "turn": raw.get("turn"),
                    "baseline": final_b, "candidate": final_c, "meanTV": float(np.mean(tv)), "maxTV": max(tv)}
    return {"status": "no_change", "decisions": len(steps), "meanTV": float(np.mean(tv)) if tv else 0.,
            "maxTV": max(tv) if tv else 0.}


def torch_tensor(values):
    import torch
    return torch.tensor(values, dtype=torch.float64)


def reach(runs, checkpoint, source, out):
    """Home-POV reach over every complete B0 game; failures are recorded, never dropped."""
    from types import SimpleNamespace
    import torch
    torch.set_num_threads(1)
    from batch_server import load_policy
    from candidate_worker import policy_members
    members = policy_members(runs[0] / "policies.json", checkpoint)
    base = next(m for m in members if m["name"] == "G0")
    out.mkdir(parents=True, exist_ok=False)
    args = SimpleNamespace(out=out, checkpoint=checkpoint, backend="torch-cpu", source=source, max_batch=1)
    worker, batcher = load_policy(args, base)
    tokens = check_tokens(worker_tokenizer(batcher))
    rows = []
    for run in runs:
        job = json.loads((run / "job.json").read_bytes())
        for line in (run / "worker-0/games.jsonl").read_text().splitlines():
            game = json.loads(line); slot = game["slot"]
            row = {"run": run.name, "id": game["id"], "slot": slot["slot"], "family": slot["family"], "home": slot["home"]}
            if slot["arm"] != "B0":raise ValueError("Reach replays B0 histories only")
            if not (game["status"] == "completed" and not game["errors"] and not game["fallbacks"]):
                rows.append({**row, "status": "incomplete_game"}); continue
            trace = run / "server/decision-traces" / f"{game['id']}-{slot['home']}.jsonl"
            trace_rows = [json.loads(x) for x in trace.read_text().splitlines()]
            try:
                result = replay_pov(worker, batcher, trace_rows, worker.side_seed(game["policySeed"], slot["home"]))
            except Exception as error:
                result = {"status": "replay_error", "error": f"{type(error).__name__}: {error}"}
            rows.append({**row, **result})
            print(json.dumps(rows[-1]), flush=True)
    complete = [r for r in rows if r["status"] in ("diverged", "no_change")]
    report = {"schema": "uu-format-alias-reach@1", "alias": ALIAS_ID, "tokens": tokens, "games": len(rows),
              "reproduced": len(complete), "diverged": sum(r["status"] == "diverged" for r in rows),
              "statusCounts": {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})},
              "rows": rows}
    report["reachFraction"] = report["diverged"] / len(complete) if complete else None
    report["meanDecisionTV"] = (sum(r["meanTV"] * (r["decision"] + 1 if r["status"] == "diverged" else r["decisions"]) for r in complete)
                                / sum(r["decision"] + 1 if r["status"] == "diverged" else r["decisions"] for r in complete)) if complete else None
    (out / "reach.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def worker_tokenizer(batcher):
    return batcher.base.model.observation_space.tokenizer


def screen(runs, seed_job):
    """Combine B0 and B1 block runs; reuse progress_eval.summarize (equal family weights, family bootstrap)."""
    from progress_eval import summarize
    jobs = [json.loads((run / "job.json").read_bytes()) for run in runs]
    games = [json.loads(line) for run in runs for line in (run / "worker-0/games.jsonl").read_text().splitlines()]
    slots = [slot for job in jobs for slot in job["progressSlots"]]
    if len({s["id"] for s in slots}) != len(slots):raise ValueError("Duplicate screen slot")
    job = {"progressSlots": slots, "policies": jobs[0]["policies"], "seed": seed_job,
           "purpose": "progress", "progressCensoring": jobs[0].get("progressCensoring")}
    if any(j["policies"] != job["policies"] or j.get("progressCensoring") != job["progressCensoring"] for j in jobs):
        raise ValueError("Screen runs disagree on policies or censoring")
    return summarize(job, games)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("reach")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--checkpoint", required=True, type=Path)
    r.add_argument("--source", required=True, type=Path)
    r.add_argument("runs", nargs="+", type=Path)
    s = sub.add_parser("screen")
    s.add_argument("--seed", required=True, type=int)
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("runs", nargs="+", type=Path)
    a = parser.parse_args()
    if a.command == "reach":
        report = reach(a.runs, a.checkpoint, a.source, a.out)
        print(json.dumps({k: v for k, v in report.items() if k != "rows"}))
    else:
        report = screen(a.runs, a.seed)
        with a.out.open("x") as stream:json.dump(report, stream, indent=2)
        print(json.dumps(report))
