"""Opt-in recorded-game qualification of the actual live ensemble boundary.

Run from the project root with --out under tmp/ and --ensemble-config. Refuses
an active live game and holds the existing exclusive offline model lock. Uses
exposed parity fixtures only; it never starts games or changes live config.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from common import (ROOT, OUT, SOURCE, COHORT, DEFAULT_GAMES, ObservationPath,
                    digest, replay, setup)


def qualify(out, config):
    import numpy as np
    import torch
    from types import SimpleNamespace
    from actor_ensemble import preload, component_probabilities, mixture
    from displayed_pick import shown, action_id
    from action_probs import choice_token
    from mlx_ensemble import read_config
    from mlx_worker import install, worker_module, WEIGHTS, input_digest
    from parity import compare
    members = read_config(config)
    assert members is not None
    worker = worker_module()
    install(worker, SOURCE, WEIGHTS, ensemble=members)
    # This constructor and get_actions are the production flag-ON path.
    policy = worker.KakunaPolicy(None, 123)
    off_worker = worker_module()
    install(off_worker, SOURCE, WEIGHTS)
    off = off_worker.KakunaPolicy(None, 123)
    spec = {'members': [dict(name=f'member-{i}', path=str(m['checkpoint']), epoch=e,
                            sha256=m['sha256'], policyId=f'fixture-{i}')
                        for i, (m,e) in enumerate(zip(members,(42,19)))]}
    components = preload(spec, SOURCE)
    torch.set_num_threads(1)
    files = [out/'reference.jsonl', out/'candidate.jsonl']
    dumps = [p.open('x') for p in files]
    counts = dict(move=0, switch=0, tera=0, lead=0, rechoice=0)
    errors, legal_errors, tvs, mismatches, timings = [], [], [], [], {'off': [], 'on': []}
    bridges, expected = [], []
    inputs = {}
    try:
        for game in DEFAULT_GAMES:
            path = ObservationPath(policy.model, worker)
            shadow = SimpleNamespace(actor_ensemble=components)
            policy.network.reset(); off.network.reset(); policy.network_calls = off.network_calls = 0
            for name in ('p1-private.jsonl', 'trajectory.jsonl'):
                inputs[f'{game}/{name}'] = digest(COHORT/game/name)
            for row, obs, rl2, idx, legal, aliases, seq in replay(COHORT/game, 'p1', path):
                tensor = lambda x: torch.from_numpy(x).unsqueeze(1)
                ot = {k:tensor(v) for k,v in obs.items()}
                start = time.perf_counter()
                off.policy.get_actions(obs=ot, rl2s=tensor(rl2), time_idxs=tensor(idx), sample=True,
                                       hidden_state=None if off.network_calls==0 else off.network_calls)
                timings['off'].append({'step':int(idx.item()),'ms':(time.perf_counter()-start)*1000})
                start = time.perf_counter()
                policy.policy.get_actions(obs=ot, rl2s=tensor(rl2), time_idxs=tensor(idx), sample=True,
                                          hidden_state=None if policy.network_calls==0 else policy.network_calls)
                timings['on'].append({'step':int(idx.item()),'ms':(time.perf_counter()-start)*1000})
                q = policy.last_dist.probs[0,-1,-1].numpy().copy()
                # The registered actor hook, not a reimplementation of its mean.
                p = mixture(component_probabilities(shadow,ot,tensor(rl2),tensor(idx)))[0,-1,-1].numpy()
                mapping = path.policy.pending[1]
                a, pd = shown(p.tolist(),mapping); b, qd = shown(q.tolist(),mapping)
                pick = action_id(choice_token(b))
                counts['tera' if b.get('terastallize') else b['kind']] += 1
                if a != b: mismatches.append({'game':game,'rqid':row['rqid'],'reference':a,'candidate':b})
                errors.append(float(np.max(np.abs(p-q))))
                legal_errors.append(max(abs(pd[k]-qd[k]) for k in pd))
                tvs.append(sum(abs(pd[k]-qd[k]) for k in pd)/2)
                bridges.append({'distribution':qd,'sampledId':pick}); expected.append(pick)
                mask = np.zeros(13,bool); mask[legal] = True
                shared = dict(game=game,side='p1',rqid=row['rqid'],step=int(idx.item()),
                              input_sha256=input_digest(obs,rl2,idx),legal_mask=mask.tolist(),
                              commit=row['actionId'],commit_indices=aliases)
                for stream, probs in zip(dumps,(p,q)):
                    cond=probs*mask;cond/=cond.sum()
                    stream.write(json.dumps(dict(shared,probs=probs.tolist(),argmax=int(probs.argmax()),
                                                 legal_probs=cond.tolist()))+'\n');stream.flush()
            print(f'qualified fixture {len(errors)} decisions',flush=True)
    finally:
        for stream in dumps: stream.close()
    # Companion's own selector, not another Python copy of its tie order.
    answer=subprocess.run(['node','--import','tsx','scripts/uu_eval/shown_pick.mts',str(out/'forbidden')],
                          input=''.join(json.dumps(x)+'\n' for x in bridges),text=True,capture_output=True,check=True)
    actual=[json.loads(x) for x in answer.stdout.splitlines()]
    report={'comparison':compare(*files),'displayed_pick_mismatches':mismatches,'companion_pick_mismatches':sum(a!=b for a,b in zip(expected,actual)),
            'companion_cases':len(actual),'counts':counts,'max_abs':max(errors),'max_legal_abs':max(legal_errors),'max_legal_tv':max(tvs),
            'inputs':inputs,'latency':{},'timing_scope':'both production get_actions including sample and stored distribution; identical recorded inputs',
            'preregistration_sha256':digest(out/'preregistration.json')}
    for name, rows in timings.items():
        warm=[r['ms'] for r in rows if r['step']>0]
        report['latency'][name]={'n':len(warm),'p50_ms':float(np.percentile(warm,50)),
                                'p95_ms':float(np.percentile(warm,95)),'cold_ms':[r['ms'] for r in rows if r['step']==0]}
    (out/'timings.json').write_text(json.dumps(timings,indent=2)+'\n')
    report['passed']=not mismatches and actual==expected and max(errors)<=1e-5 and max(legal_errors)<=1e-5
    (out/'native-parity.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    assert report['passed'], 'ensemble parity failed; all evidence retained'


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--ensemble-config',required=True,type=Path)
    args=ap.parse_args()
    from mlx_worker import local_path
    out=local_path(args.out)
    rooms=json.load(urllib.request.urlopen('http://127.0.0.1:6127/v1/metamon/live',timeout=5))['rooms']
    if any(r.get('state') in ('ready','warming') for r in rooms):
        raise RuntimeError('Live game active; no offline inference')
    (out/'idle-check.json').write_text(json.dumps({'active':0,'checked':time.time()})+'\n')
    with (OUT/'model.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        setup();sys.path.insert(0,str(SOURCE));sys.path.insert(0,str(ROOT/'scripts/uu_selfplay'))
        qualify(out,args.ensemble_config)


if __name__=='__main__':main()
