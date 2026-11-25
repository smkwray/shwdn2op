"""Screen a preselected student using the existing exposed re-nomination harness."""
import argparse
import json
import os
from pathlib import Path
import sys

from distill import bound, dump, load_plan, sha


def prepare(out, root, settings_path):
    plan, seal, _ = load_plan(out, root)
    sys.path.insert(0, str(root / 'scripts/uu_eval'))
    import attempt_qualify as q
    settings = json.loads(settings_path.read_bytes())
    chosen = json.loads((out / 'selected.json').read_bytes())
    if sha(chosen['checkpoint']) != chosen['sha256']:
        raise ValueError('Selected student checkpoint drift')
    # All outcome-blind layout exclusions were fixed in the exposed original.
    rows = json.loads(bound(root, plan['screen']['layout']).read_bytes())
    block = bound(root, plan['screen']['block'])
    home_families = list(dict.fromkeys(r['homeFamily'] for r in rows))
    if len(rows) != plan['screen']['games'] or len(home_families) != plan['screen']['homeFamilies']:
        raise ValueError('Registered development layout count mismatch')
    chunks = [[r for r in rows if r['homeFamily'] in set(home_families[i:i + 4])]
              for i in range(0, len(home_families), 4)]
    policies = q.policies(settings, ['H34', 'O34']) + [dict(name='CAND', path=chosen['checkpoint'],
        epoch=chosen['step'], sha256=chosen['sha256'], policyId=f'metamon:UUFinetuned:ensemble_distill:{chosen["step"]}', pick='displayed')]
    base = bound(root, plan['screen']['runtimeManifest']).parent
    run = out / 'screen' / 'run'
    if run.exists():
        raise FileExistsError('Never replace a prepared or started screen')
    q.write_run(out / 'screen', 'run', rows, None, policies, settings, 'CAND', base=base,
                pool=root / '.local-data/uu-team-pool-v1', block=block, chunks=chunks, lanes=1)
    config = run / 'config.json'
    prereg = {'binds': [plan['screen'][k] for k in ('layout', 'block', 'bindings', 'runtimeManifest')],
        'run': {'configSha256': sha(config)}, 'estimator': {'bootstrapSeed': plan['screen']['bootstrapSeed']},
        'readingRule': {'threshold': 0., 'atOrAbove': 'DEVELOPMENT_ONLY', 'below': 'DEVELOPMENT_ONLY'},
        'parentPreregSha256': sha(out / 'prereg.json'), 'selectedCheckpointSha256': chosen['sha256']}
    prereg['binds'] += [{'path': str(p.relative_to(root)), 'sha256': sha(p)}
                        for p in (out / 'prereg.json', out / 'selected.json', run / 'slots.json', run / 'policies.json')]
    dump(out / 'screen' / 'prereg.json', prereg)
    dump(out / 'screen' / 'seal.json', {'preregSha256': sha(out / 'screen' / 'prereg.json')})


def score(out, root):
    sys.path.insert(0, str(root / 'scripts/uu_eval'))
    import attempt_qualify as q
    prereg = out / 'screen' / 'prereg.json'
    if sha(prereg) != json.loads((out / 'screen' / 'seal.json').read_bytes())['preregSha256']:
        raise ValueError('Screen preregistration changed')
    result = q.renomination_score(out / 'screen/run', prereg, root)
    dump(out / 'screen/score.json', result)


def agreement(out, root, settings_path):
    """Replay every completed student home history through both fixed policies."""
    plan, _, _ = load_plan(out, root)
    source = root / plan['inputs']['source']
    sys.path[:0] = [str(source), str(root / 'scripts/metamon_port'), str(root / 'scripts/uu_eval')]
    import torch
    import attempt_qualify as q
    from displayed_pick import ranked
    run = out / 'screen/run'
    if not (run / 'terminal-receipt.json').exists():
        raise RuntimeError('No interim agreement analysis')
    settings = json.loads(settings_path.read_bytes())
    chosen = json.loads((out / 'selected.json').read_bytes())
    student = q.Advisor([{'path': chosen['checkpoint']}], source, settings['lead'])
    ensemble = q.Advisor(settings['members'], source, settings['lead'])
    torch.set_num_threads(1)
    units = q.unit_of(run)
    records = {g['id']: g for u in set(units.values()) for g in q.attempt.read_jsonl(run / 'units' / u / 'worker-0/games.jsonl')}
    rows = []
    for slot in json.loads((run / 'slots.json').read_bytes()):
        if slot['arm'] != 'B1':
            continue
        game = records.get(slot['id'])
        rec = {'id': slot['id'], 'family': slot['homeFamily']}
        if game is None or q.attempt.home_score(game, slot) is None:
            rows.append(rec | {'status': 'MISSING_GAME'})
            continue
        try:
            directory = q.game_dir(run, units[slot['id']], slot['id'])
            a, b = student.pov(directory, slot['home']), ensemble.pov(directory, slot['home'])
            if [(r['kind'], r['rqid'], r.get('inputSha256')) for r in a] != [(r['kind'], r['rqid'], r.get('inputSha256')) for r in b]:
                raise ValueError('Replayed input/decision mismatch')
            decisions = [(x, y) for x, y in zip(a, b) if x['kind'] != 'lead']
            pick = lambda r: ranked(r['case']['distribution'])[0][0]
            if any(pick(x) != x['executed'] for x, _ in decisions):
                raise ValueError('Student displayed replay differs from executed action')
            rows.append(rec | {'status': 'REPLAYED', 'decisions': len(decisions),
                'matches': sum(pick(x) == pick(y) for x, y in decisions), 'leadsExcluded': sum(x['kind'] == 'lead' for x in a)})
        except Exception as error:
            rows.append(rec | {'status': 'REPLAY_FAILED', 'error': f'{type(error).__name__}: {error}'})
        dump(out / 'screen/agreement-progress.json', {'gamesProcessed': len(rows)})
    total = sum(r.get('decisions', 0) for r in rows)
    matched = sum(r.get('matches', 0) for r in rows)
    dump(out / 'screen/agreement.json', {'decisions': total, 'matches': matched,
         'agreement': matched / total if total else None,
         'complete': all(r['status'] == 'REPLAYED' for r in rows), 'rows': rows})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['prepare', 'run', 'score', 'agreement'])
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--settings', required=True, type=Path)
    a = p.parse_args()
    out, root = a.out.resolve(), a.root.resolve()
    load_plan(out, root)
    if a.stage == 'run':
        sys.path.insert(0, str(root / 'scripts/uu_eval'))
        import attempt
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        return attempt.run(out / 'screen/run')
    if a.stage == 'score':
        score(out, root)
    else:
        globals()[a.stage](out, root, a.settings)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
