"""Qualify the attempt controller on EXPOSED fixtures only (families already used in training, collection or screens).

fixtures  build the fixture pool, block, policies, slots and run configs (no game).
arms      (a) identical seeded e34-vs-e34 runs under the two arm labels give identical games and model calls.
scores    (b) home terminal scores agree with the simulator's winner line and the home POV's native replay, both seats.
picks     (c) offline worker-level replay of every home POV through the live advisor's own path (pinned live worker,
          torch CPU forward, action_probs reply distribution, the companion's shownPick / mapMetamonLead via
          shown_pick.mts) equals the harness's executed action: leads, switches, moves and Tera.
hidden    (d) an unrevealed change to the opposing set leaves the home policy's inputs and logits identical at every
          decision whose home protocol prefix is identical.
speed     (e) seconds per game by arm from the sequential per-lane game clock.
No browser, companion, ledger, fresh family or panel is used.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attempt  # noqa: E402

TIME = re.compile(r'\|t:\|\d+')


def sha(path):
    return attempt.sha(path)


# ---- fixtures -------------------------------------------------------------------------------------------------------

def fixtures(out, project, native_root, settings):
    """Exposed families: the G3 collection families (train split; in both members' training and the ensemble screen)."""
    out, project = Path(out), Path(project)
    panel = json.loads((project / settings['exposedPanel']).read_bytes())
    salted = sorted(panel['collection'], key=lambda r: hashlib.sha256(f'cert-a1-qualification:{r["family"]}'.encode()).hexdigest())
    # The live worker refuses revival requests (no advisor pick exists there): fixtures avoid Revival Blessing teams.
    usable = lambda r: b'Revival Blessing' not in (project / '.local-data/uu-team-pool-v1' / r['source']).read_bytes()
    chosen = [r for r in salted if usable(r)][:5]
    pool = out / 'qual-pool'
    (pool / 'teams/fixture').mkdir(parents=True)
    families = []
    for r in chosen:
        text = (project / '.local-data/uu-team-pool-v1' / r['source']).read_bytes()
        if hashlib.sha256(text).hexdigest() != r['sha256']:
            raise ValueError('Exposed team drift')
        (pool / 'teams/fixture' / Path(r['source']).name).write_bytes(text)
        families.append(dict(family=r['family'], key=r['key'], source=f'teams/fixture/{Path(r["source"]).name}',
                             sha256=r['sha256'], exposure='G3 collection family: train split, both members\' training data, '
                                                          'uu_actor_ensemble_v1 screen'))
    # (d) variant: one unrevealed-field change on a non-lead opposing member, validated by the pinned simulator later.
    base = families[4]
    text = Path(pool / base['source']).read_text()
    change = settings['variant']
    if text.count(change['old']) != 1:
        raise ValueError('Variant anchor must occur once')
    variant_text = text.replace(change['old'], change['new'])
    variant_name = Path(base['source']).stem + '-hidden-variant.gen9uu_team'
    (pool / 'teams/fixture' / variant_name).write_text(variant_text)
    families.append(dict(family=hashlib.sha256(variant_text.encode()).hexdigest(), key=base['key'] + ' (hidden variant)',
                         source=f'teams/fixture/{variant_name}', sha256=hashlib.sha256(variant_text.encode()).hexdigest(),
                         exposure=f'variant of exposed family {base["family"]}: unrevealed field changed'))
    manifest = dict(schema='uu-fixture-pool@1', families=[{k: f[k] for k in ('family', 'source', 'sha256')} for f in families])
    attempt.dump(pool / 'manifest.json', manifest)
    block = dict(schema='uu-certification-block@1', certification=False, exposure='EXPOSED_FIXTURE',
                 poolManifestSha256=sha(pool / 'manifest.json'), teamRoot='teams/fixture', families=families)
    attempt.dump(out / 'block.json', block)
    return families


policies = attempt.policies


def hidden_slots(families, seeds, homes):
    """Same seed, home team and seat; only the away team's unrevealed field differs between `base` and `var`."""
    home, base, variant = families[3]['family'], families[4]['family'], families[5]['family']
    rows = []
    for model in homes:
        for k in range(seeds):
            policy_seed = attempt.u31(f'{attempt.SEED}:hidden:{model}:{k}')
            for tag, away in (('base', base), ('var', variant)):
                rows.append(dict(id=f'hid-{model}-{k}-{tag}', slot=f'hid-{model}-{k}', arm=tag, pair='hidden', home='p1',
                                 homeFamily=home, policySeed=policy_seed, families={'p1': home, 'p2': away},
                                 models={'p1': model, 'p2': attempt.OPPONENT}))
    return rows


def write_run(out, name, rows, unit_size, policy_rows, settings, focal, base=None, pool=None, block=None, chunks=None,
              lanes=None):
    """A qualification run (attempt.write_run); base defaults to OUT (runtime/), pool to OUT/qual-pool."""
    chunks = chunks or [rows[i:i + unit_size] for i in range(0, len(rows), unit_size)]
    return attempt.write_run(out, name, rows, chunks, policy_rows, settings, focal, base or out,
                             pool or Path(out) / 'qual-pool', block or Path(out) / 'block.json', lanes)


def native_root(settings):
    return settings['nativeRoot']


# ---- (a) arms -------------------------------------------------------------------------------------------------------

def game_dir(run, unit, gid):
    return Path(run) / 'units' / unit / 'worker-0' / gid


def unit_of(run):
    cfg = json.loads((Path(run) / 'config.json').read_bytes())
    result = {}
    for unit in cfg['units']:
        for row in json.loads((Path(run) / 'unit-slots' / f'{unit["unit"]}.json').read_bytes()):
            result[row['id']] = unit['unit']
    return result


def normalized(run, unit, gid):
    d = game_dir(run, unit, gid)
    traj = [{k: r.get(k) for k in ('side', 'turn', 'rqid', 'actionId', 'choice', 'accepted')}
            for r in attempt.read_jsonl(d / 'trajectory.jsonl')]
    private = {s: [TIME.sub('|t:|T', json.loads(x)) if isinstance(json.loads(x), str) else x
                   for x in (d / f'{s}-private.jsonl').read_text().splitlines()] for s in ('p1', 'p2')}
    traces = {}
    for s in ('p1', 'p2'):
        p = Path(run) / 'units' / unit / 'server/decision-traces' / f'{gid}-{s}.jsonl'
        traces[s] = [{k: r.get(k) for k in ('event', 'obs', 'rl2s', 'timeIdx', 'probs', 'action', 'index', 'legal',
                                            'generatorSha256')} for r in attempt.read_jsonl(p) if r['event'] != 'state']
    return dict(trajectory=traj, private=private, traces=traces)


def arms(run):
    run = Path(run)
    schedule = json.loads((run / 'slots.json').read_bytes())
    units = unit_of(run)
    records = {g['id']: g for u in set(units.values()) for g in attempt.read_jsonl(run / 'units' / u / 'worker-0/games.jsonl')}
    slots = {}
    for r in schedule:
        slots.setdefault(r['slot'], {})[r['arm']] = r['id']
    rows = []
    for slot, ids in sorted(slots.items()):
        a, b = (records.get(ids[x]) for x in ('B0', 'B1'))
        if a is None or b is None:
            rows.append(dict(slot=slot, status='MISSING')); continue
        na, nb = normalized(run, units[ids['B0']], ids['B0']), normalized(run, units[ids['B1']], ids['B1'])
        same = {k: na[k] == nb[k] for k in na} | {'record': all(a[k] == b[k] for k in ('status', 'winner', 'turns', 'seed', 'policySeed'))}
        rows.append(dict(slot=slot, identical=all(same.values()), components=same, turns=a['turns'],
                         forwards=sum(1 for s in na['traces'].values() for r in s if r['event'] == 'forward')))
    ok = [r for r in rows if r.get('identical')]
    return dict(check='a-arm-label-identity', slots=len(rows), identical=len(ok),
                pass_=len(ok) == len(rows) and bool(rows), forwardsCompared=sum(r.get('forwards', 0) for r in rows), rows=rows)


# ---- (b) scores -----------------------------------------------------------------------------------------------------

def replay_winner(d):
    names, winner = {}, None
    for line in (d / 'replay.log').read_text().splitlines():
        parts = line.split('|')
        if len(parts) > 3 and parts[1] == 'player' and parts[3]:
            names[parts[3]] = parts[2]
        if len(parts) > 2 and parts[1] == 'win':
            winner = names[parts[2]]
        if len(parts) > 1 and parts[1] == 'tie':
            winner = 'tie'
    return winner


def native_result(run, unit, gid, side):
    hits = list((Path(run) / 'units' / unit / 'server/certification-replays').rglob(f'*-{gid}_Unrated_{side}_vs_other_*.json.lz4.meta'))
    if len(hits) != 1:
        return None
    return json.loads(hits[0].read_text())['result']


def scores(run):
    run = Path(run)
    schedule = {r['id']: r for r in json.loads((run / 'slots.json').read_bytes())}
    units = unit_of(run)
    rows, bad = [], []
    for gid, unit in sorted(units.items()):
        for g in attempt.read_jsonl(run / 'units' / unit / 'worker-0/games.jsonl'):
            if g['id'] != gid:
                continue
            slot = schedule[gid]
            s = attempt.home_score(g, slot)
            if s is None:
                rows.append(dict(id=gid, home=slot['home'], state='MISSING')); continue
            w = replay_winner(game_dir(run, unit, gid))
            from_log = .5 if w == 'tie' else float(w == slot['home'])
            native = native_result(run, unit, gid, slot['home'])
            from_native = {'WIN': 1., 'LOSS': 0., 'DRAW': .5}.get(native)
            row = dict(id=gid, home=slot['home'], score=s, replayLog=from_log, nativeHomePov=from_native)
            rows.append(row)
            if not s == from_log == from_native:
                bad.append(row)
    scored = [r for r in rows if 'score' in r]
    return dict(check='b-seat-reversal-scores', games=len(scored), homeP1=sum(r['home'] == 'p1' for r in scored),
                homeP2=sum(r['home'] == 'p2' for r in scored), mismatches=bad, missing=len(rows) - len(scored),
                pass_=bool(scored) and not bad and {r['home'] for r in scored} == {'p1', 'p2'})


# ---- (c) picks and (d) hidden information: offline replay through the live advisor's path ---------------------------

class Advisor:
    """The live worker's decoder/observation path with a torch CPU forward per member (MLX parity: max abs 3e-6)."""

    def __init__(self, members, source, lead):
        import torch
        from common import ObservationPath, configure_model, worker_module
        from torch_backend import TorchBackend
        import lead_model
        torch.set_num_threads(1)
        self.worker = worker_module()  # the pinned LIVE worker of this checkout
        self.model = configure_model(source)
        self.ObservationPath = ObservationPath
        self.backends = [TorchBackend('torch-cpu', Path(m['path']), source, 0) for m in members]
        for b in self.backends:
            dist = b.policy.actor.policy_dist
            original = dist.forward
            def capture(vec, *args, _b=b, _original=original, **kwargs):
                _b.logits = vec.detach().clone()
                return _original(vec, *args, **kwargs)
            dist.forward = capture
        self.lead = lead_model.LeadModel(lead['path'], lead['sha256']); self.lead.load()
        if self.lead.model is None:
            raise RuntimeError('Lead model unavailable: ' + self.lead.reason)

    def pov(self, game, side):
        """Every accepted home decision: lead cases at preview, network cases otherwise (with inputs and logits)."""
        import torch
        from action_probs import legal_distribution
        from displayed_pick import action_id
        path = self.ObservationPath(self.model, self.worker)
        for b in self.backends:
            b.reset()
        rows = attempt.read_jsonl(game / 'trajectory.jsonl')
        commits, rejected = {}, {}
        for r in rows:
            if r['side'] != side:
                continue
            if r.get('accepted'):
                if r['rqid'] in commits:
                    raise RuntimeError('Multiple accepted commits for one request')
                commits[r['rqid']] = r
            else:
                rejected[r['rqid']] = r  # a trapped switch proposal, rejected by the simulator
        decoder, done, out, last = self.worker.SocketlessBattle(), set(), [], None
        for sequence, raw in enumerate((game / f'{side}-private.jsonl').read_text().splitlines(), 1):
            context = {'roomId': 'battle-gen9uu-offline', 'side': side, 'format': 'gen9uu', 'sequence': sequence, 'identity': None}
            data = json.loads(raw)
            trap = decoder.rechoice == 1 or (isinstance(data, str) and self.worker.TRAPPED_ERROR in data.splitlines())
            decoder.observe(data, context, True) if trap else decoder.observe(data, context)
            if trap and decoder.rechoice == 2:  # the same request, now trapped: the worker re-proposes without a forward
                mapping = self.legal_mapping(decoder.battle, decoder.request)
                distribution = {action_id(t): v for t, v in legal_distribution(last, mapping).items()}
                accepted = commits[decoder.rqid]['actionId']
                out.append(dict(kind='rechoice', rqid=decoder.rqid, sequence=sequence, executed=accepted, trapped=True,
                                case={'distribution': distribution, 'sampledId': accepted}))
                decoder.rechoice = 0
                continue
            rqid = decoder.rqid
            if rqid in done or rqid not in commits or decoder.terminal:
                continue
            row = commits[rqid]
            done.add(rqid)
            if decoder.request.get('teamPreview'):
                orders = [f'{s}' + ''.join(str(o) for o in range(1, 7) if o != s) for s in range(1, 7)]
                out.append(dict(kind='lead', rqid=rqid, sequence=sequence, executed=row['actionId'],
                                case={'lead': self.lead.predict(decoder.battle, decoder.request), 'orders': orders}))
                continue
            choice = structural(row)
            obs, rl2, time_idx, legal, _ = path.prepare(decoder.battle, decoder.request, choice)
            probs, logits = [], []
            for b in self.backends:
                probs.append(torch.from_numpy(b.step(obs, rl2, time_idx)))
                logits.append(b.logits.float().reshape(-1).tolist())
            p = torch.stack(probs).mean(0) if len(probs) > 1 else probs[0]
            mapping = path.policy.pending[1]
            distribution = {action_id(t): v for t, v in legal_distribution(p.tolist(), mapping).items()}
            last = p.tolist()
            first = rejected[rqid]['actionId'] if rqid in rejected else row['actionId']  # the first proposal shown
            out.append(dict(kind='network', rqid=rqid, sequence=sequence, executed=first, trapped=rqid in rejected,
                            inputSha256=input_digest(obs, rl2, time_idx), probs=p.tolist(), logits=logits,
                            case={'distribution': distribution, 'sampledId': first}))
            path.commit(choice)
        if done != set(commits):
            raise RuntimeError(f'Unreplayed commits: {sorted(set(commits) - done)[:5]}')
        return out


def _legal_mapping(self, battle, request):
    """The worker's own (structural choice, index) mapping for the current request, as propose builds it."""
    from metamon.interface import UniversalAction, UniversalState
    space, state = self.model.action_space, UniversalState.from_Battle(battle)
    legal = [space.action_to_agent_output(state, a) for a in UniversalAction.definitely_valid_actions(state, battle)]
    return [(self.worker.structural_choice(space.agent_output_to_action(state, i).to_BattleOrder(battle), request), i)
            for i in legal]


Advisor.legal_mapping = _legal_mapping


def structural(row):
    action = row['actionId']
    if action.startswith('switch:'):
        return {'kind': 'switch', 'switchSlot': int(action.split(':')[1])}
    slot, tera = action[5:].split('|tera=')
    return {'kind': 'move', 'moveSlot': int(slot), 'terastallize': bool(int(tera))}


def input_digest(obs, rl2, time_idx):
    h = hashlib.sha256()
    for k, v in sorted({**obs, '_rl2': rl2, '_time': time_idx}.items()):
        h.update(json.dumps([k, v.shape, v.dtype.str]).encode()); h.update(v.tobytes())
    return h.hexdigest()


def shown_ids(cases, forbidden, root):
    """The companion's own pick for each case: ROOT holds the live apps/companion/src, this bridge and node_modules."""
    tool = Path(root) / 'scripts/uu_eval/shown_pick.mts'
    r = subprocess.run(['node', '--import', 'tsx', str(tool), str(forbidden)], input=''.join(json.dumps(c) + '\n' for c in cases),
                       capture_output=True, text=True, cwd=root, check=True)
    out = [json.loads(x) for x in r.stdout.splitlines()]
    if len(out) != len(cases):
        raise RuntimeError('shown_pick.mts output count')
    return out


def harness_forwards(run, unit, gid, side):
    p = Path(run) / 'units' / unit / 'server/decision-traces' / f'{gid}-{side}.jsonl'
    return [r for r in attempt.read_jsonl(p) if r['event'] == 'forward']


def picks(run, advisors, forbidden, root):
    """advisors: model name -> Advisor. Home POVs only (the opponent is not the advisor)."""
    import numpy as np
    run = Path(run)
    schedule = {r['id']: r for r in json.loads((run / 'slots.json').read_bytes())}
    units = unit_of(run)
    decisions, failures = [], []
    for gid, unit in sorted(units.items()):
        slot = schedule[gid]
        model = slot['models'][slot['home']]
        d = game_dir(run, unit, gid)
        if not (d / 'trajectory.jsonl').exists():
            failures.append(dict(id=gid, reason='no retained game')); continue
        try:
            rows = advisors[model].pov(d, slot['home'])
        except Exception as error:  # e.g. the live worker refuses a request it does not support
            failures.append(dict(id=gid, reason=f'{type(error).__name__}: {error}')); continue
        forwards = harness_forwards(run, unit, gid, slot['home'])
        network = [r for r in rows if r['kind'] == 'network']
        for i, r in enumerate(network):
            h = np.array(forwards[i]['probs']) if i < len(forwards) else None
            r['harnessProbAbsDiff'] = None if h is None else float(np.abs(h - np.array(r['probs'])).max())
            top = sorted(r['case']['distribution'].values(), reverse=True)
            r['topMargin'] = top[0] - top[1] if len(top) > 1 else 1.
        for r in rows:
            decisions.append(dict(id=gid, model=model, **{k: r.get(k) for k in ('kind', 'rqid', 'executed', 'trapped',
                                                                                  'harnessProbAbsDiff', 'topMargin')}, case=r['case']))
        if len(network) != len(forwards):
            failures.append(dict(id=gid, reason=f'forward count {len(forwards)} != replayed decisions {len(network)}'))
    shown = shown_ids([x['case'] for x in decisions], forbidden, root)
    by = {}
    for x, s in zip(decisions, shown):
        x['shown'] = s
        kind = ('lead' if x['kind'] == 'lead' else 'trapped-rechoice' if x['kind'] == 'rechoice'
                else 'tera' if x['executed'].endswith('|tera=1') else x['executed'].split(':')[0])
        x['actionKind'] = kind
        b = by.setdefault(f"{x['model']}:{kind}", dict(decisions=0, equal=0, trapped=0))
        b['decisions'] += 1; b['equal'] += s == x['executed']; b['trapped'] += bool(x.get('trapped'))
    mismatches = [{k: v for k, v in x.items() if k != 'case'} for x in decisions if x['shown'] != x['executed']]
    diffs = [x['harnessProbAbsDiff'] for x in decisions if x.get('harnessProbAbsDiff') is not None]
    margins = [x['topMargin'] for x in decisions if x.get('topMargin') is not None]
    kinds = {k.split(':')[1] for k, v in by.items() if v['decisions']}
    return dict(check='c-displayed-pick-equality', decisions=len(decisions), equal=len(decisions) - len(mismatches),
                byModelAndKind=by, mismatches=mismatches, povFailures=failures,
                maxHarnessReplayProbAbsDiff=max(diffs) if diffs else None,
                decisionsWithTopMarginBelow1e5=sum(m < 1e-5 for m in margins), minTopMargin=min(margins) if margins else None,
                kindsCovered=sorted(kinds),
                pass_=bool(decisions) and not mismatches and not failures and {'lead', 'move', 'switch', 'tera'} <= kinds)


def hidden(run, advisors):
    run = Path(run)
    schedule = json.loads((run / 'slots.json').read_bytes())
    units = unit_of(run)
    pairs = {}
    for r in schedule:
        pairs.setdefault(r['slot'], {})[r['arm']] = r
    rows = []
    for slot, arms_ in sorted(pairs.items()):
        base, var = arms_['base'], arms_['var']
        side = base['home']
        da, db = game_dir(run, units[base['id']], base['id']), game_dir(run, units[var['id']], var['id'])
        if not (da / 'trajectory.jsonl').exists() or not (db / 'trajectory.jsonl').exists():
            rows.append(dict(slot=slot, status='MISSING')); continue
        la, lb = (d.joinpath(f'{side}-private.jsonl').read_text().splitlines() for d in (da, db))
        norm = lambda x: TIME.sub('|t:|T', x)
        first = next((i for i, (x, y) in enumerate(zip(la, lb), 1) if norm(x) != norm(y)), min(len(la), len(lb)) + 1)
        model = base['models'][side]
        ra, rb = advisors[model].pov(da, side), advisors[model].pov(db, side)
        fa, fb = harness_forwards(run, units[base['id']], base['id'], side), harness_forwards(run, units[var['id']], var['id'], side)
        compared, problems, network = 0, [], 0
        for x, y in zip(ra, rb):
            if x['sequence'] >= first or y['sequence'] >= first:
                break
            compared += 1
            if x['kind'] == 'lead':
                timing = lambda c: {**c, 'lead': {k: v for k, v in c['lead'].items() if k != 'inferenceMs'}}  # wall time only
                if timing(x['case']) != timing(y['case']):
                    problems.append(dict(rqid=x['rqid'], what='lead inputs/probabilities'))
                continue
            if x['inputSha256'] != y['inputSha256'] or x['logits'] != y['logits'] or x['probs'] != y['probs']:
                problems.append(dict(rqid=x['rqid'], what='replay inputs/logits'))
            hx, hy = fa[network], fb[network]
            if any(hx[k] != hy[k] for k in ('obs', 'rl2s', 'timeIdx', 'probs')):
                problems.append(dict(rqid=x['rqid'], what='harness inputs/probabilities'))
            network += 1
        rows.append(dict(slot=slot, model=model, firstDifferingHomeLine=first, homeLines=len(la),
                         decisionsCompared=compared, networkDecisionsCompared=network, problems=problems))
    total = sum(r.get('decisionsCompared', 0) for r in rows)
    return dict(check='d-hidden-information', slots=len(rows), decisionsCompared=total,
                problems=sum(len(r.get('problems', [])) for r in rows), rows=rows,
                pass_=bool(rows) and total > 0 and all(not r.get('problems') and r.get('status') != 'MISSING' for r in rows))


def trapped(fixtures, advisor, forbidden, root):
    """Exposed screen games with a trapped switch (sampled picks there): the live worker must replay each POV through
    the rejection, and the displayed re-choice over the trapped legal set must be identical in this checker
    (displayed_pick.shown) and in the companion (shownPick), and never a switch."""
    from displayed_pick import ranked
    doc = json.loads(Path(fixtures).read_bytes())
    base = Path(fixtures).resolve().parents[1]  # fixture game paths are relative to the flywheel directory
    cases, failures, seen = [], [], set()
    for f in doc['fixtures']:
        key = (f['game'], f['side'])
        if key in seen:
            continue
        seen.add(key)
        try:
            rows = advisor.pov(base / f['game'], f['side'])
        except Exception as error:
            failures.append(dict(game=f['game'], side=f['side'], reason=f'{type(error).__name__}: {error}')); continue
        for r in rows:
            if r['kind'] == 'rechoice':
                dist = r['case']['distribution']
                cases.append(dict(game=f['game'], side=f['side'], rqid=r['rqid'], python=ranked(dist)[0][0], case=r['case']))
    companion = shown_ids([c['case'] for c in cases], forbidden, root)
    bad = [dict(c, companion=s) for c, s in zip(cases, companion) if s != c['python'] or s.startswith('switch:')]
    expected = sum(1 for f in doc['fixtures'])
    return dict(check='trapped-rechoice-display', fixtures=expected, rechoicesReplayed=len(cases), povFailures=failures,
                disagreementsOrSwitches=[{k: v for k, v in b.items() if k != 'case'} for b in bad],
                pass_=not failures and not bad and len(cases) == expected)


# ---- (e) speed ------------------------------------------------------------------------------------------------------

def speed(run):
    run = Path(run)
    schedule = {r['id']: r for r in json.loads((run / 'slots.json').read_bytes())}
    cfg = json.loads((run / 'config.json').read_bytes())
    per = {}
    for unit in cfg['units']:
        games = attempt.read_jsonl(run / 'units' / unit['unit'] / 'worker-0/games.jsonl')
        meta = json.loads((run / 'units' / f'{unit["unit"]}.json').read_bytes())
        last = 0.
        for g in games:  # concurrency 1: the cumulative clock's increments are per-game wall times
            per.setdefault(schedule[g['id']]['arm'], []).append(g['elapsedSeconds'] - last)
            last = g['elapsedSeconds']
        per.setdefault('_load', []).append(meta.get('loadAverage'))
    result = {}
    for arm, v in per.items():
        if arm == '_load':
            continue
        mean = sum(v) / len(v)
        result[arm] = dict(games=len(v), meanSeconds=mean, gamesPerHourPerLane=3600 / mean)
    return dict(check='e-throughput', arms=result, lanes=cfg['lanes'], unitLoadAverages=per.get('_load'))


def build(out, settings):
    """Fixture pool/block and the three exposed-fixture runs (q1 null candidate, q2 candidate, q3 hidden information)."""
    out = Path(out)
    families = fixtures(out, settings['projectRoot'], settings['nativeRoot'], settings)
    pairs = [(families[0]['family'], families[1]['family']), (families[2]['family'], families[3]['family'])]
    names = ['H34', 'O34']
    q1 = attempt.layout(pairs, replicates=settings['replicates'], home_b1='N34')
    q2 = attempt.layout(pairs, replicates=settings['replicates'], home_b1=attempt.HOME_B1)
    q3 = hidden_slots(families, settings['hiddenSeeds'], ['H34', attempt.HOME_B1])
    unit = len(q1) // len(pairs)
    write_run(out, 'q1-null', q1, unit, policies(settings, names + ['N34']), settings, 'N34')
    write_run(out, 'q2-cand', q2, unit, policies(settings, names + [attempt.HOME_B1]), settings, attempt.HOME_B1)
    write_run(out, 'q3-hidden', q3, len(q3), policies(settings, names + [attempt.HOME_B1]), settings, attempt.HOME_B1)
    return dict(families=[f['family'] for f in families], games={'q1-null': len(q1), 'q2-cand': len(q2), 'q3-hidden': len(q3)})


# ---- production dress rehearsal: week-3 configuration on exposed families, scratch ledger ------------

CANDIDATE = '44cd6cb3911cd51935012ff31ca0fd9b67f650a7076b7cb98acf6323a5f76b66'


def exposed_block(out, settings, bindings, salt, pairs_count, shared_showdown, node):
    """A certification block from exposed G3 collection families (no Revival Blessing), chosen by a salted hash: the
    supply manifest format, validate-team receipts from the supply tool's own code under the pinned simulator, and the
    real block builder. Run on the controller host. Never a fresh family."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'uu_selfplay'))
    import cert_supply
    out, project = Path(out), Path(settings['projectRoot'])
    pool = project / '.local-data/uu-team-pool-v1'
    panel = json.loads((project / settings['exposedPanel']).read_bytes())
    salted = sorted(panel['collection'], key=lambda r: hashlib.sha256(f'{salt}:{r["family"]}'.encode()).hexdigest())
    chosen = [r for r in salted if b'Revival Blessing' not in (pool / r['source']).read_bytes()][:2 * pairs_count]
    supply = out / 'supply'
    supply.mkdir(parents=True)
    ps, sim = cert_supply.private_showdown(supply, shared_showdown, bindings)
    js = ("const {Teams}=require(process.argv[1]);const t=JSON.parse(require('fs').readFileSync(0,'utf8'));const o={};"
          "for(const k in t)o[k]=Teams.pack(Teams.import(t[k]));process.stdout.write(JSON.stringify(o))")
    texts = {r['family']: (pool / r['source']).read_text() for r in chosen}
    packed = json.loads(subprocess.run([node, '-e', js, ps], input=json.dumps(texts), capture_output=True, text=True,
                                       check=True).stdout)
    cert_supply.validate_cli(supply, list(packed.values()), ps, node, sim['verifiedDigest'])
    families = [r['family'] for r in chosen]
    keys = attempt.order([(families[i], families[i + 1]) for i in range(0, len(families), 2)])
    seat = lambda f: dict(familySha256=f, species=[], packed=packed[f], imputed=[], illusionRisk=False)
    manifest = supply / 'manifest-final.json'
    attempt.dump(manifest, dict(schema='cert-a1-supply-manifest@1', phase='FINAL_AT_CUTOFF', locked=False,
                                seedOrderApplied=True, order=f"sha256('{attempt.SEED}:pair-order:A|B') (attempt.order)",
                                exposure=f'EXPOSED ({salt}): G3 collection families, not supply',
                                pairs=[dict(pairKey=k, id=f'{salt}-{i}', uploadtimeEt='n/a', source='exposed',
                                            sourceSha256='0' * 64, seats=[seat(f) for f in k.split('|')])
                                       for i, k in enumerate(keys)]))
    status = supply / 'status.json'
    attempt.dump(status, dict(schema='cert-a1-supply-status@1', phase='FINAL_AT_CUTOFF', exposedFixture=salt,
                              manifest=dict(path=manifest.name, sha256=attempt.sha(manifest), pairs=len(keys)),
                              inputs=dict(simulator=sim)))
    block = attempt.build_block(manifest, out / 'block', status, supply / 'validate-cache.jsonl', attempt.simulator_pin(bindings))
    return block, families, sim


def rehearsal(out, settings, bindings, base_runtime, pairs_count, lanes, shared_showdown, node):
    """Exposed families in the supply manifest format, validate-team receipts from the supply tool's own code under
    the pinned simulator, the real block builder, the canonical rule/ledger layout under a scratch base, and a production
    run config. Run on the controller host. Nothing here touches the real ledger or a fresh family."""
    import platform
    out, project = Path(out), Path(settings['projectRoot'])
    block, families, sim = exposed_block(out, settings, bindings, 'cert-a1-rehearsal', pairs_count, shared_showdown, node)
    # The canonical layout under a scratch base: same relative rule, ledger and history paths as the real attempt.
    scratch = out / 'scratch-base'
    history = scratch / attempt.LAYOUT['history']
    history.parent.mkdir(parents=True)
    history.write_bytes((project / attempt.LAYOUT['history']).read_bytes())
    rule = scratch / attempt.LAYOUT['rule']
    rule.parent.mkdir(parents=True)
    attempt.dump(rule, attempt.attempt_rule(scratch / attempt.LAYOUT['ledger'], history, platform.node()))
    rows = json.loads((out / 'block/slots.json').read_bytes())
    chunks = [json.loads(p.read_bytes()) for p in sorted((out / 'block/unit-slots').glob('u*.json'))]
    attempt.write_run(out, 'run', rows, chunks, policies(settings, ['H34', 'O34', attempt.HOME_B1]), settings, attempt.HOME_B1,
                      base_runtime, out / 'block/pool', out / 'block/block.json', lanes,
                      production=dict(ledger=dict(root=str((scratch / attempt.LAYOUT['ledger']).resolve()),
                                                  rule=str(rule.resolve())), candidateSha256=CANDIDATE))
    return dict(block=block, families=families, simulator=sim, rule=str(rule), runConfigSha256=attempt.sha(out / 'run/config.json'))


def lock_inputs(out, manifest, bindings, shared_showdown, node):
    """Dry-run lock inputs in the supply's final format from an exposed manifest: receipts from the supply tool's own
    validate_cli (each stamped with the pinned digest) and a complete final status. Never a real supply run."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'uu_selfplay'))
    import cert_supply
    supply = Path(out) / 'supply'
    supply.mkdir(parents=True)
    target = supply / 'manifest-final.json'
    target.write_bytes(Path(manifest).read_bytes())
    m = json.loads(target.read_bytes())
    ps, sim = cert_supply.private_showdown(supply, shared_showdown, bindings)
    teams = [s['packed'] for p in m['pairs'] for s in p['seats']]
    cert_supply.validate_cli(supply, teams, ps, node, sim['verifiedDigest'])
    status = dict(schema='cert-a1-supply-status@1', phase='FINAL_AT_CUTOFF', rehearsal=True,
                  exposure='EXPOSED families (lock dry run); not supply', qualifiedIndependentPairs=len(m['pairs']),
                  manifest=dict(path=target.name, sha256=attempt.sha(target), pairs=len(m['pairs'])),
                  inputs=dict(registrationSha256=attempt.sha(attempt.PROJECT / attempt.ATTEMPT / 'registration.json'),
                              simulator=sim),
                  outputs={'validate-cache.jsonl': attempt.sha(supply / 'validate-cache.jsonl')})
    attempt.dump(supply / 'status.json', status)
    return dict(pairs=len(m['pairs']), teams=len(teams), status=attempt.sha(supply / 'status.json'), simulator=sim['verifiedDigest'])


# ---- memory probe: a lane's real memory need under the registered harness (exposed families only) -------------------

def memprobe_build(out, settings, renom_run, base, resources, lanes=3):
    """Three runs on the re-nomination's exposed slots: B0-only units (no ensemble loaded), B1-only units (same slots),
    and mixed one-arm-pair units shaped like production (both arms, ensemble preloaded). 16 games per unit."""
    out, renom_run = Path(out), Path(renom_run)
    rows = json.loads((renom_run / 'slots.json').read_bytes())
    cfg = json.loads((renom_run / 'config.json').read_bytes())
    project = Path(settings['projectRoot'])
    local = lambda native: project / Path(native).relative_to(settings['nativeRoot'])
    block, pool = local(cfg['paths']['block']), local(cfg['paths']['pool'])
    slots = list(dict.fromkeys(r['slot'] for r in rows))
    by = {(r['slot'], r['arm']): r for r in rows}
    settings = dict(settings, resources=resources)
    plans = {'mem-b0': ([[by[(s, 'B0')] for s in slots[i:i + 16]] for i in range(0, 64, 16)], ['H34', 'O34'], 'H34'),
             'mem-b1': ([[by[(s, 'B1')] for s in slots[i:i + 16]] for i in range(0, 64, 16)], ['H34', 'O34', attempt.HOME_B1], attempt.HOME_B1),
             'mem-mix': ([[r for s in slots[i:i + 8] for r in (by[(s, 'B0')], by[(s, 'B1')])] for i in range(64, 80, 8)],
                         ['H34', 'O34', attempt.HOME_B1], attempt.HOME_B1)}
    for name, (chunks, names, focal) in plans.items():
        attempt.write_run(out, name, [r for c in chunks for r in c], chunks, policies(settings, names), settings, focal, base,
                          pool, block, lanes)
    return {k: dict(units=len(v[0]), games=sum(len(c) for c in v[0])) for k, v in plans.items()}


def proc_table():
    """pid -> (ppid, cmdline, rss bytes, pss bytes) from /proc (Linux)."""
    import os as _os
    page = _os.sysconf('SC_PAGE_SIZE')
    rows = {}
    for d in Path('/proc').iterdir():
        if not d.name.isdigit():
            continue
        try:
            ppid = int((d / 'stat').read_text().rsplit(')', 1)[1].split()[1])
            cmd = (d / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
            rss = int((d / 'statm').read_text().split()[1]) * page
            pss = next((int(x.split()[1]) * 1024 for x in (d / 'smaps_rollup').read_text().splitlines() if x.startswith('Pss:')), 0)
        except (OSError, ValueError, IndexError, StopIteration):
            continue
        rows[int(d.name)] = (ppid, cmd, rss, pss)
    return rows


def unit_trees(table, runs):
    """Sum RSS/PSS per unit: every process whose argv names RUN/units/uNNN, plus all its descendants."""
    marks = {}
    for pid, (_, cmd, _, _) in table.items():
        for run in runs:
            m = re.search(re.escape(str(run)) + r'/units/(u\d{3})', cmd)
            if m:
                marks[pid] = f'{Path(run).name}/{m.group(1)}'
    totals = {}
    for pid, (ppid, _, rss, pss) in table.items():
        node, seen = pid, set()
        while node not in marks and node in table and node not in seen:
            seen.add(node); node = table[node][0]
        if node in marks:
            t = totals.setdefault(marks[node], dict(rss=0, pss=0, procs=0))
            t['rss'] += rss; t['pss'] += pss; t['procs'] += 1
    return totals


def memprobe(out, runs, interval=1.0, max_hours=6.0):
    """Sample every unit tree until every run is terminal (or paused/stopped), then summarize peak and p95 per unit."""
    import time
    runs = [Path(r).resolve() for r in runs]
    samples = Path(str(out) + '.samples.jsonl')
    deadline = time.time() + max_hours * 3600
    with samples.open('x') as f:
        while time.time() < deadline:
            avail = next(int(x.split()[1]) * 1024 for x in Path('/proc/meminfo').read_text().splitlines()
                         if x.startswith('MemAvailable:'))
            f.write(json.dumps(dict(t=time.time(), available=avail, units=unit_trees(proc_table(), runs))) + '\n'); f.flush()
            done = [(r / 'terminal-receipt.json').exists() or (r / 'status.json').exists() and
                    json.loads((r / 'status.json').read_bytes()).get('phase', '').startswith(('PAUSED', 'STOPPED'))
                    for r in runs]
            if all(done):
                break
            time.sleep(interval)
    return memprobe_summary(samples, out)


def memavail(out_csv, interval=1.0, until_epoch=None):
    """Append epoch,MemAvailable bytes,SwapFree bytes to a CSV once per interval (Linux /proc/meminfo). Nothing else."""
    import time
    out_csv = Path(out_csv)
    fields = ('MemAvailable:', 'SwapFree:')
    with out_csv.open('a') as f:
        if f.tell() == 0:
            f.write('epoch,mem_available_bytes,swap_free_bytes\n'); f.flush()
        nxt = time.time()
        while until_epoch is None or time.time() < until_epoch:
            values = {x.split()[0]: int(x.split()[1]) * 1024 for x in Path('/proc/meminfo').read_text().splitlines()
                      if x.startswith(fields)}
            f.write(f"{time.time():.3f},{values['MemAvailable:']},{values['SwapFree:']}\n"); f.flush()
            nxt += interval
            time.sleep(max(0., nxt - time.time()))


def memprobe_summary(samples, out):
    q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
    per, avail, lanes = {}, [], []
    for line in Path(samples).read_text().splitlines():
        s = json.loads(line)
        avail.append(s['available'])
        lanes.append(len(s['units']))
        for unit, v in s['units'].items():
            per.setdefault(unit, []).append(v)
    gib = lambda b: round(b / 2**30, 3)
    units = {u: dict(samples=len(v), peakRssGiB=gib(max(x['rss'] for x in v)), p95RssGiB=gib(q([x['rss'] for x in v], .95)),
                     medianRssGiB=gib(q([x['rss'] for x in v], .5)), peakPssGiB=gib(max(x['pss'] for x in v)),
                     p95PssGiB=gib(q([x['pss'] for x in v], .95)), minPssGiB=gib(min(x['pss'] for x in v)),
                     maxProcs=max(x['procs'] for x in v)) for u, v in sorted(per.items())}
    kinds = {}
    for u, v in units.items():
        kinds.setdefault(u.split('/')[0], []).append(v)
    summary = dict(schema='uu-cert-a1-memprobe@1', units=units, byRun={k: dict(units=len(v),
                   peakRssGiB=max(x['peakRssGiB'] for x in v), peakPssGiB=max(x['peakPssGiB'] for x in v),
                   p95PssGiB=max(x['p95PssGiB'] for x in v), p95RssGiB=max(x['p95RssGiB'] for x in v)) for k, v in kinds.items()},
                   availableGiB=dict(min=gib(min(avail)), p05=gib(q(avail, .05)), median=gib(q(avail, .5))) if avail else None,
                   maxConcurrentUnits=max(lanes) if lanes else 0, samples=len(avail), samplesSha256=attempt.sha(samples))
    attempt.dump(out, summary, exclusive=True)
    return summary


# ---- lane probe: the production lane count from a 2-3-3-2 run --------------------------------------------------------

PROBE_LANES = (2, 3, 3, 2)
LIVE_PHASES = ('WAIT_MEMORY', 'WAIT_MEMORY_OR_BROKER', 'RUNNING')
REFUSED = 'lane-probe-result refused: '
FALLBACK = 'integrity failure unresolved by deadline: '
NO_RESULT = 'no probe result by deadline: '
PROBE_LOG = 'probe.log'  # the detached launch writes the probe's stdout and stderr here


class ProbeRefused(ValueError):
    """A setup or integrity fault: no result is written, so the lane count stays undecided until the fault is fixed
    or the deadline fallback (lane_probe_fallback) writes a probeFailed result."""


def lane_probe_result(out, runs, memprobes):
    """The lane-probe result file the lock step reads, from four probe runs in 2-3-3-2 order.
    Refused, writing nothing (ProbeRefused): runs out of order, unequal or overlapping slot sets, broken manifests, a
    unit still live, a terminal receipt missing or bound to another config, a completed 3-lane unit without memory
    samples, a non-finite input. These are our setup faults.
    probeFailed (written; the lock step then uses 2 lanes): the probe ran but gives no valid comparison, e.g. a run
    stopped before all its units ran, 0 completed games in a lane count, or no completed 3-lane unit.
    Otherwise rateN = completed games / wall hours summed over both N-lane runs, and the peak is the largest unit
    (= lane) RSS over both 3-lane runs."""
    import datetime
    import math
    runs = [Path(r) for r in runs]
    if len(runs) != 4 or len({r.name for r in runs}) != 4:
        raise ProbeRefused('Four distinct probe runs are required, in 2-3-3-2 order')
    peaks = {}
    for m in memprobes:
        for name, v in json.loads(Path(m).read_bytes())['units'].items():
            if not math.isfinite(v['peakRssGiB']):
                raise ProbeRefused(f'{m}: non-finite peak for {name}')
            peaks.setdefault(name, []).append(v['peakRssGiB'])
    rows, sets, failed = [], [], []
    for run, lanes in zip(runs, PROBE_LANES):
        cfg = json.loads((run / 'config.json').read_bytes())
        if cfg['lanes'] != lanes:
            raise ProbeRefused(f'{run.name}: {cfg["lanes"]} lanes where the 2-3-3-2 order needs {lanes}')
        problems = attempt.integrity(run)
        if problems:
            raise ProbeRefused(f'{run.name}: manifest integrity {problems[:3]}')
        slots = sorted({r['slot'] for r in json.loads((run / 'slots.json').read_bytes())})
        sets.append(set(slots))
        reports = [attempt.unit_report(run, u) for u in cfg['units']]
        if any(r['phase'] in LIVE_PHASES for r in reports):
            raise ProbeRefused(f'{run.name}: a unit is still live')
        row = dict(run=run.name, lanes=lanes, slots=len(slots),
                   slotsSha256=hashlib.sha256('\n'.join(slots).encode()).hexdigest(), units=len(reports),
                   unitsComplete=sum(r['phase'] == 'COMPLETE' for r in reports), configSha256=attempt.sha(run / 'config.json'))
        rows.append(row)
        if any(r['phase'] not in attempt.FINISHED for r in reports):
            failed.append(f'{run.name}: {len(reports) - sum(r["phase"] in attempt.FINISHED for r in reports)} unit(s) never ran')
            continue
        receipt_path = run / 'terminal-receipt.json'
        if not receipt_path.exists():
            raise ProbeRefused(f'{run.name}: no terminal receipt')
        receipt = json.loads(receipt_path.read_bytes())
        if receipt['configSha256'] != row['configSha256']:
            raise ProbeRefused(f'{run.name}: terminal receipt is for another config')
        when = lambda k: [datetime.datetime.fromisoformat(r[k]) for r in reports]
        hours = (max(when('endedUtc')) - min(when('startedUtc'))).total_seconds() / 3600
        games = sum(v.get('TERMINAL', 0) for v in receipt['statesByArm'].values())
        complete = [f"{run.name}/{u['unit']}" for u, r in zip(cfg['units'], reports) if r['phase'] == 'COMPLETE']
        if lanes == 3 and any(u not in peaks for u in complete):
            raise ProbeRefused(f'{run.name}: a completed unit has no memory samples')
        row.update(scheduledGames=receipt['scheduled'], completedGames=games, wallHours=round(hours, 4),
                   gamesPerHour=round(games / hours, 3) if hours > 0 else None,
                   terminalReceiptSha256=attempt.sha(receipt_path),
                   peakLaneRssGiB=max((x for u in complete for x in peaks.get(u, [])), default=None))
    if len({len(x) for x in sets}) != 1:
        raise ProbeRefused(f'Probe slot sets differ in size: {[len(x) for x in sets]}')
    overlap = [(runs[i].name, runs[j].name) for i in range(4) for j in range(i + 1, 4) if sets[i] & sets[j]]
    if overlap:
        raise ProbeRefused(f'Probe slot sets overlap: {overlap}')
    rate = {}
    for n in (2, 3):
        done = [r for r in rows if r['lanes'] == n and 'wallHours' in r]
        games, hours = sum(r['completedGames'] for r in done), sum(r['wallHours'] for r in done)
        rate[n] = games / hours if hours > 0 else 0.0
        if games <= 0 or hours <= 0:
            failed.append(f'0 completed games in the {n}-lane runs')
    peak = max((r.get('peakLaneRssGiB') or 0.0) for r in rows if r['lanes'] == 3)
    if peak <= 0:
        failed.append('no completed 3-lane unit')
    extra = dict(schema='uu-cert-a1-lane-probe@1', order='2-3-3-2',
                 rule='3 lanes only if rate3 >= 1.15 * rate2 and allUnitsComplete and maxLanePeakRssGiB <= 4.5; otherwise 2',
                 runs=rows, memprobes={str(m): attempt.sha(m) for m in memprobes},
                 producerSha256=attempt.sha(Path(__file__)), writtenUtc=attempt.now())
    if failed:
        result = dict(probeFailed=True, reason='; '.join(dict.fromkeys(failed)), allUnitsComplete=False) | extra
    else:
        if not all(map(math.isfinite, (rate[2], rate[3], peak))):
            raise ProbeRefused(f'Non-finite rate or peak: {rate} {peak}')
        result = dict(rate2GamesPerHour=round(rate[2], 3), rate3GamesPerHour=round(rate[3], 3),
                      allUnitsComplete=all(r['unitsComplete'] == r['units'] for r in rows), maxLanePeakRssGiB=peak) | extra
    attempt.dump(out, result, exclusive=True)
    return result


FALLBACK_NOT_BEFORE_ET = '2026-11-17T12:00:00'  # earliest time (ET) the deadline fallback may write a result


def probe_evidence(probe):
    """Why a probe left no result, from what it left behind: its last status phase (or that it never started) and the
    last line of its log. Never blank."""
    status, parts = Path(probe) / 'status.json', []
    if not status.exists():
        parts.append('never started (no status.json)')
    else:
        try:
            s = json.loads(status.read_bytes())
        except (OSError, ValueError) as e:
            parts.append(f'status.json unreadable ({type(e).__name__})')
        else:
            phase = s.get('phase') if isinstance(s, dict) else None
            parts.append(f'last probe phase {phase} at {s.get("observedUtc")}' if isinstance(phase, str) and phase
                         else 'status.json without a phase')
            for key in ('stoppedEarly', 'refusal'):
                if isinstance(s, dict) and s.get(key):
                    parts.append(f'{key}: {s[key]}')
    log = Path(probe) / PROBE_LOG
    if log.exists():
        lines = [x.strip() for x in log.read_text(errors='replace').splitlines() if x.strip()]
        parts.append('last log line: ' + (lines[-1][:300] if lines else '(log empty)'))
    return '; '.join(parts)


def lane_probe_fallback(out, refusal_file, now=None):
    """The deadline fallback: from FALLBACK_NOT_BEFORE_ET on, any absence of a result file, for any reason, becomes
    exactly {probeFailed, reason}, which the lock step reads as 2 lanes. A non-empty refusal is quoted (first line)
    and kept beside the result. A missing or empty refusal (the probe never started, its preflight failed, or it died mid-run)
    gets a reason built from the probe's own status and log. Refused before the deadline or when any result file
    already exists."""
    import datetime
    from zoneinfo import ZoneInfo
    et = ZoneInfo('America/New_York')
    now = now or datetime.datetime.now(et)
    if now < datetime.datetime.fromisoformat(FALLBACK_NOT_BEFORE_ET).replace(tzinfo=et):
        raise ValueError(f'Deadline fallback refused before {FALLBACK_NOT_BEFORE_ET} ET')
    out = Path(out)
    if out.exists():
        raise ValueError(f'{out} already exists: the fallback never replaces a result')
    refusal = Path(refusal_file)
    text = refusal.read_text() if refusal.exists() else ''
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    if lines:
        with out.with_name(out.stem + '.refusal.txt').open('x') as f:
            f.write(text)
        result = dict(probeFailed=True, reason=FALLBACK + lines[0].removeprefix(REFUSED))
    else:
        result = dict(probeFailed=True, reason=NO_RESULT + probe_evidence(out.parent))
    attempt.dump(out, result, exclusive=True)
    return result


PROBE_RUNS = ('r1-2lane', 'r2-3lane', 'r3-3lane', 'r4-2lane')
PROBE_UNITS_PER_RUN = 6  # whole rounds at both lane counts: 3 rounds at 2 lanes, 2 at 3


def probe_plan(chunks, units_per_run=PROBE_UNITS_PER_RUN):
    """Split one-pair units, in block order, into the four runs: equal and disjoint by construction."""
    if len(chunks) < 4 * units_per_run:
        raise ValueError(f'{len(chunks)} units cannot fill four runs of {units_per_run}')
    return {name: chunks[i * units_per_run:(i + 1) * units_per_run] for i, name in enumerate(PROBE_RUNS)}


def probe_resources(resources, yielding):
    """The probe's resources: the locked run's, except jobs registered to yield to attempt processes, which may stay live
    during the probe (a still-exclusive job would refuse it)."""
    unknown = set(yielding) - set(resources.get('exclusiveOf', []))
    if unknown:
        raise ValueError(f'Not in exclusiveOf: {sorted(unknown)}')
    return dict(resources, exclusiveOf=[m for m in resources.get('exclusiveOf', []) if m not in yielding])


def lane_probe_build(out, settings, bindings, base_runtime, shared_showdown, node, yielding):
    """The 2-3-3-2 lane probe: 24 exposed pairs by salted hash, one pair (128 games) per unit, six units
    per run, the patched controller's resources. Qualification runs only: no ledger, no fresh family."""
    out = Path(out)
    settings = dict(settings, resources=probe_resources(settings['resources'], yielding))  # before anything is written
    block, families, sim = exposed_block(out, settings, bindings, 'cert-a1-lane-probe', 4 * PROBE_UNITS_PER_RUN,
                                         shared_showdown, node)
    chunks = [json.loads(p.read_bytes()) for p in sorted((out / 'block/unit-slots').glob('u*.json'))]
    runs = {}
    for (name, part), lanes in zip(probe_plan(chunks).items(), PROBE_LANES):
        rows = [r for c in part for r in c]
        attempt.write_run(out, name, rows, part, policies(settings, ['H34', 'O34', attempt.HOME_B1]), settings,
                          attempt.HOME_B1, base_runtime, out / 'block/pool', out / 'block/block.json', lanes)
        runs[name] = dict(lanes=lanes, units=len(part), games=len(rows), slots=len({r['slot'] for r in rows}),
                          configSha256=attempt.sha(out / name / 'config.json'))
    build = dict(schema='uu-cert-a1-lane-probe-build@1', order='2-3-3-2', runs=runs, families=families, simulator=sim,
                 block=block, resources=settings['resources'], yielding=sorted(yielding),
                 producerSha256=attempt.sha(Path(__file__)), builtUtc=attempt.now())
    attempt.dump(out / 'build.json', build, exclusive=True)
    return build


def lane_probe_preflight(probe, checks, now=None, procs=None, gpu=None):
    """The launch preconditions, each with its evidence; all must hold. checks: original (replay dir that must be closed
    with no live process), finished (replay dir past its registered hard stop with no live process), yielding (replay
    dir whose registered yield patterns must match this process), dryRunStatus (must read PASS), projectRoot, and
    runbook + inputsManifest: step 0, the inputs verified against the manifest sha the runbook states."""
    import datetime
    from zoneinfo import ZoneInfo
    now = now or datetime.datetime.now(ZoneInfo('America/New_York'))
    procs = list(attempt.processes()) if procs is None else procs
    live = lambda d: [pid for pid, argv in procs if Path(d).name in ' '.join(argv)]
    out = {}
    original = Path(checks['original'])
    closure = original / 'execution/closure.json'
    phase = json.loads(closure.read_bytes())['phase'] if closure.exists() else None
    out['originalClosed'] = dict(ok=bool(phase and phase.startswith('CLOSED')) and not live(original), closurePhase=phase,
                                 liveProcesses=live(original))
    finished = Path(checks['finished'])
    hard = datetime.datetime.fromisoformat(json.loads((finished / 'preregistration.json').read_bytes())['deadline']['hardStopUtc'])
    out['finishedPastHardStop'] = dict(ok=now >= hard and not live(finished), hardStopUtc=hard.isoformat(),
                                     liveProcesses=live(finished))
    yielding = Path(checks['yielding'])
    res = json.loads((yielding / 'preregistration.json').read_bytes())['resources']
    me = ' '.join(sys.argv)
    hits = [x for x in res['yieldToProcesses'] if re.search(x, me)]
    out['yieldingYieldsToProbe'] = dict(ok=bool(hits) and not any(x in me for x in res.get('yieldExcludeSubstrings', [])),
                                    matchingPatterns=hits, preregistrationSha256=attempt.sha(yielding / 'preregistration.json'))
    pids = attempt.gpu_compute_pids() if gpu is None else gpu()
    argv = {pid: ' '.join(a) for pid, a in procs}
    ours = [pid for pid in pids or [] if checks['projectRoot'] in argv.get(pid, '')]
    out['noProjectGpuWork'] = dict(ok=pids is not None and not ours, gpuQueryOk=pids is not None, projectGpuPids=ours)
    found = re.findall(r'^INPUTS_SHA256=([0-9a-f]{64})$', Path(checks['runbook']).read_text(), re.M)
    problems = (attempt.verify_inputs(checks['inputsManifest'], found[0], checks.get('root', attempt.PROJECT))
                if len(found) == 1 else ['the runbook must state exactly one INPUTS_SHA256= line'])
    out['inputsVerified'] = dict(ok=not problems, problems=len(problems), first=problems[:10],  # runbook step 0
                                 expectedSha256=found[0] if len(found) == 1 else None)
    dry = Path(checks['dryRunStatus'])
    result = json.loads(dry.read_bytes()).get('result') if dry.exists() else None
    out['dryRunPassed'] = dict(ok=result == 'PASS', result=result, path=str(dry))
    report = dict(schema='uu-cert-a1-lane-probe-preflight@1', checkedEt=now.isoformat(), ok=all(v['ok'] for v in out.values()),
                  preconditions=out)
    attempt.dump(Path(probe) / 'preflight.json', report, exclusive=True)
    return report


def lane_probe(probe, checks, not_before=None, call=subprocess.run, sleep=None, preflight=lane_probe_preflight, sample=True,
               cpu_only=attempt.require_cpu_only):
    """The detached probe: wait for the launch time, check the preconditions, then each run in 2-3-3-2 order (memory
    sampler beside it, then its terminal receipt). A run that does not complete every unit stops the probe (the rule then
    gives 2 lanes whatever follows); the result (or the refusal) is always written."""
    import datetime
    import time
    from zoneinfo import ZoneInfo
    probe, here = Path(probe), Path(__file__).resolve().parent
    status = dict(schema='uu-cert-a1-lane-probe-status@1', phase='WAITING', notBeforeEt=not_before, runs={})
    save = lambda **kw: attempt.dump(probe / 'status.json', status | kw | dict(observedUtc=attempt.now()))
    save()
    if not_before:
        when = datetime.datetime.fromisoformat(not_before).replace(tzinfo=ZoneInfo('America/New_York'))
        while datetime.datetime.now(ZoneInfo('America/New_York')) < when:
            (sleep or time.sleep)(30)
    cpu_only()
    if not preflight(probe, checks)['ok']:
        save(phase='PREFLIGHT_FAILED'); return 3
    py = sys.executable
    for name in PROBE_RUNS:
        run = probe / name
        status['runs'][name] = dict(startedUtc=attempt.now()); save(phase=f'RUNNING {name}')
        sampler = subprocess.Popen([py, str(here / 'attempt_qualify.py'), 'memprobe', str(probe / f'memprobe-{name}.json'),
                                    '--runs', str(run)]) if sample else None
        rc = call([py, str(here / 'attempt.py'), 'run', str(run)]).returncode
        cfg = json.loads((run / 'config.json').read_bytes())
        phases = [attempt.unit_report(run, u)['phase'] for u in cfg['units']]
        if all(x in attempt.FINISHED for x in phases):
            call([py, str(here / 'attempt.py'), 'terminal', str(run)])
        if sampler is not None:
            try:
                sampler.wait(timeout=300)
            except subprocess.TimeoutExpired:
                sampler.terminate(); sampler.wait()
                memprobe_summary(Path(str(probe / f'memprobe-{name}.json') + '.samples.jsonl'), probe / f'memprobe-{name}.json')
        status['runs'][name] |= dict(returncode=rc, endedUtc=attempt.now(), phases={x: phases.count(x) for x in set(phases)})
        if any(x != 'COMPLETE' for x in phases):
            status['stoppedEarly'] = f'{name} did not complete every unit; later runs never start (the rule gives 2 lanes)'
            break
    save(phase='RESULT')
    memprobes = sorted(probe.glob('memprobe-*.json'))
    try:
        r = lane_probe_result(probe / 'result.json', [probe / n for n in PROBE_RUNS], memprobes)
    except ProbeRefused as e:
        (probe / 'refusal.txt').write_text(REFUSED + str(e) + '\n')
        save(phase='REFUSED', refusal=str(e)); return 2
    save(phase='DONE', result={k: v for k, v in r.items() if k not in ('runs', 'memprobes')})
    return 0


# ---- re-nomination: the nomination screen's families and slots under the registered harness ---------------------------

def renomination(out, settings, screen, base, families_per_unit, lanes):
    """Screen slots (uu_actor_ensemble_v1) with the registered seats: home H34/CAND (displayed pick), away O34.
    Slots whose home or away team carries Revival Blessing are excluded (the supply rule), before any game."""
    out, screen = Path(out), Path(screen)
    project, pool = Path(settings['projectRoot']), Path(settings['projectRoot']) / '.local-data/uu-team-pool-v1'
    panel = json.loads((screen / 'panel.json').read_bytes())
    records = {r['family']: r for r in panel['progress']}
    revival = sorted(f for f, r in records.items() if b'Revival Blessing' in (pool / r['source']).read_bytes())
    files = sorted(screen.glob('slots/B0-*.json')) + sorted(screen.glob('slots/ENS-*.json'))
    by = {}
    for f in files:
        for r in json.loads(f.read_bytes()):
            by.setdefault(r['slot'], {})[r['arm']] = r
    index = {f: i for i, f in enumerate(r['family'] for r in panel['progress'])}
    key = lambda s: (index[by[s]['B0']['family']], int(s.split('-')[0][1:]), s.split('-')[2])
    kept, dropped = [], []
    for k, s in enumerate(sorted(by, key=key)):
        a, b = by[s]['B0'], by[s]['B1']
        if any(a[x] != b[x] for x in ('families', 'home', 'policySeed', 'family')):
            raise ValueError('Screen arms are not paired')
        (dropped if set(a['families'].values()) & set(revival) else kept).append(s)
    rows, chunks = [], []
    for n, s in enumerate(kept):
        for arm in (('B0', 'B1') if n % 2 == 0 else ('B1', 'B0')):
            r = by[s][arm]
            away = 'p2' if r['home'] == 'p1' else 'p1'
            rows.append(dict(id=r['id'], slot=s, arm=arm, pair=r['family'], home=r['home'], homeFamily=r['family'],
                             policySeed=r['policySeed'], families=r['families'],
                             models={r['home']: 'H34' if arm == 'B0' else attempt.HOME_B1, away: attempt.OPPONENT}))
    homes = list(dict.fromkeys(r['homeFamily'] for r in rows))
    for i in range(0, len(homes), families_per_unit):
        chunk = set(homes[i:i + families_per_unit])
        chunks.append([r for r in rows if r['homeFamily'] in chunk])
    used = sorted({f for r in rows for f in r['families'].values()})
    block = dict(schema='uu-certification-block@1', certification=False, exposure='EXPOSED_DEVELOPMENT',
                 poolManifestSha256=sha(pool / 'manifest.json'), teamRoot='teams/uu_train_v1',
                 families=[{k: records[f][k] for k in ('family', 'key', 'source', 'sha256')} for f in used])
    out.mkdir(parents=True)
    attempt.dump(out / 'block.json', block)
    write_run(out, 'run', rows, None, policies(settings, ['H34', 'O34', attempt.HOME_B1]), settings, attempt.HOME_B1,
              base=base, pool=pool, block=out / 'block.json', chunks=chunks, lanes=lanes)
    return dict(slots=len(kept), games=len(rows), droppedSlots=dropped, revivalFamilies=revival, homeFamilies=homes,
                units=len(chunks), screenSlotFiles={str(f.resolve().relative_to(project)): sha(f) for f in files},
                screenPanelSha256=sha(screen / 'panel.json'), revivalRule='supply excludes Revival Blessing')


def renomination_score(run, prereg, project):
    """Registered pair-mean form with home families as clusters (analyze.paired_inference), after the terminal receipt.
    Refuses unless the prereg binds the run config and every bound addendum by its current SHA-256."""
    run, prereg = Path(run), json.loads(Path(prereg).read_bytes())
    if not (run / 'terminal-receipt.json').exists():
        raise RuntimeError('NO_INTERIM_LOOK: terminal receipt required')
    for row in prereg['binds']:
        if sha(Path(project) / row['path']) != row['sha256']:
            raise RuntimeError(f'Prereg binding changed or missing: {row["path"]}')
    if sha(run / 'config.json') != prereg['run']['configSha256']:
        raise RuntimeError('Run config is not the preregistered one')
    seed, threshold = prereg['estimator']['bootstrapSeed'], prereg['readingRule']['threshold']
    cfg = json.loads((run / 'config.json').read_bytes())
    schedule = json.loads((run / 'slots.json').read_bytes())
    rows = {r['id']: r for r in schedule}
    scores = {}
    for u in cfg['units']:
        for g in attempt.read_jsonl(run / 'units' / u['unit'] / 'worker-0/games.jsonl'):
            scores[g['id']] = attempt.home_score(g, rows[g['id']])
    slots = {}
    for r in schedule:
        slots.setdefault(r['slot'], {'family': r['homeFamily']})[r['arm']] = scores.get(r['id'])
    from analyze import paired_inference
    complete = [dict(family=s['family'], slotID=k, score=s['B1'] - s['B0']) for k, s in slots.items()
                if s['B0'] is not None and s['B1'] is not None]
    fill = lambda s, lo: [(0. if lo else 1.) if s['B1'] is None else s['B1'], (1. if lo else 0.) if s['B0'] is None else s['B0']]
    bound = lambda lo: paired_inference([dict(family=s['family'], slotID=k, score=fill(s, lo)[0] - fill(s, lo)[1])
                                         for k, s in slots.items()], 'score', seed=seed)
    primary = paired_inference(complete, 'score', seed=seed)
    mean = primary['mean']
    reading = prereg['readingRule']['atOrAbove' if mean is not None and mean >= threshold else 'below']
    missing = {a: sum(1 for s in slots.values() if s[a] is None) for a in attempt.ARMS}
    b1 = [s['B1'] for s in slots.values() if s['B1'] is not None]
    return dict(check='renomination', slots=len(slots), completeSlots=len(complete), missingArms=missing,
                primary=primary, pessimistic=bound(True), optimistic=bound(False), reading=reading,
                candidateScore=sum(b1) / len(b1) if b1 else None,
                terminalReceiptSha256=sha(run / 'terminal-receipt.json'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('check', choices=['fixtures', 'renomination', 'renomination-score', 'rehearsal', 'lock-inputs', 'arms',
                                     'scores', 'picks', 'hidden', 'trapped', 'speed', 'memprobe-build', 'memprobe', 'memavail', 'lane-probe-result', 'lane-probe-build', 'lane-probe'])
    p.add_argument('--memprobes', nargs='*'); p.add_argument('--deadline-fallback')
    p.add_argument('--yielding', nargs='*', default=[]); p.add_argument('--not-before'); p.add_argument('--checks')
    p.add_argument('--until-epoch', type=float)
    p.add_argument('--runs', nargs='*'); p.add_argument('--renom-run'); p.add_argument('--interval', type=float, default=1.0)
    p.add_argument('--min-available-gib', type=float, default=16); p.add_argument('--stop-below-gib', type=float, default=8)
    p.add_argument('--manifest')
    p.add_argument('--bindings'); p.add_argument('--pairs', type=int, default=3); p.add_argument('--showdown'); p.add_argument('--node')
    p.add_argument('--screen'); p.add_argument('--base'); p.add_argument('--families-per-unit', type=int, default=4)
    p.add_argument('--lanes', type=int); p.add_argument('--prereg')
    p.add_argument('run'); p.add_argument('--settings'); p.add_argument('--out')
    a = p.parse_args()
    if a.check == 'memprobe-build':
        s = json.loads(Path(a.settings).read_bytes())
        res = dict(s['resources'], minimumAvailableGiB=a.min_available_gib, stopBelowAvailableGiB=a.stop_below_gib)
        print(json.dumps(memprobe_build(a.run, s, a.renom_run, a.base, res, a.lanes or 3), indent=1)); return 0
    if a.check == 'lane-probe-build':  # run = probe dir (new)
        b = lane_probe_build(a.run, json.loads(Path(a.settings).read_bytes()), a.bindings, a.base, a.showdown, a.node, a.yielding)
        print(json.dumps(b['runs'], indent=1)); return 0
    if a.check == 'lane-probe':  # run = built probe dir; --checks JSON file of preflight paths; --not-before ET wall time
        return lane_probe(a.run, json.loads(Path(a.checks).read_bytes()), a.not_before)
    if a.check == 'lane-probe-result':  # run = result.json; --runs in 2-3-3-2 order, or --deadline-fallback REFUSAL_FILE
        if a.deadline_fallback:
            print(json.dumps(lane_probe_fallback(a.run, a.deadline_fallback))); return 0
        try:
            r = lane_probe_result(a.run, a.runs or [], a.memprobes or [])
        except ProbeRefused as e:
            print(REFUSED + str(e), file=sys.stderr); return 2
        print(json.dumps({k: v for k, v in r.items() if k not in ('runs', 'memprobes')}))
        return 0
    if a.check == 'memavail':
        memavail(a.run, a.interval, a.until_epoch); return 0
    if a.check == 'memprobe':
        print(json.dumps(memprobe(a.run, a.runs, a.interval), indent=1)); return 0
    if a.check == 'lock-inputs':
        print(json.dumps(lock_inputs(a.run, a.manifest, a.bindings, a.showdown, a.node), indent=1)); return 0
    if a.check == 'rehearsal':
        print(json.dumps(rehearsal(a.run, json.loads(Path(a.settings).read_bytes()), a.bindings, a.base, a.pairs, a.lanes,
                                   a.showdown, a.node), indent=1)); return 0
    if a.check == 'renomination':
        print(json.dumps(renomination(a.run, json.loads(Path(a.settings).read_bytes()), a.screen, a.base,
                                      a.families_per_unit, a.lanes), indent=1)); return 0
    if a.check == 'renomination-score':
        result = renomination_score(a.run, a.prereg, Path(__file__).resolve().parents[2])
        attempt.dump(a.out, result, exclusive=True)
        print(json.dumps({k: v for k, v in result.items()}, indent=1)); return 0
    if a.check == 'fixtures':
        print(json.dumps(build(a.run, json.loads(Path(a.settings).read_bytes())), indent=1)); return 0
    if a.check in ('picks', 'hidden', 'trapped'):
        settings = json.loads(Path(a.settings).read_bytes())
        sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'metamon_port'), str(Path(__file__).resolve().parents[1] / 'uu_selfplay')]
        from common import setup
        setup('torch-cpu')
        members = {'H34': [settings['e34']], 'CAND': settings['members']}
        if a.check == 'trapped':
            result = trapped(a.run, Advisor(members['H34'], settings['source'], settings['lead']), Path(a.out).parent / 'forbidden',
                             settings['companionRoot'])
            result['pass'] = result.pop('pass_'); attempt.dump(a.out, result, exclusive=True)
            print(json.dumps({k: v for k, v in result.items() if k != 'cases'}, indent=1)); return 0
        names = {r['models'][r['home']] for r in json.loads((Path(a.run) / 'slots.json').read_bytes())}
        advisors = {n: Advisor(members['CAND' if n == 'CAND' else 'H34'], settings['source'], settings['lead']) for n in names}
        result = picks(a.run, advisors, Path(a.out).parent / 'forbidden', settings['companionRoot']) if a.check == 'picks' else hidden(a.run, advisors)
    else:
        result = {'arms': arms, 'scores': scores, 'speed': speed}[a.check](a.run)
    if 'pass_' in result:
        result['pass'] = result.pop('pass_')
    attempt.dump(a.out, result, exclusive=True)
    print(json.dumps({k: v for k, v in result.items() if k not in ('rows', 'mismatches')}, indent=1)[:4000])


if __name__ == '__main__':
    raise SystemExit(main())
