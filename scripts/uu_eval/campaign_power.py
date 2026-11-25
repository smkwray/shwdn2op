"""Attempt-1 inference qualification by simulation and exposed data; never admits a campaign.

Subcommands:
  profile      exposed paired screens (games.jsonl) and native run receipts ->
               tie, discordance, matchup and failure estimates
  simulate     one preregistered job (reproduction, calibration or validation)
  qualify      calibration + validation results -> per-n cutoff and gate table
Decisions use an exact integer form of campaign_inference.bounds and are
cross-checked against that scalar Fraction kernel on every setting.

Production model (per family pair): matchup logit m ~ N(0, tau^2) and seat
shift h give q1 = expit(m+h), q2 = expit(m-h); the four home-roster x seat
cells have B0 home-win probabilities (q1, q2, 1-q2, 1-q1), so the pair's B0
mean is exactly 1/2. A family effect d (two-point, declared mean/SD/skew,
clamped to the feasible range |d| <= (1-tie)/2) moves each cell toward its
room: p1 = p0 + 2d'(1-p0) or p0 - 2|d'|p0, d' = d/(1-tie). Arms share one
uniform with probability rho, otherwise draw independently; each arm then
ties with probability tie; censoring removes arms by mode and rate.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from campaign_inference import (MIN_CRITICAL, bounds, hoeffding_half_width)

SCHEMA = 'uu-cert-a1-inference-qualification@1'
CELLS = 4
# Endpoint: (side, bound). L: lower bound above bound; U: upper bound below bound.
ENDPOINTS = {'L0': ('L', Fraction(0)), 'L05': ('L', Fraction(1, 20)),
             'U05': ('U', Fraction(1, 20)), 'U08': ('U', Fraction(2, 25))}
# Boundary errors (true effect exactly at the boundary) and power endpoints.
ERRORS = {0.0: ['L0'], 0.05: ['L05', 'U05'], 0.08: ['U08']}
POWER = {0.08: ['L0'], 0.1: ['L0'], 0.0: ['U08']}
OUTCOMES = 'WTLM'


# ---------- exact integer decisions -------------------------------------------------

def bound_units(bound, slots):
    value = 25*bound*2*slots
    if value.denominator != 1:
        raise ValueError('Bound is not representable in integer slot units')
    return int(value)


def endpoint_counts(pess, opt, counts, grid, slots, names=tuple(ENDPOINTS)):
    """pess/opt: int64 (T, P) pair sums of 2*(B1-B0). Returns {endpoint: (len(counts), len(grid)) int}.

    L > b  <=>  A > 0 and 16 A^2 (n-1) > 25 k^2 V, A = 25 S1 - 25*b*2m*n, V = n S2 - S1^2,
    with critical value k/20, S1/S2 prefix sums over the first n pairs (in registered order).
    """
    idx = np.asarray(counts)-1; n = np.asarray(counts, dtype=np.int64)[None, :]
    stats = {}
    for side, s in (('L', pess), ('U', opt)):
        s = s.astype(np.int64)
        c1 = np.cumsum(s, 1)[:, idx]; c2 = np.cumsum(s*s, 1)[:, idx]
        stats[side] = (c1, n*c2-c1*c1)
    out = {}
    for name in names:
        side, bound = ENDPOINTS[name]
        c1, v = stats[side]; b = bound_units(bound, slots)*n
        a = 25*c1-b if side == 'L' else b-25*c1
        lhs = 16*a*a*(n-1)
        if np.any(lhs < 0) or np.any(v < 0):
            raise OverflowError('Integer decision kernel overflowed')
        out[name] = np.stack([((a > 0) & (lhs > 25*k*k*v)).sum(0) for k in grid], axis=1)
    return out


def float_z(s, counts, bound, slots, side):
    idx = np.asarray(counts)-1; n = np.asarray(counts, dtype=float)[None, :]
    m = np.cumsum(s, 1)[:, idx]/(2*slots*n)
    var = (np.cumsum((s/(2*slots))**2, 1)[:, idx]-n*m*m)/(n-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        z = (m-float(bound))/np.sqrt(var/n)
    return z if side == 'L' else -z


def t_quantile(p, df):
    """Student t quantile by the Cornish-Fisher expansion (Abramowitz & Stegun 26.7.5)."""
    z = normal_quantile(p)
    g1 = (z**3+z)/4; g2 = (5*z**5+16*z**3+3*z)/96
    g3 = (3*z**7+19*z**5+17*z**3-15*z)/384
    g4 = (79*z**9+776*z**7+1482*z**5-1920*z**3-945*z)/92160
    return z+g1/df+g2/df**2+g3/df**3+g4/df**4


def normal_quantile(p):
    lo, hi = -10., 10.
    for _ in range(200):
        mid = (lo+hi)/2
        if 0.5*math.erfc(-mid/math.sqrt(2)) < p:lo = mid
        else:hi = mid
    return (lo+hi)/2


# ---------- Monte Carlo binomial bounds ---------------------------------------------

def _log_pmf(n, p):
    k = np.arange(n+1); lf = np.concatenate([[0.], np.cumsum(np.log(np.arange(1, n+1)))])
    return lf[n]-lf[k]-lf[n-k]+k*math.log(p)+(n-k)*math.log1p(-p)


def cp_upper(k, n, a=0.05):
    """One-sided Clopper-Pearson upper bound: largest p with P(Bin(n,p) <= k) >= a."""
    if k >= n:return 1.
    lo, hi = 0., 1.
    for _ in range(80):
        mid = (lo+hi)/2
        if np.exp(_log_pmf(n, mid)[:k+1]).sum() > a:lo = mid
        else:hi = mid
    return hi


def cp_lower(k, n, a=0.05):
    return 1-cp_upper(n-k, n, a)


def max_error_count(n, target=0.025):
    """Largest count whose 95% upper bound is <= target (monotone in count)."""
    lo, hi = -1, n
    while hi-lo > 1:
        mid = (lo+hi)//2
        if cp_upper(mid, n) <= target:lo = mid
        else:hi = mid
    return lo


def min_power_count(n, target=0.90):
    lo, hi = -1, n
    while hi-lo > 1:
        mid = (lo+hi)//2
        if cp_lower(mid, n) >= target:hi = mid
        else:lo = mid
    return hi


# ---------- models -------------------------------------------------------------------

def two_point(mu, spread, shape, bound):
    """Family-effect law with mean mu and SD spread; low value has probability low."""
    if spread == 0:
        return np.asarray([mu]), np.asarray([1.])
    low = {'sym': .5, 'right': .9, 'left': .1}[shape]
    lo = mu-spread*math.sqrt((1-low)/low); hi = mu+spread*math.sqrt(low/(1-low))
    if hi > bound:
        hi = bound; lo = mu-spread**2/(hi-mu); low = (hi-mu)/(hi-lo)
    if lo < -bound:
        lo = -bound; hi = mu+spread**2/(mu-lo); low = (hi-mu)/(hi-lo)
    if lo < -bound-1e-12 or hi > bound+1e-12:
        raise ValueError('Infeasible family-effect law')
    return np.asarray([lo, hi]), np.asarray([low, 1-low])


def draw_effects(rng, size, mu, spread, shape, bound):
    if shape == 'normal':
        return np.clip(rng.normal(mu, spread, size), -bound, bound)
    values, probs = two_point(mu, spread, shape, bound)
    return values[(rng.random(size) >= probs[0]).astype(int)] if len(values) == 2 else np.full(size, values[0])


def expit(x):
    return 1/(1+np.exp(-x))


def cell_probabilities(m, h, d, tie):
    """Cell B0 and B1 home-win probabilities before ties; shapes (..., 4)."""
    q1, q2 = expit(m+h), expit(m-h)
    p0 = np.stack([q1, q2, 1-q2, 1-q1], axis=-1)
    lam = 2*np.abs(d/(1-tie))[..., None]
    if np.any(lam > 1+1e-12):
        raise ValueError('Family effect exceeds the feasible room')
    p1 = np.where((d >= 0)[..., None], p0+lam*(1-p0), p0-lam*p0)
    return p0, np.clip(p1, 0, 1)


def joint_law(p0, p1, rho, tie, c0, c1):
    """(..., 16) law over (B0, B1) in WTLM x WTLM; c0/c1 censor probs for W, T, L."""
    shared = np.stack([np.minimum(p0, p1), np.maximum(p0-p1, 0), np.maximum(p1-p0, 0), 1-np.maximum(p0, p1)], -1)
    indep = np.stack([p0*p1, p0*(1-p1), (1-p0)*p1, (1-p0)*(1-p1)], -1)
    j = (rho*shared+(1-rho)*indep).reshape(*p0.shape, 2, 2)
    tm = np.asarray([[1-tie, tie, 0], [0, tie, 1-tie]])
    j3 = np.einsum('...ab,ai,bj->...ij', j, tm, tm)
    e0 = np.zeros((3, 4)); e1 = np.zeros((3, 4))
    for i in range(3):
        e0[i, i], e0[i, 3] = 1-c0[i], c0[i]; e1[i, i], e1[i, 3] = 1-c1[i], c1[i]
    j4 = np.einsum('...ij,ia,jb->...ab', j3, e0, e1).reshape(*p0.shape, 16)
    if np.any(j4 < -1e-12) or not np.allclose(j4.sum(-1), 1, atol=1e-10):
        raise ArithmeticError('Invalid joint slot law')
    return np.maximum(j4, 0)/np.maximum(j4, 0).sum(-1, keepdims=True)


_B1P = {'W': 2, 'T': 1, 'L': 0, 'M': 0}; _B0P = {'W': 2, 'T': 1, 'L': 0, 'M': 2}
_B1O = {'W': 2, 'T': 1, 'L': 0, 'M': 2}; _B0O = {'W': 2, 'T': 1, 'L': 0, 'M': 0}
CATS = [(a, b) for a in OUTCOMES for b in OUTCOMES]
PESS = np.asarray([_B1P[b]-_B0P[a] for a, b in CATS], dtype=np.int64)
OPT = np.asarray([_B1O[b]-_B0O[a] for a, b in CATS], dtype=np.int64)
SCORE = {'W': Fraction(1), 'T': Fraction(1, 2), 'L': Fraction(0), 'M': None}


def censor_rates(mode, rate, mu, tie):
    zero = [0., 0., 0.]
    if mode == 'none':return zero, zero
    if mode == 'random':return [rate]*3, [rate]*3
    if mode == 'arm':return zero, [2*rate]*3
    if mode == 'armWin':return zero, [min(1., 2*rate/((1-tie)/2+mu)), 0., 0.]
    if mode == 'armLoss':return zero, [0., 0., min(1., 2*rate/((1-tie)/2-mu))]
    raise ValueError(mode)


def settings(job):
    rows = []
    for mu, (spread, shape), rho, cens in itertools.product(
            job['effects'], [(0., 'sym')]*(0. in job['spreads'])
            + [(s, k) for s in job['spreads'] if s for k in job['shapes']],
            job.get('couplings', [{'tau': None, 'rho': None}]), job.get('censoring', [{'mode': 'none', 'rate': 0.}])):
        rows.append(dict(effect=mu, spread=spread, shape=shape, tau=rho['tau'], rho=rho['rho'], censor=cens['mode'],
                         rate=cens['rate'], envelope=cens.get('envelope', 'none')))
    return rows


def simulate_setting(task):
    job, setting, seed = task
    rng = np.random.default_rng(seed); model = job['model']
    counts = job['pairCounts']; pairs = max(counts); slots = job['slotsPerPair']
    grid = job['criticalGrid']; names = sorted(set(ENDPOINTS))
    tie = model.get('tie', 0.); bound = .5*(1-tie) if model['kind'] == 'production' else 1.
    total = {k: np.zeros((len(counts), len(grid)), dtype=np.int64) for k in names}
    extra = np.zeros(len(counts), dtype=np.int64); checked = 0
    fb = np.zeros((len(counts), 5), dtype=np.int64)
    for start in range(0, job['trials'], job['chunk']):
        size = min(job['chunk'], job['trials']-start)
        d = draw_effects(rng, (size, pairs), setting['effect'], setting['spread'], setting['shape'], bound)
        if model['kind'] == 'planning':
            plus = rng.binomial(slots, (1+d)/2)
            cats = None; pess = opt = 2*(2*plus-slots)
        else:
            m = rng.normal(0., setting['tau'], (size, pairs))
            p0, p1 = cell_probabilities(m, model['seat'], d, tie)
            c0, c1 = censor_rates(setting['censor'], setting['rate'], setting['effect'], tie)
            law = joint_law(p0, p1, setting['rho'], tie, c0, c1)
            cats = rng.multinomial(slots//CELLS, law).sum(2)  # (size, pairs, 16)
            pess = cats@PESS; opt = cats@OPT
        part = endpoint_counts(pess, opt, counts, grid, slots, names)
        for k in names:total[k] += part[k]
        if model['kind'] == 'planning' and job.get('tCutoff'):
            for i, n in enumerate(counts):
                extra[i] += (float_z(pess, [n], 0., slots, 'L')[:, 0] > t_quantile(.975, n-1)).sum()
        if job.get('fallback'):
            # Fixed panel: the truth is this trial's own panel mean of family-pair effects.
            for i, n in enumerate(counts):
                hw = hoeffding_half_width(n*slots); truth = d[:, :n].mean(1)
                lo = pess[:, :n].sum(1)/(2*slots*n)-hw; hi = opt[:, :n].sum(1)/(2*slots*n)+hw
                fb[i] += [(lo > truth).sum(), (hi < truth).sum(), (lo > 0).sum(), (hi < .05).sum(), (hi < .08).sum()]
        if start == 0:
            checked = cross_check(pess, opt, cats, counts, grid, slots, part, setting)
    result = dict(setting=setting, seed=int(seed), trials=job['trials'], scalarChecks=checked, pairCounts=counts,
                  counts={k: v.tolist() for k, v in total.items()})
    if model['kind'] == 'planning' and job.get('tCutoff'):
        result['tCutoffL0'] = extra.tolist()
    if job.get('fallback'):
        result['fallback'] = [dict(pairs=n, halfWidth=hoeffding_half_width(n*slots),
                                   **dict(zip(['lowerAboveTruth', 'upperBelowTruth', 'lowerAboveZero',
                                               'upperBelow005', 'upperBelow008'], map(int, fb[i]))))
                              for i, n in enumerate(counts)]
    return result


def cross_check(pess, opt, cats, counts, grid, slots, part, setting):
    """Scalar Fraction kernel (campaign_inference.bounds) must agree on trial 0."""
    if 48 not in grid or slots != 64:
        return 0
    k = grid.index(48); checked = 0
    for n in sorted({counts[0], counts[len(counts)//2], counts[-1]}):
        pairs = {}
        for j in range(n):
            if cats is None:
                plus = (int(pess[0, j])//2+slots)//2
                rows = [(Fraction(0), Fraction(1))]*plus+[(Fraction(1), Fraction(0))]*(slots-plus)
            else:
                rows = [(SCORE[a], SCORE[b]) for c, (a, b) in enumerate(CATS) for _ in range(int(cats[0, j, c]))]
            pairs[f'{j:04d}'] = rows
        exact = bounds(pairs, MIN_CRITICAL)
        single = endpoint_counts(pess[:1], opt[:1], [n], [48], slots)
        mine = {'L0': exact['certify'], 'L05': exact['lowerAboveReport'],
                'U05': exact['upperBelowNegative'], 'U08': exact['upperBelowPlanning']}
        for name, value in mine.items():
            if bool(single[name][0, 0]) != value:
                raise ArithmeticError(f'Vector kernel disagrees with scalar kernel: {setting} n={n} {name}')
        checked += 1
    return checked


def simulate(job):
    if (job.get('schema') != SCHEMA or job['phase'] not in ('reproduction', 'calibration', 'validation', 'fallback')
            or job['trials'] < 1000 or not 1 <= job['workers'] <= 4
            or job['slotsPerPair'] % CELLS or any(k < 48 for k in job['criticalGrid'])
            or job['pairCounts'] != sorted(set(job['pairCounts'])) or job['pairCounts'][0] < 1):
        raise ValueError('Complete preregistered qualification job required')
    rows = settings(job)
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(job['seed']).spawn(len(rows))]
    with ProcessPoolExecutor(max_workers=job['workers']) as pool:
        results = list(pool.map(simulate_setting, [(job, r, s) for r, s in zip(rows, seeds)]))
    return dict(schema=SCHEMA, phase=job['phase'], realDataRead=False, modelCalls=0, panels=0,
                reservations=0, settings=len(rows), results=results)


# ---------- qualification table -----------------------------------------------------

def is_error_row(r, name):
    return name in ERRORS.get(round(r['setting']['effect'], 6), [])


def qualify(cal, val, job):
    grid = job['criticalGrid']; counts = job['pairCounts']
    kc, kv = max_error_count(cal['results'][0]['trials']), max_error_count(val['results'][0]['trials'])
    kp = min_power_count(val['results'][0]['trials'])
    table = []
    for i, n in enumerate(counts):
        worst = [max((r['counts'][e][i][g] for r in cal['results'] for e in ENDPOINTS if is_error_row(r, e)))
                 for g in range(len(grid))]
        chosen = next((g for g, w in enumerate(worst) if w <= kc), None)
        row = dict(pairs=n, calibrationWorstErrorsByCritical=[int(w) for w in worst], calibrationMaxErrorCount=kc)
        if chosen is None:
            table.append(row | dict(critical=None, gate='FAIL_NO_CUTOFF')); continue
        row['critical'] = str(Fraction(grid[chosen], 20))
        def scan(rows, kind):
            out = []
            for r in rows:
                for e in (ERRORS if kind == 'error' else POWER).get(round(r['setting']['effect'], 6), []):
                    out.append((r['counts'][e][i][chosen], e, r['setting']))
            return out
        main = [r for r in val['results'] if r['setting']['envelope'] in ('none', 'observed')]
        cap = [r for r in val['results'] if r['setting']['envelope'] == 'cap']
        errs = scan(val['results'], 'error'); pows = scan(main, 'power'); cap_pows = scan(cap, 'power')
        e_max = max(errs, key=lambda x: x[0]); trials = val['results'][0]['trials']
        def power_summary(items):
            out = {}
            for target in ('L0@0.08', 'L0@0.1', 'U08@0.0'):
                name, mu = target.split('@')
                sel = [x for x in items if x[1] == name and round(x[2]['effect'], 6) == float(mu)]
                if sel:
                    low = min(sel, key=lambda x: x[0])
                    out[target] = dict(minCount=low[0], rate=low[0]/trials, mcLower=cp_lower(low[0], trials),
                                       binding=low[2], **{'pass': bool(low[0] >= kp)})
            return out
        p_main = power_summary(pows); p_cap = power_summary(cap_pows)
        row |= dict(validationTrials=trials, maxErrorCount=e_max[0], maxErrorRate=e_max[0]/trials,
                    maxErrorMcUpper=cp_upper(e_max[0], trials), maxErrorEndpoint=e_max[1],
                    maxErrorBinding=e_max[2], errorsPass=bool(e_max[0] <= kv), power=p_main,
                    powerPass=all(v['pass'] for v in p_main.values()) and len(p_main) == 3,
                    capPower=p_cap, capPowerPass=all(v['pass'] for v in p_cap.values()) and len(p_cap) == 3)
        row['gate'] = 'PASS' if row['errorsPass'] and row['powerPass'] else 'FAIL'
        table.append(row)
    return dict(schema=SCHEMA, phase='qualification-table', calibrationMaxErrorCount=kc,
                validationMaxErrorCount=kv, validationMinPowerCount=kp, table=table,
                allPairCountsPass=all(r['gate'] == 'PASS' for r in table))


def reproduction_summary(rep):
    """Registered planning model (all slots discordant) at 2.4 plus the ordinary t cutoff."""
    rows = []
    for r in rep['results']:
        s = r['setting']; n_trials = r['trials']
        for i, n in enumerate(r['pairCounts']):
            rows.append(dict(effect=s['effect'], shape=s['shape'], spread=s['spread'], pairs=n, trials=n_trials,
                             lowerAboveZero=r['counts']['L0'][i][0]/n_trials,
                             upperBelow005=r['counts']['U05'][i][0]/n_trials,
                             upperBelow008=r['counts']['U08'][i][0]/n_trials,
                             tCutoffLowerAboveZero=r['tCutoffL0'][i]/n_trials))
    return rows


def fallback_summary(fb):
    trials = fb['results'][0]['trials']; out = []
    for i, entry in enumerate(fb['results'][0]['fallback']):
        n = entry['pairs']; per = [r['fallback'][i] | dict(setting=r['setting']) for r in fb['results']]
        worst = max(per, key=lambda x: max(x['lowerAboveTruth'], x['upperBelowTruth']))
        count = max(worst['lowerAboveTruth'], worst['upperBelowTruth'])
        def low(key, mu, envelopes=('none', 'observed')):
            sel = [x for x in per if round(x['setting']['effect'], 6) == mu and x['setting']['envelope'] in envelopes]
            return min(x[key] for x in sel)/trials if sel else None
        out.append(dict(pairs=n, slots=n*256, halfWidth=entry['halfWidth'], trials=trials, settings=len(per),
                        maxSideErrorRate=count/trials, maxSideErrorMcUpper=cp_upper(count, trials),
                        maxSideErrorBinding=worst['setting'], errorsPass=cp_upper(count, trials) <= .025,
                        minPowerAt008=low('lowerAboveZero', .08), minPowerAt010=low('lowerAboveZero', .1),
                        minRuleOut008AtZero=low('upperBelow008', 0.)))
    return out


# ---------- exposed data ------------------------------------------------------------

def load_screen(root):
    """Non-smoke games of one exposed paired screen: B0 rows and candidate rows by slot key."""
    b0, cand = {}, {}
    for path in sorted(Path(root).glob('runs/*/worker-*/games.jsonl')):
        if path.parts[-3].startswith('smoke'):
            continue
        for line in path.read_text().splitlines():
            g = json.loads(line); s = g['slot']; home = s['home']
            key = (s['slot'], s['family'], tuple(sorted(s['families'].items())), tuple(g['seed']))
            if g['status'] == 'completed' and not g.get('censored') and not g.get('errors'):
                score = 'T' if g['winner'] is None else 'W' if g['winner'] == home else 'L'
            else:
                score = 'M'
            row = dict(score=score, status=g['status'], censored=bool(g.get('censored')), home=home,
                       p1=s['families']['p1'], p2=s['families']['p2'])
            if s['arm'] == 'B0':
                if key in b0:raise ValueError(f'Duplicate B0 slot {key}')
                b0[key] = row
            else:
                arm = s['models'][home]
                if key in cand.setdefault(arm, {}):raise ValueError(f'Duplicate slot {arm} {key}')
                cand[arm][key] = row
    return b0, cand


def gh(nodes=80):
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    return x, w/w.sum()


def fit_matchups(b0_rows):
    """Seat shift h and matchup SD tau from B0 (e34 vs e34) games by the method of moments.

    For an unordered roster pair {A, B}, A wins as p1 with q1 = expit(m+h) and as p2 with
    q2 = expit(m-h). Independent games in the two orientations give an unbiased estimate of
    E[q1 q2]; the seat rate pins h and that cross-seat moment pins tau.
    """
    done = [r for r in b0_rows if r['score'] != 'M']
    if any(r['score'] == 'T' for r in done):
        raise ValueError('Tie-aware matchup fit not implemented; exposed B0 ties must be zero')
    p1_wins = [(r['score'] == 'W') == (r['home'] == 'p1') for r in done]
    a = float(np.mean(p1_wins))  # P(server seat p1 wins)
    orient = {}
    for r, w in zip(done, p1_wins):
        first, second = sorted((r['p1'], r['p2']))
        orient.setdefault((first, second), ([], []))[0 if r['p1'] == first else 1].append(w == (r['p1'] == first))
    both = [(np.mean(x), np.mean(y)) for x, y in orient.values() if x and y]
    cross = float(np.mean([x*y for x, y in both]))
    x, w = gh()
    def seat_for(tau):
        lo, hi = -5., 5.
        for _ in range(100):
            mid = (lo+hi)/2
            if np.dot(w, expit(tau*x+mid)) < a:lo = mid
            else:hi = mid
        return (lo+hi)/2
    def moment(tau):
        h = seat_for(tau)
        return float(np.dot(w, expit(tau*x+h)*expit(tau*x-h)))
    if moment(0.) >= cross:
        tau = 0.
    else:
        lo, hi = 0., 10.
        for _ in range(100):
            mid = (lo+hi)/2
            if moment(mid) < cross:lo = mid
            else:hi = mid
        tau = (lo+hi)/2
    return dict(gamesB0=len(done), p1WinRate=a, rosterPairsBothSeats=len(both), crossSeatMoment=cross,
                tau=float(tau), seat=float(seat_for(tau)), tauAtBound=tau >= 10-1e-6)


def discordance(model, rho, d, tie):
    x, w = gh()
    p0, p1 = cell_probabilities(model['tau']*x, model['seat'], np.full(len(x), d), tie)
    law = joint_law(p0, p1, rho, tie, [0]*3, [0]*3)
    same = law[..., [0, 5, 10]].sum(-1)  # WW, TT, LL
    return float(np.dot(w, (1-same).mean(-1)))


def profile(roots, receipts):
    screens, all_b0, groups = {}, [], {}
    for root in roots:
        b0, cand = load_screen(root); name = Path(root).name
        all_b0 += list(b0.values())
        for arm, rows in cand.items():
            if set(rows) - set(b0):raise ValueError(f'{name}/{arm}: candidate slot without B0')
            pairs = [(b0[k]['score'], rows[k]['score']) for k in sorted(rows)]
            table = {f'{a}{b}': sum(p == (a, b) for p in pairs) for a in OUTCOMES for b in OUTCOMES}
            complete = [(a, b) for a, b in pairs if 'M' not in (a, b)]
            val = {'W': 1., 'T': .5, 'L': 0.}
            groups[f'{name}/{arm}'] = dict(pairs=len(pairs), complete=len(complete), joint=table,
                discordant=sum(a != b for a, b in complete), meanDifference=float(np.mean([val[b]-val[a] for a, b in complete])))
        games = list(b0.values())+[r for rows in cand.values() for r in rows.values()]
        screens[name] = dict(games=len(games), missing=sum(r['score'] == 'M' for r in games),
                             censored=sum(r['censored'] for r in games), ties=sum(r['score'] == 'T' for r in games))
    model = fit_matchups(all_b0)
    games = sum(s['games'] for s in screens.values()); ties = sum(s['ties'] for s in screens.values())
    tie_upper = cp_upper(ties, games)
    for g in groups.values():
        d_obs = g['discordant']/g['complete']; dd = g['meanDifference']
        lo, hi = discordance(model, 1., dd, 0.), discordance(model, 0., dd, 0.)
        g |= dict(discordanceRate=d_obs, sharedDiscordance=lo, independentDiscordance=hi,
                  rho=float(min(1., max(0., (hi-d_obs)/(hi-lo)))))
    fails = failure_tally(receipts)
    return dict(schema=SCHEMA, phase='exposed-profile', screens=screens, groups=groups, matchups=model,
                ties=dict(observed=ties, games=games, rate=ties/games, mcUpper95=tie_upper), failures=fails)


def failure_tally(paths):
    """Started/failed/censored games from native receipts (throughput blocks and closures)."""
    rows = {}
    for path in sorted(paths):
        try:
            r = json.loads(Path(path).read_bytes())
        except (OSError, ValueError):
            continue
        t = r.get('throughput') if isinstance(r, dict) else None
        if isinstance(t, dict) and 'startedGames' in t:
            add = (t['startedGames'], t.get('failed', 0), t.get('censored', 0))
        elif isinstance(r, dict) and 'startedGames' in r and 'censoredUnknown' in r:
            add = (r['startedGames'], r['startedGames']-r['terminalRecords']-r['censoredUnknown'], r['censoredUnknown'])
        else:
            continue
        group = rows.setdefault(str(Path(path).parent), [0, 0, 0, 0])
        group[0] += 1; group[1] += add[0]; group[2] += add[1]; group[3] += add[2]
    started = sum(v[1] for v in rows.values()); bad = sum(v[2]+v[3] for v in rows.values())
    return dict(receipts=sum(v[0] for v in rows.values()), started=started, failed=sum(v[2] for v in rows.values()),
                censored=sum(v[3] for v in rows.values()), rate=bad/started if started else None,
                mcUpper95=cp_upper(bad, started) if started else None,
                groups={k: dict(receipts=v[0], started=v[1], failed=v[2], censored=v[3]) for k, v in rows.items()})


def write(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, indent=1, allow_nan=False); stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('profile'); p.add_argument('--screen', action='append', required=True)
    p.add_argument('--receipts', nargs='*', default=[]); p.add_argument('--out', required=True)
    s = sub.add_parser('simulate'); s.add_argument('--job', type=Path, required=True); s.add_argument('--out', required=True)
    q = sub.add_parser('qualify'); q.add_argument('--job', type=Path, required=True)
    q.add_argument('--calibration', type=Path, required=True); q.add_argument('--validation', type=Path, required=True)
    q.add_argument('--reproduction', type=Path); q.add_argument('--fallback', type=Path)
    q.add_argument('--out', required=True)
    args = parser.parse_args()
    if args.command == 'profile':
        write(args.out, profile(args.screen, args.receipts))
    elif args.command == 'simulate':
        raw = args.job.read_bytes(); report = simulate(json.loads(raw))
        report['jobSha256'] = hashlib.sha256(raw).hexdigest(); write(args.out, report)
    else:
        paths = [args.job, args.calibration, args.validation]+[x for x in (args.reproduction, args.fallback) if x]
        raws = {p: p.read_bytes() for p in paths}
        job, cal, val = (json.loads(raws[p]) for p in paths[:3])
        report = qualify(cal, val, job)
        if args.reproduction:report['reproduction'] = reproduction_summary(json.loads(raws[args.reproduction]))
        if args.fallback:
            report['fallback'] = fallback_summary(json.loads(raws[args.fallback]))
            report['fallbackPass'] = all(r['errorsPass'] for r in report['fallback'])
        report['inputs'] = {str(p): hashlib.sha256(r).hexdigest() for p, r in raws.items()}
        write(args.out, report)


if __name__ == '__main__':
    main()
