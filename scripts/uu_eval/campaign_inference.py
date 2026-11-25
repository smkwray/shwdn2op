"""Certification attempt-1 inference, as the attempt registration (a private input) specifies.

Primary: each slot scores B1-B0 on terminal win/tie/loss = 1/1/2/0. Slot
differences are averaged within a family pair, then pair means are averaged.
The between-pair standard error and a prequalified critical value c >= 2.4 give
L = mean - c*SE and U = mean + c*SE. A failed or censored arm stays missing and
keeps its feasible range [0, 1] beside the partner's known score: L uses the
pessimistic pair means (missing B1 = 0, missing B0 = 1), U the optimistic ones.
Decisions are exact rational comparisons; floats are reported only.

Fallback: a fixed panel of pairs with equal independent slots and the two-sided
Hoeffding interval over the pooled bounded slot differences, conditional on
exactly those teams.

"""
from fractions import Fraction
import math

SCORES = (Fraction(0), Fraction(1, 2), Fraction(1))
MIN_CRITICAL = Fraction(12, 5)
SLOTS_PER_PAIR = 64
FALLBACK_SLOTS = 256
FALLBACK_MAX_PAIRS = 32
CERTIFY, REPORT = Fraction(0), Fraction(1, 20)
NEGATIVE, PLANNING = Fraction(1, 20), Fraction(2, 25)


def _slot(value):
    if value is None:
        return None
    if type(value) is not Fraction or value not in SCORES:
        raise ValueError('Arm scores must be exact Fraction 0, 1/2 or 1, or None when missing')
    return value


def pair_ranges(slots, size):
    """Pessimistic and optimistic pair means plus missing counts for one pair."""
    if not isinstance(slots, (list, tuple)) or len(slots) != size:
        raise ValueError(f'Every pair needs exactly {size} planned slots')
    pess = opt = Fraction(0); missing = [0, 0]
    for slot in slots:
        if not isinstance(slot, (list, tuple)) or len(slot) != 2:
            raise ValueError('Each slot is (B0, B1)')
        b0, b1 = map(_slot, slot)
        missing[0] += b0 is None; missing[1] += b1 is None
        pess += (0 if b1 is None else b1)-(1 if b0 is None else b0)
        opt += (1 if b1 is None else b1)-(0 if b0 is None else b0)
    return pess/size, opt/size, missing


def _moments(values):
    n = len(values); mean = sum(values, Fraction(0))/n
    return n, mean, sum(((v-mean)**2 for v in values), Fraction(0))/(n-1)


def above(n, mean, var, critical, bound):
    """Exactly: mean - critical*sqrt(var/n) > bound."""
    d = mean-bound
    return d > 0 and d*d*n > critical*critical*var


def below(n, mean, var, critical, bound):
    """Exactly: mean + critical*sqrt(var/n) < bound."""
    d = bound-mean
    return d > 0 and d*d*n > critical*critical*var


def bounds(pairs, critical, slots_per_pair=SLOTS_PER_PAIR):
    """Registered population bounds. pairs: {pair key: [(B0, B1), ...]}."""
    if (not isinstance(pairs, dict) or len(pairs) < 2
            or any(not isinstance(k, str) or not k for k in pairs)
            or type(critical) is not Fraction or critical < MIN_CRITICAL):
        raise ValueError('At least two keyed pairs and an exact critical value >= 12/5 are required')
    keys = sorted(pairs); ranges = [pair_ranges(pairs[k], slots_per_pair) for k in keys]
    n, mp, vp = _moments([r[0] for r in ranges])
    _, mo, vo = _moments([r[1] for r in ranges])
    lower = float(mp)-float(critical)*math.sqrt(float(vp)/n)
    upper = float(mo)+float(critical)*math.sqrt(float(vo)/n)
    certify = above(n, mp, vp, critical, CERTIFY)
    rule_out_005 = below(n, mo, vo, critical, NEGATIVE)
    rule_out_008 = below(n, mo, vo, critical, PLANNING)
    verdict = ('L>0' if certify else 'U<0.05' if rule_out_005
               else 'U<0.08' if rule_out_008 else 'UNRESOLVED')
    return dict(method='registered attempt-1 pair-mean bounds; exact decisions', pairs=n,
                slotsPerPair=slots_per_pair, critical=str(critical),
                missingB0=sum(r[2][0] for r in ranges), missingB1=sum(r[2][1] for r in ranges),
                pessimisticMean=str(mp), optimisticMean=str(mo), lower=lower, upper=upper,
                certify=certify, lowerAboveReport=above(n, mp, vp, critical, REPORT),
                upperBelowNegative=rule_out_005, upperBelowPlanning=rule_out_008, verdict=verdict)


def hoeffding_half_width(slots, alpha=Fraction(1, 20)):
    """Two-sided Hoeffding half-width for the mean of independent slot differences in [-1, 1]."""
    return 2*math.sqrt(math.log(2/float(alpha))/(2*slots))


def fallback(pairs, alpha=Fraction(1, 20), slots_per_pair=FALLBACK_SLOTS):
    """Fixed-panel fallback: up to 32 pairs x 256 independent slots, two-sided Hoeffding."""
    if (not isinstance(pairs, dict) or not 1 <= len(pairs) <= FALLBACK_MAX_PAIRS
            or any(not isinstance(k, str) or not k for k in pairs)
            or type(alpha) is not Fraction or not 0 < alpha < 1):
        raise ValueError('One to 32 keyed pairs and an exact alpha are required')
    ranges = [pair_ranges(pairs[k], slots_per_pair) for k in sorted(pairs)]
    slots = slots_per_pair*len(ranges)
    mp = sum((r[0] for r in ranges), Fraction(0))/len(ranges)
    mo = sum((r[1] for r in ranges), Fraction(0))/len(ranges)
    w = hoeffding_half_width(slots, alpha)
    # Hoeffding's width is irrational; refuse a decision closer than float resolution.
    def side(d):
        if abs(d-w) < 1e-12:
            raise ArithmeticError('Fallback bound within float resolution of a boundary')
        return d > w
    return dict(method='fixed-panel two-sided Hoeffding, conditional on these pairs', pairs=len(ranges),
                slots=slots, alpha=str(alpha), halfWidth=w, pessimisticMean=str(mp), optimisticMean=str(mo),
                lower=float(mp)-w, upper=float(mo)+w,
                lowerAboveZero=side(float(mp)), upperBelowNegative=side(float(NEGATIVE-mo)),
                missingB0=sum(r[2][0] for r in ranges), missingB1=sum(r[2][1] for r in ranges))
