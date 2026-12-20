"""Exact static scoring and adaptive-value bounds for additive comparisons."""

from fractions import Fraction as Q
from itertools import combinations
from math import factorial, prod


def _uniform_sum_cdf(widths, x):
    """CDF of a sum of uniforms on symmetric intervals, with positive widths."""
    diameters = [2*w for w in widths]
    shifted = x + sum(widths)
    if shifted <= 0:
        return Q(0)
    if shifted >= sum(diameters):
        return Q(1)
    n = len(diameters)
    total = sum((-1)**i * max(Q(0), shifted - sum(part)) ** n
                for i in range(n + 1) for part in combinations(diameters, i))
    return total / (factorial(n) * prod(diameters))


def optimal_factor_set(widths, budget, *, first=None):
    """Select weights for a fixed budget, optionally requiring a first action."""
    if budget < 0 or any(width < 0 for width in widths):
        raise ValueError("Widths and budget must be nonnegative")
    if first is not None and (budget == 0 or not 0 <= first < len(widths)):
        raise ValueError("Invalid mandatory first action")
    remaining = sorted((i for i in range(len(widths)) if i != first), key=lambda i: (-widths[i], i))
    return tuple(remaining[:budget]) if first is None else (first, *remaining[:budget-1])


def uniform_factor_score(widths, residual, selection, margin):
    """Probability of a strict interval certificate under a specified factor set."""
    widths = tuple(map(Q, widths))
    lower, upper = map(Q, residual)
    actual = tuple(widths[i] for i in selection if widths[i] > 0)
    unseen = sum(widths) - sum(actual)
    lower_cut = -margin - upper - unseen
    upper_cut = margin - lower + unseen
    if not actual:
        return Q(lower_cut > 0 or upper_cut < 0)
    if lower_cut >= upper_cut:
        return Q(1)
    return _uniform_sum_cdf(actual, lower_cut) + Q(1) - _uniform_sum_cdf(actual, upper_cut)


def near_additive_bounds(widths, residual, delta, budget, margin, *, first=None):
    """Bound the best score under uniformly bounded deviations from the affine gap."""
    selection = optimal_factor_set(widths, budget, first=first)
    lo = uniform_factor_score(widths, residual, selection, margin+delta)
    hi = uniform_factor_score(widths, residual, selection, margin-delta)
    return lo, hi


def nominal_gap(coefficients, factor_boxes):
    """Build an affine nominal gap and a uniform error bound from feasible vertex differences."""
    if not coefficients:
        raise ValueError("An affine surrogate needs at least one composition vertex pair")
    centers = tuple(sum(values) / Q(len(coefficients)) for values in zip(*coefficients, strict=True))
    lows, highs = [], []
    for row in coefficients:
        errors = tuple(value-center for value, center in zip(row, centers, strict=True))
        lows.append(sum(min(e*a, e*b) for e, (a,b) in zip(errors, factor_boxes, strict=True)))
        highs.append(sum(max(e*a, e*b) for e, (a,b) in zip(errors, factor_boxes, strict=True)))
    offset = (min(lows) + max(highs))/2
    delta = (max(highs) - min(lows))/2
    center_gap = offset + sum(center*(a+b)/2 for center, (a,b) in zip(centers, factor_boxes, strict=True))
    widths = tuple(abs(center)*(b-a)/2 for center, (a,b) in zip(centers, factor_boxes, strict=True))
    return widths, (center_gap, center_gap), delta
