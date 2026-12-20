"""Exact witness of a quadratic continuation switch in a food comparison.

Run with --crosscheck to also use the existing two-query reference.
"""

from argparse import ArgumentParser
from fractions import Fraction as Q
from itertools import combinations
from math import isqrt, sqrt


ZERO = Q(0), Q(0), Q(0)
ONE = Q(0), Q(0), Q(1)
Y = Q(3), Q(5)
Z = Q(4), Q(14)
SHARES = Q(1, 2), Q(7, 8)
WINDOW = Q(99, 20), Q(497, 100)


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def scale(a, weight):
    return tuple(weight * x for x in a)


def subtract(a, b):
    return add(a, scale(b, -1))


def value(line, point):
    a, b, c = line
    return a * point[0] + b * point[1] + c


def clip(polygon, line):
    """Clip a convex polygon to the nonnegative side of one line."""
    output = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        u, v = value(line, a), value(line, b)
        if u >= 0:
            output.append(a)
        if u * v < 0:
            output.append(tuple((u * y - v * x) / (u - v) for x, y in zip(a, b, strict=True)))
    return output


def split(polygon, line):
    signed = [value(line, point) for point in polygon]
    if min(signed) < 0 < max(signed):
        return [clip(polygon, line), clip(polygon, scale(line, -1))]
    return [polygon]


def centroid(polygon):
    return tuple(sum(axis) / len(polygon) for axis in zip(*polygon, strict=True))


def factor_cells(second_box, last_box, shares, window=WINDOW):
    """Partition first and second reveals into affine final-action cells."""
    bounds = tuple(
        (1 / ((1 - t) * (last_box[1] - last_box[0])),
         -t / ((1 - t) * (last_box[1] - last_box[0])),
         -last_box[0] / (last_box[1] - last_box[0]))
        for t in shares
    )
    left, right = window
    lo, hi = second_box
    pieces = [[(left, lo), (right, lo), (right, hi), (left, hi)]]
    for a, b in combinations((*bounds, ZERO, ONE), 2):
        pieces = [child for polygon in pieces for child in split(polygon, subtract(a, b))]
    cells = []
    for polygon in pieces:
        point = centroid(polygon)
        ordered = sorted(bounds, key=lambda line: value(line, point))

        def clamp(line):
            observed = value(line, point)
            return ZERO if observed <= 0 else ONE if observed >= 1 else line

        reveal_factor = add(clamp(ordered[0]), subtract(ONE, clamp(ordered[-1])))
        reveal_share = scale(ONE, Q(sum(not 0 <= value(a, point) <= 1 for a in bounds), len(shares)))
        delta = subtract(reveal_factor, reveal_share)
        for child in split(polygon, delta):
            winner = reveal_factor if value(delta, centroid(child)) >= 0 else reveal_share
            cells.append((child, winner))
    return cells


def evaluate_cells(x, cells, second_box):
    total = Q(0)
    for polygon, line in cells:
        ys = []
        for (a, u), (b, v) in zip(polygon, polygon[1:] + polygon[:1], strict=True):
            if min(a, b) < x < max(a, b):
                ys.append(u + (x - a) * (v - u) / (b - a))
        if ys:
            lo, hi = min(ys), max(ys)
            total += (hi - lo) * value(line, (x, (lo + hi) / 2))
    return total / (second_box[1] - second_box[0])


def interpolate(x0, x1, x2, u, v, w):
    slope_left, slope_right = (v-u) / (x1-x0), (w-v) / (x2-x1)
    a = (slope_right - slope_left) / (x2 - x0)
    b = slope_left - a * (x0 + x1)
    return a, b, u - a*x0*x0 - b*x0


def share_second(x):
    def after_factor(lo, hi, remaining_lo, remaining_hi):
        width = hi - lo
        return (max(Q(0), min(Q(1), (x - remaining_hi - lo) / width)) +
                max(Q(0), min(Q(1), (hi + remaining_lo - x) / width)))

    total = Q(0)
    for t in SHARES:
        yl, yh = t*Y[0], t*Y[1]
        zl, zh = (1-t)*Z[0], (1-t)*Z[1]
        total += max(after_factor(yl, yh, zl, zh), after_factor(zl, zh, yl, yh))
    return total / len(SHARES)


def polynomial(x, coefficients):
    a, b, c = coefficients
    return (a*x+b)*x+c


def exact_score(y, z):
    """Integrate both winning pieces in Q[sqrt(3066)]."""
    def primitive(coefficients, point):
        value = Q(0), Q(0)
        real, radical = point
        a, b, c = coefficients
        for coefficient in (a / 3, b / 2, c, Q(0)):
            p, q = value
            value = (p*real + 3066*q*radical + coefficient, p*radical + q*real)
        return value

    lo, hi = WINDOW
    left, switch, right = (lo, Q(0)), (Q(966, 206), Q(1, 206)), (hi, Q(0))
    parts = primitive(y, switch), primitive(y, left), primitive(z, right), primitive(z, switch)
    return tuple((a-b+c-d)/(hi-lo) for a, b, c, d in zip(*parts, strict=True))


def crosscheck_reference(y, z):
    from pathlib import Path
    import sys

    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / folder) for folder in ("src", "scripts/stage26")]
    from food_carbon_cert.disclosure import ShareInterval
    from food_carbon_cert.stage26 import FoodSide, Stage26FoodState, Stage26PairState, available_actions
    from food_carbon_cert.uncertainty import FactorInterval
    from two_query_reference import Reference

    for x in map(Q, ("4.95", "4.955", "4.9581", "4.959", "4.97")):
        revealed = FactorInterval(float(x), float(x))
        state = Stage26PairState(
            Stage26FoodState("A", ("Y", "Z"), 1, ShareInterval(0.5, 0.875)),
            Stage26FoodState("B", ("X",), 1, ShareInterval(1, 1)),
            {"X": revealed, "Y": FactorInterval(3, 5), "Z": FactorInterval(4, 14)}, frozenset({"X"}), 2,
        )
        actions = tuple(available_actions(state))
        atoms = {FoodSide.A: tuple((float(t), 0.5) for t in SHARES)}
        reference = Reference(state, actions, atoms, margin=0)
        scores = {action.action_id: reference.score(action)["reference"] for action in actions}
        expected = polynomial(x, y), polynomial(x, z), share_second(x)
        keys = "factor:Y", "factor:Z", "share:A:1"
        assert all(abs(scores[key]-float(s)) < 1e-11 for key, s in zip(keys, expected, strict=True))
        print(f"Reference x={float(x):.4f}: {max(scores, key=scores.get)}")


def main(crosscheck):
    y_cells = factor_cells(Y, Z, SHARES)
    z_cells = factor_cells(Z, Y, tuple(1-t for t in SHARES))
    a, b = WINDOW
    mandatory_knots = sorted({x for region, _ in y_cells + z_cells
                              for x, _ in region if a < x < b})
    print("Projected interior knots:", [str(x) for x in mandatory_knots])
    for left, right in zip([a]+mandatory_knots, mandatory_knots+[b], strict=True):
        samples = [left + (right-left)*i/4 for i in (1, 2, 3)]
        y = interpolate(*samples, *(evaluate_cells(x, y_cells, Y) for x in samples))
        z = interpolate(*samples, *(evaluate_cells(x, z_cells, Z) for x in samples))
        gap = subtract(y, z)
        if polynomial(left, gap) * polynomial(right, gap) >= 0:
            continue
        assert gap[0] != 0
        discriminant = gap[1]**2 - 4*gap[0]*gap[2]
        assert discriminant > 0
        assert (isqrt(discriminant.numerator)**2 != discriminant.numerator or
                isqrt(discriminant.denominator)**2 != discriminant.denominator)
        root, = [x for sign in (-1, 1) if left < (x := (
            float(-gap[1]) + sign*sqrt(float(discriminant))) / (2*float(gap[0]))) < right]
        # Establish dominance over share and stop on the whole switch bracket.
        assert Q(39, 8) < left < right < Q(5)
        for polynomial_coefficients in (y, z):
            delta = subtract(polynomial_coefficients, (Q(0), Q(2, 7), Q(-17, 20)))
            minimum_checks = [polynomial(left, delta), polynomial(right, delta)]
            if delta[0] > 0 and left < (vertex := -delta[1]/(2*delta[0])) < right:
                minimum_checks.append(polynomial(vertex, delta))
            assert min(minimum_checks) > 0
        assert all(share_second(x) == 2*x/7-Q(17, 20) for x in samples)
        assert y == (-Q(15, 98), Q(13, 10), -Q(21, 10))
        assert z == (Q(2, 35), -Q(47, 70), Q(351, 140))
        real, radical = exact_score(y, z)
        assert (real, radical) == (Q(139351013621, 311904600000), Q(365, 148526))
        print("Switch bracket:", left, right)
        print("Y score (quadratic, linear, constant):", *(str(x) for x in y))
        print("Z score (quadratic, linear, constant):", *(str(x) for x in z))
        print("Y minus Z:", *(str(x) for x in gap))
        print("Endpoint gaps:", polynomial(left,gap), polynomial(right,gap))
        print("Irrational switch:", root)
        print(f"X-first score: {real} + ({radical}) sqrt(3066)")
        if crosscheck:
            crosscheck_reference(y, z)
        return
    raise AssertionError("Expected a quadratic switch")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--crosscheck", action="store_true")
    main(parser.parse_args().crosscheck)
