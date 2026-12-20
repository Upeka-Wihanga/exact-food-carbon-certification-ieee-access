"""Replay the finite and continuous counterexamples to adaptive dominance pruning."""

from fractions import Fraction as Q
from functools import cache
from itertools import combinations, product
from random import Random

from scipy.integrate import quad


WIDTHS = (1, 4, 2)
REPLIES = ((-1, 0), (-4, 4), (-2, 2))
RESIDUAL = Q(-11, 4)
STEP = Q(1, 32)
FLOOR = Q(1, 100)


def certificate_sign(first, x, second, y):
    width = WIDTHS[3 - first - second]
    center = RESIDUAL + x + y
    return 1 if center > width else -1 if center < -width else 0


def finite_probabilities():
    fixed = {}
    for i, j in combinations(range(3), 2):
        signs = [certificate_sign(i, x, j, y) for x, y in product(REPLIES[i], REPLIES[j])]
        fixed[i, j] = Q(sum(bool(sign) for sign in signs), 4)

    forced = []
    for i, first_replies in enumerate(REPLIES):
        choices = []
        for x in first_replies:
            available = ([certificate_sign(i, x, j, y) for y in REPLIES[j]]
                         for j in range(3) if i != j)
            choices.extend(max(available, key=lambda signs: sum(map(bool, signs))))
        forced.append(Q(sum(map(bool, choices)), 4))
        if i == 2:
            assert set(choices) == {-1, 1}
    return fixed, tuple(forced)


def heterogeneous_chain_controls():
    """Compare order against exact enumeration over independently drawn finite laws."""
    rng = Random(20261216)
    cases = 0
    scores = 0
    for _ in range(48):
        widths = tuple(sorted(rng.sample(range(1, 11), rng.randint(3, 5))))
        laws = [tuple(sorted(rng.choices(range(-widths[0], widths[0]+1), k=3)))]
        for small, large in zip(widths, widths[1:]):
            increment = large - small
            laws.append(tuple(sorted(x + rng.randint(-increment, increment) for x in laws[-1])))
        valid = all(max(abs(x-y) for x, y in zip(laws[i], laws[j])) <= widths[j]-widths[i]
                    for i, j in combinations(range(len(widths)), 2))
        assert valid
        normalized = {tuple(Q(x, width) for x in law) for width, law in zip(widths, laws, strict=True)}
        if len(normalized) == 1:
            continue
        cases += 1
        remaining = tuple(range(len(widths)))
        center = rng.randint(-sum(widths), sum(widths))
        half_interval = rng.randint(0, 3)
        margin = rng.randint(0, 2)

        def certifies(unseen, observed):
            radius = half_interval + sum(widths[j] for j in unseen)
            return abs(center + observed) > radius + margin

        @cache
        def adaptive(indices, observed, budget):
            if budget == 0:
                return int(certifies(indices, observed))
            return max(first_value(indices, observed, budget, i) for i in indices)

        def first_value(indices, observed, budget, i):
            tail = tuple(j for j in indices if j != i)
            return Q(sum(adaptive(tail, observed + x, budget-1) for x in laws[i]), 3)

        def static(sequence):
            unseen = tuple(j for j in remaining if j not in sequence)
            wins = sum(certifies(unseen, sum(reply)) for reply in product(*(laws[j] for j in sequence)))
            return Q(wins, 3 ** len(sequence))

        for k in range(len(widths)+1):
            order = remaining[::-1]
            assert static(order[:k]) == adaptive(remaining, 0, k)
            scores += 1
            if k:
                for first in remaining:
                    tail = tuple(j for j in order if j != first)
                    assert static((first, *tail[:k-1])) == first_value(remaining, 0, k, first)
                    scores += 1
    return cases, scores


def bands(i, floor):
    width = WIDTHS[i]
    length = width * STEP
    inner = tuple((Q(x) - length, Q(x)) if x == width else (Q(x), Q(x) + length)
                  for x in REPLIES[i])
    return tuple((a, b, (1 - floor) / 2) for a, b in inner) + ((Q(-width), Q(width), floor),)


def cdf(law, x):
    return sum(weight * min(1, max(0, (x - left) / (right - left))) for left, right, weight in law)


def branches(laws, first, second, x):
    width = WIDTHS[3 - first - second]
    center = RESIDUAL + x
    return cdf(laws[second], -center - width) + 1 - cdf(laws[second], -center + width)


def partition(laws, first, seconds):
    points = {x for left, right, _ in laws[first] for x in (left, right)}
    for second in seconds:
        width = WIDTHS[3 - first - second]
        points.update(-RESIDUAL + shift - y
                      for left, right, _ in laws[second] for y in (left, right)
                      for shift in (-width, width))
    width = WIDTHS[first]
    return sorted(point for point in points if -width <= point <= width)


def density(law, x):
    return sum(weight / (right - left) for left, right, weight in law if left <= x < right)


def rational_score(laws, first, seconds):
    score = Q(0)
    pts = partition(laws, first, seconds)
    for left, right in zip(pts, pts[1:]):
        scale = density(laws[first], (left + right) / 2)
        cuts = [left, right]
        if len(seconds) == 2:
            a, b = seconds
            before = branches(laws, first, a, left) - branches(laws, first, b, left)
            after = branches(laws, first, a, right) - branches(laws, first, b, right)
            if before * after < 0:
                cuts.insert(1, left + (right - left) * before / (before - after))
        for lo, hi in zip(cuts, cuts[1:]):
            y_lo = max(branches(laws, first, j, lo) for j in seconds)
            y_hi = max(branches(laws, first, j, hi) for j in seconds)
            score += scale * (hi - lo) * (y_lo + y_hi) / 2
    return score


def numerical_score(laws, i, allowed):
    laws_float = tuple(tuple(tuple(map(float, band)) for band in law) for law in laws)

    def integrand(x):
        scores = []
        for j in allowed:
            width = WIDTHS[3-i-j]
            lo, hi = -float(RESIDUAL) - x - width, -float(RESIDUAL) - x + width
            middle_mass = sum(weight * max(0., min(hi, right) - max(lo, left)) / (right - left)
                              for left, right, weight in laws_float[j])
            scores.append(1 - middle_mass)
        scale = sum(mass / (b - a) for a, b, mass in laws_float[i] if a <= x < b)
        return scale * max(scores)

    points = list(map(float, partition(laws, i, allowed)))
    value, error = quad(integrand, points[0], points[-1], points=points[1:-1],
                        epsabs=1e-11, epsrel=1e-11)
    assert error < 1e-9
    return value


def continuous_scores(floor):
    laws = tuple(bands(i, floor) for i in range(3))
    assert tuple((a / WIDTHS[1], b / WIDTHS[1], m) for a, b, m in laws[1]) == tuple(
        (a / WIDTHS[2], b / WIDTHS[2], m) for a, b, m in laws[2])

    def checked_score(i, candidates):
        exact = rational_score(laws, i, candidates)
        assert abs(float(exact) - numerical_score(laws, i, candidates)) < 1e-10
        return exact

    fixed = {(i, j): checked_score(i, (j,)) for i, j in combinations(range(3), 2)}
    forced = tuple(checked_score(i, tuple(j for j in range(3) if i != j)) for i in range(3))
    return fixed, forced


if __name__ == "__main__":
    cases, scores = heterogeneous_chain_controls()
    print(f"Heterogeneous ordered controls matched {scores} exact values over {cases} generated cases.")
    finite = finite_probabilities()
    assert finite == ({(0, 1): Q(1, 2), (0, 2): Q(1, 2), (1, 2): Q(3, 4)}, (Q(1, 2), Q(3, 4), Q(1)))
    assert continuous_scores(Q(0)) == finite
    fixed, forced = continuous_scores(FLOOR)
    bound = Q(1, 4) - 2 * (1 - (1 - FLOOR) ** 3)
    loss = forced[2] - max(forced[:2])
    assert loss >= bound == Q(95299, 500000)
    print("Finite and uncontaminated continuous forced-first scores:", *map(str, finite[1]))
    print("Full-support forced-first scores:", *map(str, forced))
    print("Full-support best fixed certificate probability:", max(fixed.values()))
    print("Full-support loss from first-stage pruning:", loss, f"({100 * float(loss):.6f} pp)")
    print("Analytical lower bound on loss:", bound, f"({100 * float(bound):.4f} pp)")
