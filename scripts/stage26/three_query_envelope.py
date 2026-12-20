"""Three-query acquisition scores with rational geometry and algebraic root bounds."""

from fractions import Fraction as Q
from functools import cache
from itertools import combinations, product

from three_query_cells import (
    BOX, ZERO, add_partition, compose_options, integrate_best, integrate_second, terminal_value,
)


def rational(value):
    return Q(str(value))


def rank_vertices(keys, rank, band):
    """Extreme ordered compositions on the selected-rank slab."""
    count = len(keys)
    extreme = [tuple(Q(i < j, j) for i in range(count)) for j in range(1, count + 1)]
    vertices = {p for p in extreme if band[0] <= p[rank] <= band[1]}
    for left, right in combinations(extreme, 2):
        a, b = left[rank], right[rank]
        for endpoint in set(band):
            if min(a, b) < endpoint < max(a, b):
                w = (endpoint-a) / (b-a)
                vertices.add(tuple((1-w)*p + w*q for p, q in zip(left, right, strict=True)))
    if not vertices:
        raise ValueError("The declared rational share slab is empty")
    return sorted(vertices)


class ThreeQueryScorer:
    """Score actions for the model with independent discrete share laws and uniform factors."""

    def __init__(self, state, *, margin="1e-12", atoms=None):
        self.foods = state["food_a"], state["food_b"]
        self.factor_keys = tuple(sorted(state["factor_intervals"]))
        self.boxes = tuple(tuple(map(rational, state["factor_intervals"][key])) for key in self.factor_keys)
        self.margin = rational(margin)
        self.excluded = set(state["observed_factor_keys"])
        self.share_laws = atoms if atoms is not None else tuple(
            (((3*lo+hi)/4, Q(1, 2)), ((lo+3*hi)/4, Q(1, 2)))
            for food in self.foods for lo, hi in [tuple(map(rational, food["share_bounds"]))]
        )

    @cache
    def coefficients(self, shares):
        def grouped(i):
            food = self.foods[i]
            keys = tuple(food["factor_keys"])
            band = ((shares[i], shares[i]) if shares[i] is not None
                    else tuple(map(rational, food["share_bounds"])))
            rank = food["selected_rank"] - 1
            return {tuple(sum(p[j] for j, k in enumerate(keys) if key == k) for key in self.factor_keys)
                    for p in rank_vertices(keys, rank, band)}

        return sorted({tuple(a-b for a, b in zip(left, right, strict=True))
                       for left, right in product(grouped(0), grouped(1))})

    @cache
    def eligible(self, factors, shares):
        rows = self.coefficients(shares)
        actions = [("share", i) for i, food in enumerate(self.foods)
                   if shares[i] is None and not food["share_observed"]
                   and rational(food["share_bounds"][0]) != rational(food["share_bounds"][1])]
        actions.extend(("factor", i) for i, (lo, hi) in enumerate(self.boxes)
                       if lo < hi and i not in factors and self.factor_keys[i] not in self.excluded
                       and any(abs(row[i]) > Q("1e-12") for row in rows))
        return tuple(actions)

    def action_id(self, action):
        kind, i = action
        if kind == "factor":
            return f"factor:{self.factor_keys[i]}"
        return f"share:{'AB'[i]}:{self.foods[i]['selected_rank']}"

    def _share_branches(self, shares, i):
        for atom, weight in self.share_laws[i]:
            if weight:
                updated = list(shares)
                updated[i] = atom
                yield tuple(updated), weight

    @cache
    def event(self, factors, shares, final=None):
        directions = []
        observed = set(factors) | {final}
        for sign in (1, -1):
            strict = set()
            for row in self.coefficients(shares):
                signed = tuple(sign*x for x in row)
                slopes = tuple(signed[i] * (self.boxes[i][1] - self.boxes[i][0]) for i in factors)
                slope_z = signed[final]*(self.boxes[final][1] - self.boxes[final][0]) if final is not None else Q(0)
                intercept = self.margin + sum(c*(hi if c > 0 and i not in observed else lo)
                                              for i, (c, (lo, hi)) in enumerate(zip(signed, self.boxes, strict=True)))
                other = (*slopes, *(Q(0) for _ in range(2-len(slopes))), slope_z)
                if intercept + sum(min(x, 0) for x in other) >= 0:
                    strict = {(Q(0), Q(0), Q(0), Q(0))}
                    break
                if intercept + sum(max(x, 0) for x in other) >= 0:
                    strict.add((other[0], other[1], intercept, other[2]))
            directions.append(tuple(sorted(strict)))
        return tuple(directions)

    def _stop(self, region, factors, shares):
        return terminal_value(region, self.event(factors, shares))

    def _last(self, region, factors, shares, action):
        if action is None:
            return self._stop(region, factors, shares)
        kind, i = action
        if kind == "factor":
            return terminal_value(region, self.event(factors, shares, i))
        pieces = [(region, ZERO)]
        for updated, weight in self._share_branches(shares, i):
            pieces = list(add_partition(pieces, lambda p: self._stop(p, factors, updated), weight))
        return pieces

    def _best_last(self, region, factors, shares):
        options = [lambda p, a=action: self._last(p, factors, shares, a)
                   for action in (None, *self.eligible(factors, shares))]
        return compose_options(region, options)

    def _second_curve(self, first, shares, action):
        if action is None:
            return integrate_second(self._stop(BOX, (first,), shares))
        kind, i = action
        if kind == "factor":
            return integrate_second(self._best_last(BOX, (first, i), shares))
        pieces = [(BOX, ZERO)]
        for updated, weight in self._share_branches(shares, i):
            pieces = list(add_partition(pieces, lambda p: self._best_last(p, (first,), updated), weight))
        return integrate_second(pieces)

    def _optimal_after_share(self, shares):
        solo = integrate_second(self._best_last(BOX, (), shares))
        scores = [integrate_best([solo])[0]]
        for kind, i in self.eligible((), shares):
            if kind == "factor":
                curve = integrate_second(self._best_last(BOX, (i,), shares))
                scores.append(integrate_best([curve])[0])
            else:
                scores.append(sum(weight*integrate_best([integrate_second(self._best_last(BOX, (), updated))])[0]
                                  for updated, weight in self._share_branches(shares, i)))
        return max(scores)

    def score(self, first):
        """Return lower, upper, root-bracket count and pre-comparison interval count."""
        shares = None, None
        if first not in self.eligible((), shares):
            raise ValueError("Requested action is ineligible")
        kind, i = first
        if kind == "share":
            score = sum(weight*self._optimal_after_share(updated) for updated, weight in self._share_branches(shares, i))
            return score, score, 0, 0
        curves = [self._second_curve(i, shares, action)
                  for action in (None, *self.eligible((i,), shares))]
        lower, upper, roots = integrate_best(curves)
        return lower, upper, roots, sum(len(curve) for curve in curves)
