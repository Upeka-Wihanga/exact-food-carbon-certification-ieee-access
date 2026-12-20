"""Continuous factor integration for a finite, independent share-atom law."""

from dataclasses import dataclass
from functools import cached_property
from itertools import combinations, product

import numpy as np

from food_carbon_cert.geometry import one_rank_slab_vertices
from food_carbon_cert.stage26.policies import ActionKind
from food_carbon_cert.stage26.state import FoodSide


@dataclass
class Region:
    """Intersection of affine strict certificate inequalities on a unit box."""

    slopes: np.ndarray
    offsets: np.ndarray

    @classmethod
    def build(cls, slopes, offsets):
        lower = offsets + np.minimum(slopes, 0).sum(axis=1)
        upper = offsets + np.maximum(slopes, 0).sum(axis=1)
        if np.any(lower >= 0):
            return cls(np.zeros((1, slopes.shape[1])), np.ones(1))
        relevant = upper >= 0
        return cls(slopes[relevant], offsets[relevant])

    def includes(self, coordinates):
        return bool(np.all(self.slopes @ coordinates + self.offsets < 0))

    @cached_property
    def polygon(self):
        vertices = np.array(((0., 0.), (1., 0.), (1., 1.), (0., 1.)))
        if not len(self.offsets):
            return vertices
        while len(vertices):
            errors = self.slopes @ vertices.T + self.offsets[:, None]
            row = int(np.argmax(errors.max(axis=1)))
            values = errors[row]
            if max(values) <= 2e-15:
                return vertices
            clipped = []
            for i, left in enumerate(vertices):
                j = (i + 1) % len(vertices)
                if values[i] <= 0:
                    clipped.append(left)
                if (values[i] < 0 < values[j]) or (values[j] < 0 < values[i]):
                    clipped.append(left + values[i] / (values[i] - values[j])
                                   * (vertices[j] - left))
            vertices = np.asarray(clipped).reshape(-1, 2)
        return vertices

    @cached_property
    def interval(self):
        return self.slice(())

    def slice(self, prefix):
        slope = self.slopes[:, -1]
        offsets = self.offsets + self.slopes[:, :-1] @ prefix
        if np.any((slope == 0) & (offsets >= 0)):
            return 0., 0.
        lower = max(0., np.max(-offsets[slope < 0] / slope[slope < 0], initial=0.))
        upper = min(1., np.min(-offsets[slope > 0] / slope[slope > 0], initial=1.))
        return float(lower), float(max(lower, upper))

    def cells(self, size):
        """Bound cell membership directly with affine extrema, without clipping."""
        axes = [(np.arange(size) + .5) / size] * self.slopes.shape[1]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        points = grid.reshape(-1, self.slopes.shape[1])
        certain = np.ones(len(points), dtype=bool)
        possible = certain.copy()
        for start in range(0, len(self.offsets), 64):
            slopes = self.slopes[start:start + 64]
            values = points @ slopes.T + self.offsets[start:start + 64]
            radius = np.abs(slopes).sum(axis=1) / (2 * size) + 2e-14
            certain &= np.all(values + radius < 0, axis=1)
            possible &= np.all(values - radius < 0, axis=1)
        return certain.reshape(grid.shape[:-1]), possible.reshape(grid.shape[:-1])


@dataclass
class CertificateEvent:
    directions: tuple[Region, Region]

    def includes(self, coordinates):
        return any(region.includes(coordinates) for region in self.directions)

    def mass(self, prefix=()):
        return sum(upper - lower for lower, upper in
                   (region.slice(prefix) for region in self.directions))

    def cells(self, size):
        a, b = (region.cells(size) for region in self.directions)
        return a[0] | b[0], a[1] | b[1]

    def breakpoints(self):
        if self.directions[0].slopes.shape[1] == 1:
            return [x for region in self.directions for x in region.interval]
        return [x for region in self.directions for x in region.polygon[:, 0]]


def integrate_max(curves, knots):
    """Integrate the upper envelope by splitting at every affine crossing."""
    intervals = sorted({0., 1., *(x for x in knots if 0 < x < 1)})
    area = 0.
    variation = 0.
    previous = max(curves(0.))
    for left, right in zip(intervals, intervals[1:]):
        width = right - left
        first = np.asarray(curves(left + width / 3))
        second = np.asarray(curves(right - width / 3))
        a, b = 2 * first - second, 2 * second - first
        candidates = [0., 1.]
        for i, j in combinations(range(len(a)), 2):
            left_gap, right_gap = a[i] - a[j], b[i] - b[j]
            if left_gap * right_gap < 0:
                candidates.append(left_gap / (left_gap - right_gap))
        cuts = sorted(set(candidates))
        endpoints = [max(a + x * (b - a)) for x in cuts]
        area += width * sum((y - x) * (u + v) / 2 for x, y, u, v in
                            zip(cuts, cuts[1:], endpoints, endpoints[1:]))
        point = max(curves(right))
        variation += abs(previous - endpoints[0]) + abs(endpoints[-1] - point)
        variation += sum(abs(u - v) for u, v in zip(endpoints, endpoints[1:]))
        previous = point
    return float(area), float(variation)


class Reference:
    def __init__(self, state, actions, atoms, margin=1e-12):
        self.state = state
        self.actions = actions
        self.atoms = atoms
        self.margin = margin
        self.keys = tuple(sorted(state.factor_intervals))
        self.low = np.array([state.factor_intervals[k].lower for k in self.keys])
        self.high = np.array([state.factor_intervals[k].upper for k in self.keys])
        self.width = self.high - self.low
        self._geometry = {}
        self._events = {}

    def geometry(self, share_a=None, share_b=None):
        key = share_a, share_b
        if key not in self._geometry:
            arrays = []
            for food, fixed in ((self.state.food_a, share_a), (self.state.food_b, share_b)):
                low, high = (float(food.share_interval.lower), float(food.share_interval.upper))
                if fixed is not None:
                    low = high = fixed
                vertices = one_rank_slab_vertices(len(food.factor_keys), food.selected_rank,
                                                 low, high, clip=True)
                grouped = np.zeros((len(vertices), len(self.keys)))
                for index, code in enumerate(food.factor_keys):
                    grouped[:, self.keys.index(code)] += vertices[:, index]
                arrays.append(grouped)
            a, b = arrays
            self._geometry[key] = (a[:, None, :] - b[None, :, :]).reshape(-1, len(self.keys))
        return self._geometry[key]

    def event(self, factors, shares=()):
        fixed = dict(shares)
        key = factors, fixed.get(FoodSide.A), fixed.get(FoodSide.B)
        if key not in self._events:
            coefficients = self.geometry(*key[1:])
            indexes = [self.keys.index(k) for k in factors]
            remaining_high = self.high.copy()
            remaining_high[indexes] = self.low[indexes]
            directions = []
            for sign in (1, -1):
                signed = sign * coefficients
                offsets = (signed * np.where(signed >= 0, remaining_high,
                                            self.low)).sum(axis=1) + self.margin
                slopes = signed[:, indexes] * self.width[indexes]
                directions.append(Region.build(slopes, offsets))
            self._events[key] = CertificateEvent(tuple(directions))
        return self._events[key]

    def law(self, action):
        if action.kind is ActionKind.SHARE:
            return self.atoms[action.acquisition.side]
        return ()

    def event_for(self, *observations):
        return self.event(
            tuple(action.acquisition.factor_key for action, _ in observations
                  if action.kind is ActionKind.FACTOR),
            tuple((action.acquisition.side, value) for action, value in observations
                  if action.kind is ActionKind.SHARE),
        )

    def score(self, first, grid_size=9, cell_size=64):
        nodes = (np.arange(grid_size) + .5) / grid_size
        remaining = [action for action in self.actions if action != first]
        if first.kind is ActionKind.SHARE:
            totals = np.zeros(5)
            for atom, weight in self.law(first):
                condition = (first, atom)
                stop = self.event_for(condition).includes(())
                if stop:
                    totals += weight
                    continue
                exact, grid, lower, upper = [float(stop)] * 4
                candidates = []
                for second in remaining:
                    if second.kind is ActionKind.SHARE:
                        score = sum(w for value, w in self.law(second)
                                    if self.event_for(condition, (second, value)).includes(()))
                        e, g, l, u = [score] * 4
                    else:
                        event = self.event_for(condition, (second, None))
                        e = event.mass()
                        g = sum(event.includes((y,)) for y in nodes) / grid_size
                        lo, hi = event.cells(cell_size)
                        l, u = np.mean(lo), np.mean(hi)
                    exact, grid, lower, upper = map(max, zip(
                        (exact, grid, lower, upper), (e, g, l, u)))
                    candidates.append((e, g))
                totals += weight * np.array([exact, grid, lower, upper,
                                             max(candidates, key=lambda x: x[1],
                                                 default=(0., 0.))[0]])
            return dict(zip(("reference", "grid", "cell_lower", "cell_upper",
                             "grid_policy_value"), map(float, totals))) | {
                                 "outer_variation": 0., "grid_radius": 1 / grid_size}

        stop = self.event_for((first, None))
        factors = [self.event_for((first, None), (action, None)) for action in remaining
                   if action.kind is ActionKind.FACTOR]
        shares = [[(self.event_for((first, None), (action, value)), weight)
                   for value, weight in self.law(action)] for action in remaining
                  if action.kind is ActionKind.SHARE]
        knots = stop.breakpoints() + [k for event in factors for k in event.breakpoints()]
        knots += [k for entries in shares for event, _ in entries for k in event.breakpoints()]

        def values(x, grid=False):
            scores = [float(stop.includes((x,)))]
            scores.extend(sum(weight for event, weight in entries if event.includes((x,)))
                          for entries in shares)
            scores.extend(
                sum(event.includes((x, y)) for y in nodes) / grid_size if grid
                else event.mass((x,)) for event in factors
            )
            return scores

        exact, variation = integrate_max(values, knots)
        grid = np.mean([max(values(x, grid=True)) for x in nodes])
        grid_knots = list(knots)
        for event in factors:
            for region in event.directions:
                reversed_region = Region(region.slopes[:, ::-1], region.offsets)
                grid_knots.extend(x for y in nodes for x in reversed_region.slice((y,)))
        partitions = sorted({0., 1., *(x for x in grid_knots if 0 < x < 1)})
        grid_policy_value = 0.
        for x, y in zip(partitions, partitions[1:]):
            center = (x + y) / 2
            estimates = values(center, grid=True)
            chosen = 0 if estimates[0] or len(estimates) == 1 else (
                1 + int(np.argmax(estimates[1:])))
            grid_policy_value += (y - x) * values(center)[chosen]

        lower, upper = (bound.astype(float) for bound in stop.cells(cell_size))
        for entries in shares:
            lo = np.zeros(cell_size)
            hi = lo.copy()
            for event, weight in entries:
                a, b = event.cells(cell_size)
                lo += weight * a
                hi += weight * b
            lower, upper = np.maximum(lower, lo), np.maximum(upper, hi)
        for event in factors:
            lo, hi = event.cells(cell_size)
            lower = np.maximum(lower, lo.mean(axis=1))
            upper = np.maximum(upper, hi.mean(axis=1))
        return {"reference": exact, "grid": float(grid), "cell_lower": float(lower.mean()),
                "cell_upper": float(upper.mean()), "grid_policy_value": float(grid_policy_value),
                "outer_variation": variation,
                "grid_radius": variation / (2 * grid_size) + bool(factors) / grid_size}


def area(vertices):
    if len(vertices) < 3:
        return 0.
    return abs(float(np.dot(vertices[:, 0], np.roll(vertices[:, 1], 1))
                     - np.dot(vertices[:, 1], np.roll(vertices[:, 0], 1)))) / 2
