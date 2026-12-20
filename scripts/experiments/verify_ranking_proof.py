"""A rational proof producer and checker for a terminal food-ranking pilot."""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations, product


@dataclass(frozen=True)
class Food:
    keys: tuple[str, ...]
    rank: int
    band: tuple[Q, Q]

    def __post_init__(self):
        if not 1 <= self.rank <= len(self.keys):
            raise ValueError("Invalid selected rank")
        lo, hi = self.band
        rank_min = Q(1, len(self.keys)) if self.rank == 1 else Q(0)
        rank_max = Q(1, self.rank)
        if not (0 <= lo <= hi <= 1 and max(lo, rank_min) <= min(hi, rank_max)):
            raise ValueError("Infeasible share band")
        object.__setattr__(self, "band", (max(lo, rank_min), min(hi, rank_max)))


def validate(first, second, boxes, margin):
    if set(boxes) != set(first.keys + second.keys):
        raise ValueError("Supply a factor box for each used key")
    if any(not 0 <= lo <= hi for lo, hi in boxes.values()) or margin < 0:
        raise ValueError("Invalid factor box or certification margin")


def prefix_objectives(food, factors, sign):
    total = Q(0)
    for size, key in enumerate(food.keys, 1):
        total += sign * factors[key]
        yield Q(1, size) if size >= food.rank else Q(0), total / size


def line_value(alpha, beta, band):
    lo, hi = band
    return alpha + max(beta * lo, beta * hi)


def supporting_line(points, band):
    slopes = {Q(0)}
    slopes.update((g1 - g0) / (q1 - q0) for (q0, g0), (q1, g1) in combinations(points, 2) if q0 != q1)
    lines = ((max(g - beta * q for q, g in points), beta) for beta in slopes)
    return min(lines, key=lambda line: (line_value(*line, band), line))


def oriented(first, second, direction):
    if direction == "A<B":
        return first, second
    if direction == "B<A":
        return second, first
    raise ValueError("Unknown ranking direction")


def fix_factor(boxes, key, endpoint):
    value = boxes[key][endpoint]
    return boxes | {key: (value, value)}


def directional_points(winner, loser, boxes):
    return (tuple(prefix_objectives(winner, {key: hi for key, (_, hi) in boxes.items()}, 1)),
            tuple(prefix_objectives(loser, {key: lo for key, (lo, _) in boxes.items()}, -1)))


def proof(first, second, boxes, margin=Q(0), max_nodes=255):
    validate(first, second, boxes, margin)
    for direction in ("A<B", "B<A"):
        winner, loser = oriented(first, second, direction)
        shared = set(winner.keys) & set(loser.keys)
        nodes_remaining = max_nodes

        def search(region):
            nonlocal nodes_remaining
            if nodes_remaining <= 0:
                return None
            nodes_remaining -= 1
            points = directional_points(winner, loser, region)
            bands = winner.band, loser.band
            lines = [supporting_line(row, band) for row, band in zip(points, bands, strict=True)]
            if sum(line_value(*line, band) for line, band in zip(lines, bands, strict=True)) < -margin:
                return {"lines": [[str(value) for value in line] for line in lines]}
            remaining = sorted((key for key in shared if region[key][0] < region[key][1]),
                               key=lambda key: (region[key][0] - region[key][1], key))
            if not remaining:
                return None
            key = remaining[0]
            low = search(fix_factor(region, key, 0))
            if low is None:
                return None
            high = search(fix_factor(region, key, 1))
            return {"split": key, "low": low, "high": high} if high is not None else None

        tree = search(boxes)
        if tree is not None:
            return {"direction": direction, "tree": tree}
    return None


def verify(first, second, boxes, certificate, margin=Q(0)):
    """Check a positive claim using arithmetic over the supplied instance and tree."""
    validate(first, second, boxes, margin)
    if not isinstance(certificate, dict) or set(certificate) != {"direction", "tree"}:
        raise ValueError("Malformed ranking proof")
    winner, loser = oriented(first, second, certificate["direction"])
    shared = set(winner.keys) & set(loser.keys)

    def check(node, region):
        if not isinstance(node, dict):
            raise ValueError("Missing proof node")
        if set(node) == {"split", "low", "high"}:
            key = node["split"]
            if not isinstance(key, str) or key not in shared or region[key][0] == region[key][1]:
                raise ValueError("Split must fix one unresolved shared factor")
            low_bound, low_nodes, low_leaves = check(node["low"], fix_factor(region, key, 0))
            high_bound, high_nodes, high_leaves = check(node["high"], fix_factor(region, key, 1))
            return max(low_bound, high_bound), 1 + low_nodes + high_nodes, low_leaves + high_leaves
        if set(node) != {"lines"} or not isinstance(node["lines"], list) or len(node["lines"]) != 2:
            raise ValueError("A leaf must contain two affine majorants")
        bound = Q(0)
        for line, points, food in zip(node["lines"], directional_points(winner, loser, region), (winner, loser), strict=True):
            if not isinstance(line, list) or len(line) != 2 or any(not isinstance(x, str) for x in line):
                raise ValueError("Expected two rational coefficient strings")
            try:
                alpha, beta = map(Q, line)
            except ZeroDivisionError as error:
                raise ValueError("Invalid rational coefficient") from error
            if any(g > alpha + beta * q for q, g in points):
                raise ValueError("Claimed line misses a prefix objective")
            bound += line_value(alpha, beta, food.band)
        if bound >= -margin:
            raise ValueError("Leaf bound does not certify a strict ranking")
        return bound, 1, 1

    return check(certificate["tree"], boxes)


def restricted_vertices(food):
    """Exhaustive oracle in original share coordinates using edge/band intersections."""
    n = len(food.keys)
    prefixes = [tuple(Q(1, count) if i < count else Q(0) for i in range(n)) for count in range(1, n + 1)]
    where = food.rank - 1
    lo, hi = food.band
    vertices = {point for point in prefixes if lo <= point[where] <= hi}
    for left, right in combinations(prefixes, 2):
        for target in {lo, hi}:
            span = right[where] - left[where]
            if span:
                t = (target - left[where]) / span
                if 0 < t < 1:
                    vertices.add(tuple((1 - t) * a + t * b for a, b in zip(left, right, strict=True)))
    return vertices


def exhaustive_bounds(first, second, boxes):
    vertices_a, vertices_b = restricted_vertices(first), restricted_vertices(second)
    lows, highs = [], []
    for endpoints in product(*(sorted(set(bounds)) for bounds in boxes.values())):
        factors = dict(zip(boxes, endpoints, strict=True))
        a = [sum(weight * factors[key] for weight, key in zip(vertex, first.keys, strict=True)) for vertex in vertices_a]
        b = [sum(weight * factors[key] for weight, key in zip(vertex, second.keys, strict=True)) for vertex in vertices_b]
        lows.append(min(a) - max(b))
        highs.append(max(a) - min(b))
    return min(lows), max(highs)
