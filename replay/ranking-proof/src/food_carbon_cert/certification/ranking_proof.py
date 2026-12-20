"""Rational certificates of the sign of a shared-factor ranking."""

from dataclasses import dataclass
from fractions import Fraction
import re


MAX_PROOF_NODES = 63
MAX_COEFFICIENT_LENGTH = 1024


@dataclass(frozen=True)
class ProofFood:
    keys: tuple[str, ...]
    rank: int
    band: tuple[Fraction, Fraction]

    def __post_init__(self):
        if not 1 <= self.rank <= len(self.keys):
            raise ValueError("Invalid proof rank")
        lo, hi = self.band
        minimum = Fraction(1, len(self.keys)) if self.rank == 1 else Fraction(0)
        maximum = Fraction(1, self.rank)
        if not 0 <= lo <= hi <= 1 or max(lo, minimum) > min(hi, maximum):
            raise ValueError("Infeasible proof share band")
        object.__setattr__(self, "band", (max(lo, minimum), min(hi, maximum)))


def _validate(winner, loser, boxes, margin):
    if set(boxes) != set(winner.keys + loser.keys) or margin < 0:
        raise ValueError("Invalid proof factor keys or margin")
    if any(not 0 <= lo <= hi for lo, hi in boxes.values()):
        raise ValueError("Invalid proof factor range")


def _prefixes(food, factors):
    total = Fraction(0)
    for length, key in enumerate(food.keys, 1):
        total += factors[key]
        yield Fraction(1, length) if length >= food.rank else Fraction(0), total / length


def _directional_prefixes(winner, loser, boxes):
    upper = {key: hi for key, (_, hi) in boxes.items()}
    negative_lower = {key: -lo for key, (lo, _) in boxes.items()}
    return tuple(_prefixes(winner, upper)), tuple(_prefixes(loser, negative_lower))


def _line_bound(alpha, beta, band):
    return alpha + beta * band[beta >= 0]


def _upper_hull(points):
    highest = {}
    for q, g in points:
        highest[q] = max(highest.get(q, g), g)
    hull = []
    for q, g in sorted(highest.items()):
        while len(hull) >= 2:
            (left_q, left_g), (mid_q, mid_g) = hull[-2:]
            if (mid_g - left_g) * (q - mid_q) > (g - mid_g) * (mid_q - left_q):
                break
            hull.pop()
        hull.append((q, g))
    return hull


def _supporting_line(points, band):
    hull = _upper_hull(points)
    lines = [(max(g for _, g in hull), Fraction(0))]
    for (left_q, left_g), (right_q, right_g) in zip(hull, hull[1:]):
        beta = (right_g - left_g) / (right_q - left_q)
        lines.append((left_g - beta * left_q, beta))
    return min(lines, key=lambda line: (_line_bound(*line, band), line))


def _fix(boxes, key, endpoint):
    value = boxes[key][endpoint]
    return boxes | {key: (value, value)}


def build_proof(winner, loser, boxes, margin, *, max_nodes=MAX_PROOF_NODES):
    """Return an upper-bound proof for winner minus loser, or withhold it."""
    _validate(winner, loser, boxes, margin)
    keys = sorted((key for key in set(winner.keys) & set(loser.keys) if boxes[key][0] < boxes[key][1]),
                  key=lambda key: (boxes[key][0] - boxes[key][1], key))
    foods = winner, loser
    nodes_left = max_nodes

    def build(region, depth):
        nonlocal nodes_left
        if nodes_left <= 0:
            return None
        nodes_left -= 1
        points = _directional_prefixes(*foods, region)
        lines = [_supporting_line(row, food.band) for row, food in zip(points, foods, strict=True)]
        if sum(_line_bound(*line, food.band) for line, food in zip(lines, foods, strict=True)) < -margin:
            return {"lines": [[str(value) for value in line] for line in lines]}
        if depth == len(keys):
            return None
        key = keys[depth]
        low = build(_fix(region, key, 0), depth + 1)
        if low is None:
            return None
        high = build(_fix(region, key, 1), depth + 1)
        return {"split": key, "low": low, "high": high} if high is not None else None

    return build(boxes, 0)


def rational(value):
    if not isinstance(value, str) or not 0 < len(value) <= MAX_COEFFICIENT_LENGTH:
        raise ValueError("Expected a bounded rational string")
    if re.fullmatch(r"-?[0-9]+(?:/[0-9]+)?", value) is None:
        raise ValueError("Invalid rational coefficient")
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError, OverflowError):
        raise ValueError("Invalid rational coefficient") from None


def check_proof(winner, loser, boxes, margin, tree):
    """Check coverage and exact leaf inequalities without invoking the producer."""
    _validate(winner, loser, boxes, margin)
    foods = winner, loser
    shared = set(winner.keys) & set(loser.keys)
    nodes = 0

    def check(node, region):
        nonlocal nodes
        nodes += 1
        if nodes > MAX_PROOF_NODES or not isinstance(node, dict):
            raise ValueError("Malformed or oversized proof tree")
        if set(node) == {"split", "low", "high"}:
            key = node["split"]
            if not isinstance(key, str) or key not in shared or region[key][0] == region[key][1]:
                raise ValueError("Invalid shared-factor proof split")
            return max(check(node["low"], _fix(region, key, 0)), check(node["high"], _fix(region, key, 1)))
        lines = node.get("lines")
        if set(node) != {"lines"} or not isinstance(lines, list) or len(lines) != 2:
            raise ValueError("A ranking proof leaf must have two lines")
        upper = Fraction(0)
        for line, row, food in zip(lines, _directional_prefixes(*foods, region), foods, strict=True):
            if not isinstance(line, list) or len(line) != 2:
                raise ValueError("A proof line must have two coefficients")
            alpha, beta = map(rational, line)
            if any(alpha + beta * q < g for q, g in row):
                raise ValueError("A proof line does not bound its prefix objectives")
            upper += _line_bound(alpha, beta, food.band)
        if upper >= -margin:
            raise ValueError("The proof does not establish a strict ranking at this margin")
        return upper

    return check(tree, boxes), nodes
