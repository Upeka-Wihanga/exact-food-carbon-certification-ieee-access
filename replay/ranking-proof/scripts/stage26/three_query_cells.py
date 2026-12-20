"""Rational planar partitions for the last step of a three-query policy."""

from fractions import Fraction as Q
from itertools import combinations
from math import isqrt


ZERO = (Q(0), Q(0), Q(0))
ONE = (Q(0), Q(0), Q(1))
BOX = [(Q(0), Q(0)), (Q(1), Q(0)), (Q(1), Q(1)), (Q(0), Q(1))]


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def scale(line, weight):
    return tuple(weight * x for x in line)


def difference(a, b):
    return add(a, scale(b, -1))


def value(line, point):
    return line[0] * point[0] + line[1] * point[1] + line[2]


def _clip(polygon, signed):
    result = []
    edges = zip(polygon, polygon[1:] + polygon[:1], signed, signed[1:] + signed[:1], strict=True)
    for left, right, a, b in edges:
        if a >= 0:
            result.append(left)
        if a * b < 0:
            result.append(tuple((a * y - b * x) / (a - b) for x, y in zip(left, right, strict=True)))
    return result


def sides(polygon, line):
    """Return the positive- and negative-side pieces, breaking a whole-cell tie positively."""
    signed = [value(line, point) for point in polygon]
    if min(signed) >= 0:
        return polygon, []
    if max(signed) <= 0:
        return [], polygon
    return _clip(polygon, signed), _clip(polygon, [-x for x in signed])


def maximize(polygon, earlier, later):
    """Yield the winner's affine values, giving whole-cell ties to earlier."""
    first, second = sides(polygon, difference(earlier, later))
    if first:
        yield first, earlier
    if second:
        yield second, later


def _clip_envelope(cells, line, end, choose_max):
    for polygon, low, high in cells:
        incumbent = (low, high)[end]
        if choose_max:
            pieces = maximize(polygon, incumbent, line)
        else:
            pieces = ((cell, scale(f, -1)) for cell, f in
                      maximize(polygon, scale(incumbent, -1), scale(line, -1)))
        for cell, chosen in pieces:
            yield (cell, low, chosen) if end else (cell, chosen, high)


def terminal_slice(polygon, rows):
    """Integrate one strict direction along a normalized final factor.

    Each row means a*x + b*y + c + slope*z < 0. Keep failed cells at
    value zero so a caller can sum directions or maximize continuations.
    """
    restricted = polygon
    limits = []
    for *prefix, slope in rows:
        if slope:
            endpoint = scale(prefix, -Q(1) / slope)
            limits.append((endpoint, 1 if slope > 0 else 0))
            continue
        if tuple(prefix) == ZERO:
            yield restricted, ZERO
            return
        missed, restricted = sides(restricted, prefix)
        if missed:
            yield missed, ZERO
        if not restricted:
            return
    cells = [(restricted, ZERO, ONE)]
    for line, end in limits:
        cells = list(_clip_envelope(cells, line, end, choose_max=end == 0))
    for cell, lower, upper in cells:
        yield from maximize(cell, ZERO, difference(upper, lower))


def add_partition(partition, make_value, weight=Q(1)):
    for region, subtotal in partition:
        for cell, value_line in make_value(region):
            yield cell, add(subtotal, scale(value_line, weight))


def terminal_value(polygon, directions):
    """Either directional certificate can succeed, and the events are disjoint."""
    pieces = [(polygon, ZERO)]
    for direction in directions:
        pieces = list(add_partition(pieces, lambda cell: terminal_slice(cell, direction)))
    return pieces


def compose_options(polygon, options):
    """Take the best last-action continuation or stop on a planar prefix."""
    pieces = [(polygon, ZERO)]
    for option in options:
        updated = []
        for region, incumbent in pieces:
            if incumbent == ONE:
                updated.append((region, incumbent))
                continue
            for cell, candidate in option(region):
                updated.extend(maximize(cell, incumbent, candidate))
        pieces = updated
    return pieces


def _edges(polygon):
    for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        if x0 != x1:
            slope = (y1 - y0) / (x1 - x0)
            yield min(x0, x1), max(x0, x1), slope, y0 - slope*x0


def _primitive_at_arc(line, arc):
    a, b, c = line
    m, d = arc
    return (a*m + b*m*m/2, a*d + c*m + b*m*d, c*d + b*d*d/2)


def integrate_second(partition):
    """Integrate a planar affine partition vertically into rational polynomials.

    Returns (left, right, (quadratic, linear, constant)) over the unit first axis.
    """
    events = {Q(0): ZERO, Q(1): ZERO}
    for polygon, line in partition:
        if line == ZERO:
            continue
        knots = sorted({x for x, _ in polygon})
        edges = list(_edges(polygon))
        for left, right in zip(knots, knots[1:]):
            arcs = [(m, d) for lo, hi, m, d in edges if lo <= left < right <= hi]
            midpoint = (left + right) / 2
            if len(arcs) != 2:
                raise ValueError("Expected two affine boundaries in the interior of a convex cell")
            low, high = sorted(arcs, key=lambda arc: arc[0]*midpoint + arc[1])
            contribution = difference(_primitive_at_arc(line, high), _primitive_at_arc(line, low))
            events[left] = add(events.get(left, ZERO), contribution)
            events[right] = difference(events.get(right, ZERO), contribution)
    knots = sorted(events)
    piecewise = []
    running = ZERO
    for lo, hi in zip(knots, knots[1:]):
        running = add(running, events[lo])
        if piecewise and running == piecewise[-1][2]:
            piecewise[-1] = piecewise[-1][0], hi, running
        else:
            piecewise.append((lo, hi, running))
    return piecewise


def polynomial(line, x):
    a, b, c = line
    return (a*x + b)*x + c


def integrate_polynomial(line, left, right):
    a, b, c = line
    return (right-left) * (a*(right*right + right*left + left*left)/3
                           + b*(right+left)/2 + c)


def _root_brackets(poly, precision):
    a, b, c = poly
    if not a:
        if b:
            root = -c / b
            yield root, root
        return
    discriminant = b*b - 4*a*c
    if discriminant < 0:
        return
    pn, pd = isqrt(discriminant.numerator), isqrt(discriminant.denominator)
    if pn*pn == discriminant.numerator and pd*pd == discriminant.denominator:
        low = high = Q(pn, pd)
    else:
        lower = isqrt((discriminant.numerator * precision**2) // discriminant.denominator)
        low, high = Q(lower, precision), Q(lower + 1, precision)
    for sign in (-1, 1):
        yield tuple(sorted(((-b + sign*low)/(2*a), (-b + sign*high)/(2*a))))


def integrate_best(curves, *, bits=80):
    """Return a rational enclosure by isolating every algebraic action crossing."""
    knots = sorted({k for curve in curves for left, right, _ in curve for k in (left, right)})
    if not knots:
        return Q(0), Q(0), 0
    indices = [0] * len(curves)
    total = uncertainty = Q(0)
    crossings = 0
    for left, right in zip(knots, knots[1:]):
        current = []
        for i, curve in enumerate(curves):
            while curve[indices[i]][1] <= left:
                indices[i] += 1
            current.append(curve[indices[i]][2])
        lines = set(current)
        brackets = sorted({(max(left, lo), min(right, hi))
                           for a, b in combinations(lines, 2)
                           for lo, hi in _root_brackets(difference(a, b), 2**bits)
                           if lo < right and hi > left})
        crossings += len(brackets)
        start = left
        for lo, hi in brackets + [(right, right)]:
            if start < lo:
                winner = max(lines, key=lambda line: polynomial(line, (start + lo)/2))
                total += integrate_polynomial(winner, start, lo)
                start = lo
            if hi > start:
                uncertainty += hi - start
                start = hi
    # On each root bracket, conditional certification probability lies in [0,1].
    return total, total + uncertainty, crossings
