"""Analytical checks for density-weighted affine certificate events."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def scoring(monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.syspath_prepend(str(scripts / "stage26"))
    import benchmark_nonuniform_two_query

    return benchmark_nonuniform_two_query


@pytest.mark.parametrize("law", ["uniform", "lower_weighted", "upper_weighted", "zero_band"])
def test_triangle_envelope_via_probability_integral_transform(scoring, law):
    bands = {
        **scoring.LAWS,
        "zero_band": ((0., .25, 2.), (.25, .75, 0.), (.75, 1., 2.)),
    }[law]
    # Y < X and Y > X have probabilities F(X) and 1 - F(X).
    region = scoring.Region.build(np.array([[-1., 1.]]), np.zeros(1))
    parts = [(scoring.slab(region, lo, hi), density * (hi - lo))
             for lo, hi, density in bands if density]
    knots = [lo for lo, _, _ in bands]
    knots.extend(x for band, _ in parts for x in band.polygon[:, 0])

    def continuation(x):
        probability = 0.
        for band, weight in parts:
            lower, upper = band.slice((x,))
            probability += weight * (upper - lower)
        density = next(d for lo, hi, d in bands if lo <= x < hi or x == hi == 1)
        return [density * probability, density * (1 - probability)]

    value, _ = scoring.integrate_max(continuation, knots)
    assert value == pytest.approx(.75, abs=1e-12)


def test_triangle_envelope_with_different_factor_laws(scoring):
    first = scoring.LAWS["lower_weighted"]
    second = scoring.LAWS["upper_weighted"]
    region = scoring.Region.build(np.array([[-1., 1.]]), np.zeros(1))
    parts = [(scoring.slab(region, lo, hi), density * (hi - lo))
             for lo, hi, density in second]
    knots = [lo for lo, _, _ in first]
    knots.extend(x for band, _ in parts for x in band.polygon[:, 0])

    def continuation(x):
        intervals = [(band.slice((x,)), weight) for band, weight in parts]
        p = sum(weight * (hi - lo) for (lo, hi), weight in intervals)
        density = next(d for lo, hi, d in first if lo <= x < hi or x == hi == 1)
        return density * p, density * (1 - p)

    # The two continuation values cross at x = 2/3. Integrating both
    # pieces manually with the X densities 1.5 and .5 gives 5/6.
    value, _ = scoring.integrate_max(continuation, knots)
    assert value == pytest.approx(5 / 6, abs=1e-12)


def test_sorted_hull_with_ties_and_outside_crossings(scoring):
    from benchmark_affine_hull_scoring import hull_integral

    assert hull_integral([0, 1, 0, -9], [2, 0, 0, 1]) == pytest.approx(1.25)
    assert hull_integral([1, 1, 1], [0, 0, 0]) == pytest.approx(1.)


def test_sorted_hull_matches_pairwise_with_random_lines(scoring):
    from benchmark_affine_hull_scoring import hull_integral

    rng = np.random.default_rng(20261129)
    for count in (1, 2, 4, 16, 32):
        for _ in range(15):
            slopes, constants = rng.normal(size=(2, count))
            direct, _ = scoring.integrate_max(lambda x: constants + x * slopes, ())
            assert hull_integral(constants, slopes) == pytest.approx(direct, abs=1e-12)
