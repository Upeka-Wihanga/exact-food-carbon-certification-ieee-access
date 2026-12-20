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


def test_matched_policy_stops_and_breaks_ties_against_global_maximum(scoring):
    from benchmark_selective_refinement import TIE, select_from_scores

    assert select_from_scores([0., TIE / 2]) is None
    assert select_from_scores([0., TIE]) is None
    assert select_from_scores([2 * TIE, 2 * TIE]) == 0
    assert select_from_scores([0., .75 * TIE, 1.5 * TIE]) == 1


def test_midpoint_sharp_bound_and_isolated_node_variation(scoring):
    from fractions import Fraction

    def certificate(x):
        return [float(x < Fraction(1, 18) or x > Fraction(17, 18))]

    nodes = [Fraction(2 * i + 1, 18) for i in range(9)]
    direct, _ = scoring.integrate_max(certificate, [1 / 18, 17 / 18])
    assert sum(certificate(node)[0] for node in nodes) == 0.
    assert direct == pytest.approx(1 / 9, abs=1e-14)

    def isolated_zero(x):
        return [float(x != .5)]

    area, variation = scoring.integrate_max(isolated_zero, [.5])
    assert area == pytest.approx(1.)
    assert variation == pytest.approx(2.)


def test_sorted_hull_handles_nearly_parallel_switch(scoring):
    from benchmark_affine_hull_scoring import hull_integral

    slope_gap = 2. ** -25
    base = 2. ** -10
    constants = [0., -slope_gap / 2]
    slopes = [base, base + slope_gap]
    expected = base / 2 + slope_gap / 8
    direct, _ = scoring.integrate_max(
        lambda x: np.asarray(constants) + x * np.asarray(slopes), ()
    )
    assert direct == pytest.approx(expected, abs=1e-15)
    assert hull_integral(constants, slopes) == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize("difference_in_margins, expected", [
    (0, (False, False)), (1, (True, False)), (-1, (True, False)),
    (2, (True, True)), (-2, (True, True)),
])
def test_strict_certificate_uses_emissions_margin(scoring, difference_in_margins, expected):
    from food_carbon_cert.disclosure import ShareInterval
    from food_carbon_cert.stage26 import Stage26FoodState, Stage26PairState, available_actions
    from food_carbon_cert.uncertainty import FactorInterval
    from two_query_reference import Reference

    margin = 2. ** -30
    state = Stage26PairState(
        Stage26FoodState("A", ("X",), 1, ShareInterval.point(1)),
        Stage26FoodState("B", ("Y",), 1, ShareInterval.point(1)),
        {"X": FactorInterval(1 + difference_in_margins * margin, 1 + difference_in_margins * margin),
         "Y": FactorInterval(1, 1)}, frozenset(), 2,
    )
    assert not available_actions(state)
    assert tuple(Reference(state, (), {}, m).event(()).includes(()) for m in (0, margin)) == expected


def test_last_available_query_uses_stop_event(scoring):
    from food_carbon_cert.disclosure import ShareInterval
    from food_carbon_cert.stage26 import Stage26FoodState, Stage26PairState, available_actions
    from food_carbon_cert.uncertainty import FactorInterval
    from two_query_reference import Reference

    state = Stage26PairState(
        Stage26FoodState("A", ("X", "Y"), 1, ShareInterval.point(.5)),
        Stage26FoodState("B", ("Z",), 1, ShareInterval.point(1)),
        {"X": FactorInterval(0, 4), "Y": FactorInterval(0, 4),
         "Z": FactorInterval(1, 1)}, frozenset(), 2,
    )
    # Restrict eligibility to X. For x > 2 the minimum A impact exceeds B.
    first = next(a for a in available_actions(state) if a.acquisition.factor_key == "X")
    reference = Reference(state, (first,), {}, 0)
    assert not reference.event_for((first, None)).includes((.5,))
    result = reference.score(first)
    assert result["reference"] == pytest.approx(.5)
    assert result["grid_policy_value"] == pytest.approx(.5)


def test_nested_midpoint_uses_inner_radii_at_sampled_prefixes(scoring):
    nodes = (np.arange(3) + .5) / 3
    inner = scoring.Region.build(np.array([[1.]]), np.array([-.3]))

    def exact_candidates(x):
        return [.2, inner.interval[1] if x < .5 else 0.]

    direct, variation = scoring.integrate_max(exact_candidates, [.5])
    grid_inner = np.mean([inner.includes((node,)) for node in nodes])
    nested_grid = np.mean([max(.2, grid_inner) if x < .5 else .2 for x in nodes])
    sampled_inner_radius = np.mean([1 / 3 if x < .5 else 0. for x in nodes])
    assert direct == pytest.approx(.25)
    assert variation == pytest.approx(.1)
    assert sampled_inner_radius == pytest.approx(1 / 9)
    assert abs(direct - nested_grid) <= variation / 6 + sampled_inner_radius


def test_correlated_histogram_switch_with_zero_first_marginal(scoring):
    # The rows are joint half-band probabilities, with zero mass in the last X band.
    bands = [(0., .5, (9 / 16, 3 / 16)), (.5, .75, (1 / 16, 3 / 16)),
             (.75, 1., (0., 0.))]

    def continuations(x):
        lo, hi, joint = next(band for band in bands if band[0] <= x < band[1] or x == band[1] == 1)
        marginal = sum(joint)
        if marginal == 0:
            return [0., 0.]
        conditional = np.asarray(joint) / marginal
        return (marginal / (hi - lo)) * conditional

    assert np.argmax(continuations(.25)) == 0
    assert np.argmax(continuations(.625)) == 1
    assert list(continuations(.875)) == [0., 0.]
    adaptive, _ = scoring.integrate_max(continuations, [.5, .75])
    assert adaptive == pytest.approx(.75)
    assert max(sum(band[2][column] for band in bands) for column in range(2)) == .625


def test_pairwise_marginals_determine_two_query_value_with_different_parity(scoring):
    from itertools import product

    # Each bit chooses a half-band, with independent uniform locations in those
    # bands. Even and odd parity have disjoint triples but identical pairs.
    for parity in (0, 1):
        support = [bits for bits in product((0, 1), repeat=3) if sum(bits) % 2 == parity]
        for a, b in ((0, 1), (0, 2), (1, 2)):
            assert sorted((bits[a], bits[b]) for bits in support) == list(product((0, 1), repeat=2))

        def continuations(x):
            conditional = [bits for bits in support if bits[0] == int(x >= .5)]
            cdf = lambda bit: max(0., min(1., 2 * x - bit))
            return [np.mean([cdf(bits[1]) for bits in conditional]),
                    np.mean([1 - cdf(bits[2]) for bits in conditional])]

        adaptive, _ = scoring.integrate_max(continuations, [.5])
        assert adaptive == pytest.approx(.75)
