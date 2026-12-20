"""Register and compare safe and unsafe use of factor dominance on FCID."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import platform
from time import perf_counter

from scipy import __version__ as scipy_version
from scipy.integrate import quad

from benchmark_ranking_evidence import ROOT, digest, matched, workload
from verify_heterogeneous_factor_dominance import cdf, density


PROTOCOL = ROOT / "docs/research/heterogeneous-factor-benchmark-protocol.md"
MARGIN = Q("1e-12")
SCORE_ERROR = 2e-9
ARMS = ("uniform", "tilted", "concentrated")
TEMPLATES = ((68, 30, 1, 1), (1, 49, 49, 1), (1, 1, 30, 68))


def write(path, record):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(record, out, allow_nan=False, indent=2)
        out.write("\n")


def masses(cases, source):
    selected = {item.recipe_id for _, _, state in cases for item in (state.food_a, state.food_b)}
    weight = defaultdict(lambda: defaultdict(Q))
    for row in matched.rows(source):
        if (row["Food_Code"] in selected and row["Mod_Code"] == "0"
                and row["WWEIA_0510_IND"] == "1" and row["FCID_Code"] and row["Commodity_Weight"]):
            amount = Q(row["Commodity_Weight"])
            if amount > 0:
                weight[row["Food_Code"]][str(int(Q(row["FCID_Code"])))] += amount
    return weight


def geometry(state, weights):
    local = []
    for food in (state.food_a, state.food_b):
        row = weights[food.recipe_id]
        if set(row) != set(food.factor_keys):
            raise ValueError(f"Source keys differ for {food.recipe_id}")
        total = sum(row.values())
        local.append({key: value / total for key, value in row.items()})
    offset, actions = Q(0), []
    for key, box in sorted(state.factor_intervals.items()):
        coefficient = local[0].get(key, 0) - local[1].get(key, 0)
        lo, hi = Q(str(box.lower)), Q(str(box.upper))
        offset += coefficient * (lo + hi) / 2
        width = abs(coefficient) * (hi - lo) / 2
        if width:
            actions.append((key, width, coefficient < 0))
    width = sum(row[1] for row in actions)
    status = ("initially_certified" if abs(offset) > width + MARGIN
              else "too_few_factor_actions" if len(actions) < 2 else "eligible")
    return offset, tuple(actions), status


def register(provider):
    cases, identities, inputs = workload(provider)
    weights = masses(cases, inputs[0])
    panel = [geometry(state, weights) for _, _, state in cases]
    rows = []
    for (offset, actions, status), identity, (_, group, _) in zip(panel, identities, cases, strict=True):
        payload = [str(offset), [(key, str(width), flip) for key, width, flip in actions]]
        rows.append({"pair": identity, "group": group, "status": status,
                     "action_ids": [f"factor:{key}" for key, _, _ in actions],
                     "state_sha256": sha256(json.dumps(payload).encode()).hexdigest()})
    code = (Path(__file__).resolve(), ROOT / "scripts/experiments/verify_heterogeneous_factor_dominance.py",
            ROOT / "scripts/experiments/benchmark_ranking_evidence.py",
            ROOT / "scripts/stage26/matched_scoring_benchmark.py")
    record = {"protocol_sha256": digest(PROTOCOL), "arms": list(ARMS), "margin": str(MARGIN),
              "tolerance": SCORE_ERROR, "python": platform.python_version(), "scipy": scipy_version,
              "provider_inputs_sha256": {path.relative_to(provider).as_posix(): digest(path) for path in inputs},
              "source_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in code}, "cases": rows}
    return record, panel


def law(arm, key, width, flip):
    tag = sha256(f"fcid-heterogeneous-factor-v1|{key}".encode()).digest()
    if arm == "uniform":
        masses = (Q(1),)
    elif arm == "tilted":
        masses = (Q(3, 4), Q(1, 4))
        if tag[0] % 2:
            masses = masses[::-1]
    else:
        masses = tuple(Q(value, 100) for value in TEMPLATES[tag[1] % len(TEMPLATES)])
    if flip:
        masses = masses[::-1]
    step = 2 * width / len(masses)
    return tuple((-width + i*step, -width + (i+1)*step, mass) for i, mass in enumerate(masses))


def dominance(laws, widths):
    def ordered(a, b, sign):
        w_a, w_b = widths[a], widths[b]
        cdf_breaks = {w + sign*t for i, w in ((a, w_a), (b, w_b)) for lo, hi, _ in laws[i]
                      for t in (lo, hi)}
        if sign == 1:
            return all(cdf(laws[a], t-w_a) <= cdf(laws[b], t-w_b) for t in cdf_breaks)
        return all(cdf(laws[a], w_a-t) >= cdf(laws[b], w_b-t) for t in cdf_breaks)

    return {(a, b) for a in range(len(laws)) for b in range(len(laws)) if a != b and widths[a] >= widths[b]
            and ordered(a, b, 1) and ordered(a, b, -1)}


def maximal(indices, orders):
    return tuple(b for b in indices if all((a, b) not in orders or ((b, a) in orders and b < a)
                                          for a in indices))


def events(laws, widths, offset, i, choices):
    available = sum(widths) - widths[i]
    thresholds = [(-offset - (available-widths[j]) - MARGIN,
                   -offset + (available-widths[j]) + MARGIN) for j in choices]
    knots = {x for lo, hi, _ in laws[i] for x in (lo, hi)}
    for j, (left, right) in zip(choices, thresholds, strict=True):
        knots.update(t-x for t in (left, right) for lo, hi, _ in laws[j] for x in (lo, hi))
    return thresholds, sorted(x for x in knots if -widths[i] <= x <= widths[i])


def rational_score(laws, widths, offset, i, choices):
    thresholds, knots = events(laws, widths, offset, i, choices)

    def values(x):
        return [cdf(laws[j], left-x) + 1 - cdf(laws[j], right-x)
                for j, (left, right) in zip(choices, thresholds, strict=True)]

    result = Q(0)
    starts = values(knots[0])
    for lo, hi in zip(knots, knots[1:]):
        ends = values(hi)
        slope = [b-a for a, b in zip(starts, ends, strict=True)]
        cuts = {Q(0), Q(1)}
        for a, b in combinations(range(len(choices)), 2):
            if (starts[a]-starts[b]) * (ends[a]-ends[b]) < 0:
                cuts.add((starts[b]-starts[a]) / (slope[a]-slope[b]))
        cuts = sorted(cuts)
        mass = (hi-lo) * density(laws[i], (hi+lo)/2)
        envelope = [max(a + x*b for a, b in zip(starts, slope, strict=True)) for x in cuts]
        result += mass * sum((b-a)*(u+v)/2 for a, b, u, v in
                             zip(cuts[:-1], cuts[1:], envelope[:-1], envelope[1:], strict=True))
        starts = ends
    return result


def numerical_score(laws, widths, offset, i, choices):
    thresholds, knots = events(laws, widths, offset, i, choices)
    factors = [[(float(lo), float(hi), float(p / (hi-lo))) for lo, hi, p in law] for law in laws]
    conditional = [(factors[j], float(lo), float(hi)) for j, (lo, hi) in zip(choices, thresholds, strict=True)]

    def integrand(x):
        middle = min(sum(h * max(0., min(b, hi-x) - max(a, lo-x)) for a, b, h in bandset)
                     for bandset, lo, hi in conditional)
        first_density = next((h for a, b, h in factors[i] if a <= x < b), 0.)
        return first_density * (1. - middle)

    edges = sorted(set(map(float, knots)))
    value, error, _, *warning = quad(integrand, edges[0], edges[-1], points=edges[1:-1],
                                    full_output=1, epsabs=1e-11, epsrel=1e-11,
                                    limit=max(200, 4*len(edges)))
    return value, error, warning[0] if warning else None


def evaluate(case):
    index, row, (offset, actions, status) = case
    if status != "eligible":
        return {"pair": row["pair"], "status": status}, {}
    widths = tuple(width for _, width, _ in actions)
    indices = tuple(range(len(actions)))
    names = row["action_ids"]
    all_seconds = tuple(tuple(j for j in indices if j != i) for i in indices)
    results, timings = {}, {}
    for number, arm in enumerate(ARMS):
        laws = tuple(law(arm, *action) for action in actions)
        started = perf_counter()
        orders = dominance(laws, widths)
        keep_first = maximal(indices, orders)
        screened_seconds = tuple(maximal(seconds, orders) for seconds in all_seconds)
        precompute = perf_counter() - started
        selections = {"full": all_seconds, "screened": screened_seconds}
        order = tuple(selections)
        if (index + number) % 2:
            order = order[::-1]
        scored, times = {}, {}
        try:
            for method in order:
                started = perf_counter()
                scored[method] = tuple(rational_score(laws, widths, offset, i, choices)
                                       for i, choices in enumerate(selections[method]))
                times[method] = perf_counter() - started
            full, screened = scored["full"], scored["screened"]
            numeric = [numerical_score(laws, widths, offset, i, choices)
                       for i, choices in enumerate(all_seconds)]
            errors = [abs(float(value)-a[0]) for value, a in zip(full, numeric, strict=True)]
            outcomes = [{"action": label, "score": str(full[i]), "screened_score": str(screened[i]),
                         "numerical": numeric[i][0], "integration_error": numeric[i][1],
                         "warning": numeric[i][2], "difference": errors[i],
                         "continuations_retained": [names[j] for j in screened_seconds[i]]}
                        for i, label in enumerate(names)]
            detail = {"actions": outcomes, "max_abs_difference": max(errors),
                      "relation_count": len(orders), "exact_screen_preserved_all_scores": full == screened,
                      "full_continuation_count": sum(map(len, all_seconds)),
                      "screened_continuation_count": sum(map(len, screened_seconds))}
            if full != screened or max(errors) > SCORE_ERROR or any(n[2] for n in numeric):
                results[arm] = {"status": "inconclusive", **detail}
                continue
            best = max(full)
            optimal = tuple(i for i in indices if full[i] == best)
            unsafe_value = max(full[i] for i in keep_first)
            unsafe_choice = next(i for i in keep_first if full[i] == unsafe_value)
            static_value = max(rational_score(laws, widths, offset, i, (j,)) for i, j in combinations(indices, 2))
            assert best >= static_value
            chain = all((i, j) in orders or (j, i) in orders for i, j in combinations(indices, 2))
            assert not chain or best == static_value
            results[arm] = {"status": "complete", **detail, "total_order": chain,
                            "optima": [names[i] for i in optimal], "unsafe_choice": names[unsafe_choice],
                            "unsafe_retained": [names[i] for i in keep_first],
                            "unsafe_optima_removed": len(set(optimal) - set(keep_first)),
                            "unsafe_loss": str(best-unsafe_value), "static_score": str(static_value),
                            "adaptive_gain": str(best-static_value)}
        except (ArithmeticError, ValueError, AssertionError) as issue:
            results[arm] = {"status": "failure", "type": type(issue).__name__, "message": str(issue)}
        timings[arm] = times | {"screen_precompute": precompute}
    return {"pair": row["pair"], "status": status, "arms": results}, timings


def summarize(cases):
    results = {}
    for arm in ARMS:
        all_rows = [row["arms"][arm] for row in cases if row["status"] == "eligible"]
        complete = [row for row in all_rows if row["status"] == "complete"]
        results[arm] = {
            "statuses": dict(Counter(row["status"] for row in all_rows)),
            "verified_scores": sum(len(row["actions"]) for row in complete),
            "largest_reference_difference": max((row["max_abs_difference"] for row in complete), default=None),
            "total_orders": sum(row["total_order"] for row in complete),
            "ties": sum(len(row["optima"]) > 1 for row in complete),
            "full_continuations": sum(row["full_continuation_count"] for row in complete),
            "screened_continuations": sum(row["screened_continuation_count"] for row in complete),
            "states_with_second_stage_exclusions": sum(
                row["full_continuation_count"] > row["screened_continuation_count"] for row in complete),
            "states_with_any_optimizer_removed": sum(row["unsafe_optima_removed"] > 0 for row in complete),
            "states_with_unsafe_choice_loss": sum(Q(row["unsafe_loss"]) > 0 for row in complete),
            "states_with_unsafe_tie_choice_change": sum(row["unsafe_choice"] != row["optima"][0]
                                                       and not Q(row["unsafe_loss"]) for row in complete),
            "maximum_unsafe_loss_pp": float(max((100*Q(row["unsafe_loss"]) for row in complete), default=Q(0))),
            "states_with_adaptive_gain": sum(Q(row["adaptive_gain"]) > 0 for row in complete),
            "maximum_adaptive_gain_pp": float(max((100*Q(row["adaptive_gain"]) for row in complete), default=Q(0))),
        }
    return {"case_statuses": dict(Counter(row["status"] for row in cases)), "arms": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run"))
    parser.add_argument("provider", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    registration, panel = register(args.provider.resolve())
    registration_path = args.output / "registration.json"
    if args.mode == "register":
        args.output.mkdir(exist_ok=False, parents=True)
        write(registration_path, registration)
        print(dict(Counter(row["status"] for row in registration["cases"])))
    else:
        assert registration == json.loads(registration_path.read_bytes()), "Registration mismatch"
        assert not (args.output / "results.json").exists(), "Results already exist"
        work = [(i, row, geometry) for i, (row, geometry) in
                enumerate(zip(registration["cases"], panel, strict=True))]
        results, times = [], []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, (row, timing) in enumerate(pool.map(evaluate, work), 1):
                results.append(row)
                times.append(timing)
                if i % 30 == 0:
                    print(f"Scored {i}/{len(work)} FCID development cases", flush=True)
        summary = summarize(results)
        write(args.output / "results.json", {"registration_sha256": digest(registration_path),
                                             "summary": summary, "cases": results})
        write(args.output / "timings.json", {"platform": platform.platform(), "workers": args.workers, "cases": times})
        print(json.dumps(summary, indent=2))
