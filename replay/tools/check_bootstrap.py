"""Sensitivity to the inherited seed field. Use the archived held-out outcomes."""
import json
import sys
from pathlib import Path
import numpy as np

base = Path(sys.argv[1]) / "results/current/coverage-followup/fcid-confirmation"
design = json.loads((base / "design.json").read_bytes())
rows = json.loads((base / "holdout_outcomes.json").read_bytes())
groups = np.asarray(design["categories"][48:])
assert design["bootstrap_seed"] == 27303
delta = np.asarray([r["exact_two_query"] for r in rows])-np.asarray([r["B4"] for r in rows])
assert delta.shape == (144,48) and delta.sum() == 1
cats, index = np.unique(groups, return_inverse=True)
assert len(cats) == 33
for seed, expected in [(27601,[-.24156345,.27878324]), (27303,[-.22788033,.27985075])]:
    rng = np.random.default_rng(seed)
    g = rng.integers(33, size=(5000,33))
    w = rng.integers(48, size=(5000,48))
    multiplicities = np.asarray([np.bincount(x,minlength=33) for x in g])[:,index]
    by_world = (multiplicities@delta)/multiplicities.sum(axis=1)[:,None]
    draws = np.take_along_axis(by_world,w,axis=1).mean(axis=1)*100
    limits = np.percentile(draws,[2.5,97.5])
    np.testing.assert_allclose(limits,expected,atol=1e-8,rtol=0)
    print(seed, "difference in pp", delta.mean()*100, "95% limits in pp",limits)
