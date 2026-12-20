"""Rebuild the frozen FCID100 pair index from the two versioned provider files."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random

import pandas as pd

from recover_frozen_fcid_pair_index import PAIR_HASH, RECIPE_HASH


WORKBOOK_HASH = "a2e0c8a609c88e96d679799666c37e678b75f60050cdc2eeb3e8b2498e9d4759"
SEED = 20261122


def regenerate(recipes_path: Path, workbook_path: Path, output: Path) -> None:
    for path, expected in ((recipes_path, RECIPE_HASH), (workbook_path, WORKBOOK_HASH)):
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected provider file version: {path.name}")

    recipes = pd.read_csv(recipes_path, dtype={"Food_Code": str})
    factors = pd.read_excel(workbook_path, sheet_name="FCID linkages", skiprows=2)
    factor_codes = set(
        pd.to_numeric(
            factors.loc[pd.to_numeric(factors["CO2 eq / kg"], errors="coerce").notna(), "FCID_Code"],
            errors="coerce",
        ).dropna().astype(int)
    )
    positive = recipes.loc[
        recipes["Mod_Code"].eq(0)
        & recipes["WWEIA_0510_IND"].eq(1)
        & recipes["Commodity_Weight"].gt(0)
    ]
    groups = defaultdict(list)
    for food, rows in positive.groupby("Food_Code", sort=True):
        if rows["FCID_Code"].isna().any():
            continue
        codes = set(rows["FCID_Code"].astype(int))
        if 4 <= len(codes) <= 12 and codes <= factor_codes and 95 <= rows["Commodity_Weight"].sum() <= 105:
            groups[food[:3]].append(food)

    panel = []
    group_sampler = Random(SEED)
    for _, foods in sorted(groups.items()):
        candidates = list(combinations(foods, 2))
        if len(candidates) > 60:
            candidates = group_sampler.sample(candidates, 60)
        panel.extend(candidates)
    if len(panel) != 3310:
        raise ValueError(f"Expected 3,310 candidate pairs, obtained {len(panel)}")
    panel.sort()
    sampled = Random(SEED).sample(panel, 100)
    encoded = ("sample_index,food_A,food_B\n" + "".join(
        f"{index},{food_a},{food_b}\n" for index, (food_a, food_b) in enumerate(sampled)
    )).encode("ascii")
    if sha256(encoded).hexdigest() != PAIR_HASH:
        raise ValueError("Regenerated pairs or ordering differ from the frozen FCID100 index")
    with output.open("xb") as stream:
        stream.write(encoded)
    print(f"3,310 parent pairs, 100 frozen pairs, SHA-256 {PAIR_HASH}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("recipes", type=Path)
    parser.add_argument("datafield", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    regenerate(args.recipes, args.datafield, args.output)
