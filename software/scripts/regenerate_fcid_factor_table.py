"""Regenerate the frozen FCID factor table from its provider inputs and pair index."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd


def regenerate(recipe_path, workbook_path, pair_path, output):
    actions = pd.read_csv(pair_path, dtype={"food_A": str, "food_B": str})
    needed = set(actions["food_A"]) | set(actions["food_B"])
    recipes = pd.read_csv(recipe_path, dtype={"Food_Code": str})
    required = recipes.loc[
        recipes["Food_Code"].isin(needed)
        & recipes["Mod_Code"].eq(0)
        & recipes["WWEIA_0510_IND"].eq(1)
        & recipes["Commodity_Weight"].gt(0)
    ]
    if set(required["Food_Code"]) != needed:
        raise ValueError("Frozen pair index contains recipes missing from the provider file")
    codes = sorted(pd.to_numeric(required["FCID_Code"], errors="raise").astype(int).unique())

    table = pd.read_excel(workbook_path, sheet_name="FCID linkages", skiprows=2)
    mean = "CO2 eq / kg"
    spread = "scaled SD (group SD*food mean/group mean).1"
    for column in ("FCID_Code", mean, spread):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    factors = table.dropna(subset=["FCID_Code", mean]).drop_duplicates("FCID_Code")
    selected = factors.set_index("FCID_Code").loc[codes, [mean, spread]].reset_index(drop=True)
    selected.columns = ["mean", "scaled_sd"]
    selected.insert(0, "code", codes)
    selected["fallback_25pct"] = ~np.isfinite(selected["scaled_sd"])
    selected["sd_to_mean"] = selected["scaled_sd"] / selected["mean"]
    with output.open("x", encoding="utf-8", newline="") as stream:
        selected.to_csv(stream, index=False, lineterminator="\r\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("recipe_csv", "datafield_workbook", "pair_index", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    regenerate(args.recipe_csv, args.datafield_workbook, args.pair_index, args.output)
