"""Recover the frozen FCID100 index from existing Stage 18 evidence."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path


PAIR_HASH = "d35ee9992c8ef71f6936bf4d5ea08fe905ad63efca4030683df4243cc7c8fb27"
RECIPE_HASH = "3689803e5ef099fd4831d1136dabba183bff5454fc998fa7d7b7da61cf766c56"
PAIR_COLUMNS = ("food_A", "food_B")


def pair_index(source: Path, index_column: str) -> dict[int, tuple[str, str]]:
    pairs = {}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {index_column, *PAIR_COLUMNS}.issubset(rows.fieldnames or []):
            raise ValueError(f"Missing FCID pair columns in {source.name}")
        for row in rows:
            index = int(row[index_column])
            pair = (row["food_A"], row["food_B"])
            if any(not code.isascii() or not code.isdecimal() for code in pair):
                raise ValueError(f"Invalid food code for pair {index} in {source.name}")
            if pairs.setdefault(index, pair) != pair:
                raise ValueError(f"Conflicting foods for pair {index} in {source.name}")
    if set(pairs) != set(range(100)):
        raise ValueError(f"Expected frozen pair IDs 0 through 99 in {source.name}")
    return pairs


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    for argument in ("action_table", "policy_table", "provider_recipes", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    actions = pair_index(args.action_table, "sample_index")
    policies = pair_index(args.policy_table, "pair_id")
    if actions != policies:
        raise ValueError("The two Stage 18 records disagree on pair identities or order")
    recipe_hash = sha256(args.provider_recipes.read_bytes()).hexdigest()
    if recipe_hash != RECIPE_HASH:
        raise ValueError("Provider recipe CSV differs from the frozen release")
    with args.provider_recipes.open(encoding="utf-8-sig", newline="") as stream:
        provider_codes = {row["Food_Code"] for row in csv.DictReader(stream)}
    requested_codes = {code for pair in actions.values() for code in pair}
    if not requested_codes <= provider_codes:
        raise ValueError("A frozen food code is missing from the verified provider CSV")
    payload = "sample_index,food_A,food_B\n" + "".join(
        f"{index},{food_a},{food_b}\n"
        for index, (food_a, food_b) in sorted(actions.items())
    )
    encoded = payload.encode("ascii")
    if sha256(encoded).hexdigest() != PAIR_HASH:
        raise ValueError("Recovered index SHA-256 differs from the frozen index")
    with args.output.open("xb") as stream:
        stream.write(encoded)
    print(json.dumps({
        "method": "Recover ordered pair identities from two historical output tables",
        "pairs": len(actions),
        "distinct_food_codes_verified": len(requested_codes),
        "pair_index_sha256": PAIR_HASH,
        "provider_recipes_sha256": recipe_hash,
        "historical_inputs_sha256": {
            path.name: sha256(path.read_bytes()).hexdigest()
            for path in (args.action_table, args.policy_table)
        },
    }, indent=2))


if __name__ == "__main__":
    main()
