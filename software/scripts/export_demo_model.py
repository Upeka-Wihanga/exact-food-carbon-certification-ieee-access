"""Export the frozen disclosure model as standalone CPU inference code."""

from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from catboost import CatBoostRegressor, Pool
import numpy as np

import learn_full_share as source
from food_carbon_cert.data import sha256_file


def export(folder, output):
    training = source.pilot.read(folder / "training.json")
    selected = training["candidates"][training["selected"]]
    model_file = folder / selected["file"]
    if sha256_file(model_file) != selected["sha256"]:
        raise ValueError("saved model hash differs from the training receipt")
    protocol, known, development, _ = source.register()
    features = [source.features(known[code]) for code in protocol["training_ids"]]
    model = CatBoostRegressor().load_model(str(model_file))
    model.save_model(str(output), format="python", pool=Pool(features, cat_features=[0, 1, 2]))
    specification = spec_from_file_location("standalone_disclosure_model", output)
    exported = module_from_spec(specification)
    specification.loader.exec_module(exported)
    checks = [source.features(food) for _, _, state in development for food in (state.food_a, state.food_b)]
    checks.append(["unknown", "new-a", "new-b", 2, 1, .5, 1., .5])
    expected = model.predict(checks)
    predictions = [exported.apply_catboost_model(row[3:], row[:3]) for row in checks]
    max_error = max(abs(np.array(predictions) - expected))
    if max_error > 1e-9:
        raise AssertionError("exported model predictions changed")
    print(f"Checked {len(checks)} predictions. Maximum error {max_error:.3g}.")
    print(f"Export SHA-256 {sha256_file(output)}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("training_folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.training_folder, args.output)
