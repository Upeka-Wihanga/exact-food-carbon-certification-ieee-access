from pathlib import Path
import runpy
import sys

import audit_fcid_two_query as audit

compact, factors, folder = (Path(arg).resolve() for arg in sys.argv[1:])
folder.mkdir(exist_ok=True)
audit.INPUTS = audit.INPUTS[0], compact, factors
registration = folder / "registration.json"
scores = folder / "scores.json"
audit.register(registration)
audit.audit(scores, registration)
for module, name in [
    ("verify_fcid_enclosures", "independent_enclosures.json"),
    ("refine_fcid_losses", "refined_losses.json"),
]:
    sys.argv = [module, str(scores), str(folder / name)]
    runpy.run_module(module, run_name="__main__")
