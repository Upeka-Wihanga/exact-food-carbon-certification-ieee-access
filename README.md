# Exact Scoring and Adaptive Query Limits for Robust Food Carbon Certification

This private companion preview contains the project software, a Windows desktop demonstration and a synthetic worked example for checking a saved ranking. The tagged journal replay release is pending approval.

## Run the desktop demonstration

Use Python 3.12 with Tcl/Tk on Windows. Install the pinned dependencies in requirements-windows.lock into a virtual environment. Open the desktop and try the bundled synthetic recipe pair.

    python -m pip install -r requirements-windows.lock
    python -m app

To produce a proof with uniform scoring, enter an oats factor of 2.2 and an oat share of 0.95 when prompted. Save the evidence from the app.

## Verify the supplied synthetic evidence

    python -m app --verify-evidence examples/verified-recipe-comparison.json

The command checks the ranking under the supplied observations and declared model. See SOURCE-PREVIEW.json for the exact source and file hashes. The software license is in LICENSE.
