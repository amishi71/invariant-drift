#!/usr/bin/env python3
"""Writes requirements.txt with the versions installed in the current environment (run it in the virtual environment
used for the results). PyROOT, used only to rebuild the JetHT cache, is not included (see docs/REPRODUCE.md).
  python3 scripts/pin_requirements.py"""
import platform
from importlib import metadata

PKGS = ["numpy", "scipy", "torch", "river", "uproot", "awkward", "matplotlib", "pyarrow", "huggingface-hub",
        "datasets", "pytest"]
lines = [f"# Tested with Python {platform.python_version()} on {platform.system()} {platform.machine()}.",
         "# Regenerate with: python3 scripts/pin_requirements.py (inside the environment used for the results)."]
for name in PKGS:
    try:
        lines.append(f"{name}=={metadata.version(name)}")
    except metadata.PackageNotFoundError:
        lines.append(name)
        print(f"WARNING: {name} is not installed here; written without a pin")
open("requirements.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
