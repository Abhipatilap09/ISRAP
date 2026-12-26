"""EDA figures and tables with the paper's station labels (Station 1/2/3 instead of AQS site numbers).
    python scripts/figures/eda_relabelled.py
Runs the EDA plotting code unchanged, except that every text matplotlib draws passes through src/labels.relabel():
  1. src/eda_figures.py (figures and T_v2_*.csv tables)
  2. notebooks/00_interpolation_error_unscreened.ipynb (its T6 table feeds fig13_neighbour_vs_interpolation.png, paper Fig. 8)
  3. notebooks/01-04 (missing data, temporal patterns, station relationships, wind and dispersion)
All outputs go to results/eda/.
"""
import json
import os
import re
import runpy
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import labels  # noqa: E402

labels.patch()

runpy.run_path(str(ROOT / "src" / "eda_figures.py"), run_name="__eda__")
plt.close("all")
print("eda_figures done")

for nb in ["00_interpolation_error_unscreened", "01_missing_data", "02_temporal_patterns", "03_station_relationships",
           "04_wind_dispersion"]:
    cells = json.load(open(ROOT / "notebooks" / f"{nb}.ipynb", encoding="utf-8"))["cells"]
    code = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    code = re.sub(r"^\s*[%!].*$", "", code, flags=re.M)                  # notebook magics
    code = code.replace("plt.show()", "plt.close('all')")
    cwd = os.getcwd(); os.chdir(ROOT / "notebooks")                       # notebooks find the repository root from here
    exec(compile(code, f"{nb}.ipynb", "exec"), {"__name__": "__nb__", "display": print})
    os.chdir(cwd)
    plt.close("all")
    print(nb, "done")
