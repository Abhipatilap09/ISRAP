"""Rebuild the data figures of the paper (Figs. 2-18) into figures/ (about 5 minutes on a laptop, no GPU).
    python scripts/make_figures.py
Steps, in this order (the order matters):
  1. scripts/figures/eda_relabelled.py    EDA figures and tables          -> results/eda/
  2. scripts/figures/new_figures.py       screening, peaks, scatter, gaps -> results/eda/
  3. scripts/figures/collect_figures.py   Figs. 17-18 from the committed results, copy all figures -> figures/
  4. scripts/figures/feedback_figures.py  supplementary flowchart and gap-weather figures -> figures/
  5. scripts/analysis/correlations.py     Table 6 and Fig. 14 (conditional correlations) -> results/correlations/
  6. keep in figures/ only the 18 files used by the paper (see PAPER_FIGURES below and the table in README.md)
Set FIG_DIR / EDA_OUT_DIR to write somewhere else (e.g. to compare with the committed figures).
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG = Path(os.environ.get("FIG_DIR") or ROOT / "figures").resolve()
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}           # the scripts print µ, ±, ≥ (Windows consoles default to cp1252)

# paper figure number : file name (the names used in the LaTeX source)
# Fig. 1 (conceptual framework) is a drawing, not made from data: it is committed as is and never rebuilt.
PAPER_FIGURES = {
    1: "conceptual_figure_v2.png",
    2: "fig01_study_area.png", 3: "fig04_pm25_pdf.png", 4: "fig03a_screening.png", 5: "fig10_diurnal_seasonal.png",
    6: "fig11_autocorrelation.png", 7: "fig12_station_agreement.png", 8: "fig13_neighbour_vs_interpolation.png",
    9: "fig05_weather_pdf.png", 10: "fig14_pollution_roses.png", 11: "fig15_urban_outflow.png",
    12: "fig16_correlation_matrix.png", 13: "fig17_correlation_by_hour.png", 14: "fig_C_conditional.png",
    15: "fig06_peaks_timing.png", 16: "fig09_missing_timing.png", 17: "fig18_mae_by_gap.png",
    18: "fig19_longest_gap.png",
}

for step in ["figures/eda_relabelled", "figures/new_figures", "figures/collect_figures", "figures/feedback_figures",
             "analysis/correlations"]:
    print(f"\n=== {step}", flush=True)
    subprocess.run([sys.executable, str(HERE / f"{step}.py")], check=True, env=ENV)

shutil.copyfile(ROOT / "results" / "correlations" / "fig_C_conditional.png", FIG / "fig_C_conditional.png")
for f in FIG.glob("*.png"):                                  # figures made by the pipeline but not used in the paper
    if f.name not in PAPER_FIGURES.values():
        f.unlink()
missing = [n for n in PAPER_FIGURES.values() if not (FIG / n).exists()]
print("\nall figures written" if not missing else f"\nMISSING: {missing}")
