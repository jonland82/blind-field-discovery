"""Build the manuscript's numeric tables from retained benchmark outputs."""
import shutil
import subprocess
import sys
import hashlib
import json
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments/magnetic_mapping"
PILOT = EXP / "field_compression"
paths = [EXP/"compression_results.json", EXP/"directional_results.json", PILOT/"pilot_results.json"]
compression, directional, pilot = [json.loads(p.read_text()) for p in paths]


def pooled(trials, key, ids):
    return sqrt(sum(trials[str(i)][key]**2 for i in ids)/len(ids))


def table(name, rows):
    (HERE/name).write_text("".join(" & ".join(r) + r" \\" + "\n" for r in rows))


table("pilot.tex", [[n, *[str(len(r[m]["terms"])) for m in ("values", "slopes")],
                     *[f'{r[m]["rmse"]:.5f}' for m in ("values", "slopes")]] for n,r in pilot.items()])
rows = []
for s, record in compression.items():
    m = record["methods"]
    speed = m["teacher"]["microseconds"]["128"]/m["taylor"]["microseconds"]["128"]
    rows.append([s.capitalize(), *[f'{pooled(m[k]["runs"], "fidelity", [4,5]):.3f}' for k in ("values","taylor","prune")],
                 *[f'{pooled(m[k]["runs"], "target", [4,5]):.3f}' for k in ("values","taylor")], f"{speed:.2f}"])
table("compression.tex", rows)
rows = []
for s, methods in directional.items():
    for label, ids in [("Stable", [4,5]), ("Changed", [6,7,8,9])]:
        rows.append([s.capitalize(), label, *[f'{pooled(methods[k]["trials"], "fidelity", ids):.3f}'
            for k in ("values","both_axes","tangent","curvature","nearby")]])
table("directional.tex", rows)

import numpy as np
research = ROOT / "experiments/symbolic_compression"
symbolic = json.loads((research/"results.json").read_text())
diagnostics = json.loads((research/"teacher_diagnostics.json").read_text())
rows = []
for degree in (24, 12):
    group = [r for r in symbolic if r["noise"] == .01 and r["degree"] == degree]
    for method, baseline, label in (("taylor1","values24","Values + slopes"),
                                    ("taylor2","values36","Values + slopes + curvature")):
        reference = {(r["task"],r["seed"]):r["rmse"] for r in group if r["method"] == baseline}
        ratios = [r["rmse"]/reference[r["task"],r["seed"]] for r in group if r["method"] == method]
        rows.append([f"Degree {degree}",label,f"{np.median(ratios):.2f}",str(sum(v<1 for v in ratios))])
table("symbolic_comparison.tex", rows)
rows = []
for degree in (24,12):
    group=[r for r in diagnostics if r["noise"]==.01 and r["degree"]==degree]
    rows.append([f"Degree {degree}",*[f'{np.median([r[k] for r in group]):.5f}' for k in
        ("value_error","scaled_slope_error","scaled_curvature_error")]])
table("teacher_errors.tex",rows)
paths += [research/"results.json",research/"teacher_diagnostics.json",research/"metadata.json"]
threshold = research/"derivative_threshold"
subprocess.run([sys.executable, str(threshold/"build_note.py")], check=True)
controlled = json.loads((threshold/"results.json").read_text())["summary"]
learned = json.loads((threshold/"learned_results.json").read_text())["summary"]
table("threshold_summary.tex", [
    ["Controlled, blockwise",f'{controlled["fits"]:,}',f'{controlled["certified"]:,}',str(controlled["certified_failures"])],
    ["Controlled, joint distance",f'{controlled["fits"]:,}',f'{controlled["exact_certified"]:,}',str(controlled["exact_certified_failures"])],
    ["Learned Nguyen-6",f'{learned["fits"]:,}',f'{learned["certified"]:,}',str(learned["certified_failures"])]])
shutil.copyfile(threshold/"thresholds.pdf", HERE/"thresholds.pdf")
shutil.copyfile(threshold/"thresholds.png", HERE/"thresholds.png")
paths += [threshold/"results.json",threshold/"learned_results.json",threshold/"theorem.tex"]
subprocess.run([sys.executable, str(HERE/"build_figures.py")], check=True)
sources = [PILOT/"invensense_pair64_formula.json", HERE/"build_figures.py"] + paths + [EXP/name for name in ("run_compression.py","run_directional.py","models.py","run_experiment.py","fetch_data.py")]
sources += list(research.glob("*.py")) + list(threshold.glob("*.py"))
sources += [PILOT/"run_pilot.py", Path(__file__).resolve()]
manifest = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
(HERE/"asset_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
