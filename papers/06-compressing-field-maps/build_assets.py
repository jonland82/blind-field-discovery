"""Build the manuscript's numeric tables from retained benchmark outputs."""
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
subprocess.run([sys.executable, str(HERE/"build_figures.py")], check=True)
sources = [HERE/"build_figures.py"] + paths + [EXP/name for name in ("run_compression.py","run_directional.py","models.py","run_experiment.py","fetch_data.py")]
sources += [PILOT/"run_pilot.py", Path(__file__).resolve()]
manifest = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
(HERE/"asset_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
