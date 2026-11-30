"""Rebuild explanatory and empirical figures without raw sensor data."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / "experiments/magnetic_mapping"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.titleweight": "bold"})
BLUE, ORANGE, GREEN = "#21618c", "#c65c28", "#26816a"


def save(fig, name):
    fig.savefig(HERE / (name+".pdf"), bbox_inches="tight")
    fig.savefig(HERE / (name+".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


# Explicitly illustrative residuals; both vanish at the anchor.
fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.8), layout="constrained")
t = np.linspace(-.9, .9, 301)
for ax, y, title, formula in [
    (axes[0], t, "Center agreement hides slope", r"$r(t)=t$"),
    (axes[1], t*t, "Slope agreement hides curvature", r"$r(t)=t^2$")]:
    ax.plot(t, y, color=BLUE, lw=2.2, label=formula)
    ax.axhline(0, color=".6", lw=.8)
    ax.scatter([0], [0], color="black", s=24, zorder=4)
    h=.6
    ax.scatter([-h,h], [(-h if title.startswith("Center") else h*h),
                         (h if title.startswith("Center") else h*h)],
               color=ORANGE, s=42, zorder=5)
    ax.set(title=title, xlabel="Offset along chosen direction", ylabel="Residual  g - f")
    ax.legend(frameon=False, loc="upper left")
    ax.set_xticks([-.6,0,.6], [r"$-h$",r"$0$",r"$+h$"])
axes[2].axis("off")
axes[2].text(.02,.96,"Two queries constrain both", weight="bold", va="top")
axes[2].text(.02,.72,r"Mean:  $(r_+ + r_-)/2$", color=BLUE)
axes[2].text(.02,.48,r"Change:  $(r_+ - r_-)/2$", color=ORANGE)
axes[2].text(.02,.18,"Query offline\nSelect terms and refit\nDeploy the shorter expression", linespacing=1.6)
save(fig,"query_story")

# Analytic example r(t)=1+t+t^2. Pair loss = 1+3h^2+h^4.
h=np.geomspace(.008,.4,160)
fig, ax=plt.subplots(figsize=(6.4,2.8),layout="constrained")
ax.loglog(h,2*h*h+h**4, color=ORANGE,lw=2.2,label="Value + slope approximation")
ax.loglog(h,h**4,color=BLUE,lw=2.2,label="Curvature-corrected approximation")
ax.set(xlabel="Query step h",ylabel="Absolute error in paired loss",
       title=r"Curvature restores the missing second-order contribution")
ax.legend(frameon=False)
ax.grid(which="major",alpha=.18)
save(fig,"taylor_loss")

def aggregate(trials,key,ids):
    return np.sqrt(np.mean([trials[str(i)][key]**2 for i in ids]))

directional=json.loads((EXP/"directional_results.json").read_text())
compression=json.loads((EXP/"compression_results.json").read_text())
fig, axes=plt.subplots(1,3,figsize=(10.4,3.1),layout="constrained")
colors=[BLUE,ORANGE,GREEN]
for color,(sensor,methods) in zip(colors,directional.items()):
    y=[]
    for method in ["values","both_axes","tangent","curvature","nearby"]:
        y.append(aggregate(methods[method]["trials"],"fidelity",[4,5]) /
                 aggregate(methods["values"]["trials"],"fidelity",[4,5]))
    axes[0].plot(range(5),y,"o-",color=color,label=sensor.capitalize(),ms=4)
axes[0].set_xticks(range(5),["Center","Axes","Travel","Curve","Pair"],rotation=35,ha="right")
axes[0].set(title="Query choice at 64 terms",ylabel="Fidelity RMSE / center baseline",ylim=(.7,1.14))
axes[0].axhline(1,color=".6",lw=.8,ls="--")
axes[0].legend(frameon=False,fontsize=8)

for color,(sensor,record) in zip(colors,compression.items()):
    methods=record["methods"]
    for method,marker in [("values","o"),("taylor","^")]:
        trials=methods[method]["runs"]
        base=methods["values"]["runs"]
        axes[1].scatter(aggregate(trials,"fidelity",[4,5])/aggregate(base,"fidelity",[4,5]),
                        aggregate(trials,"target",[4,5])/aggregate(base,"target",[4,5]),
                        color=color,marker=marker,s=45)
axes[1].set(title="Fidelity and accuracy differ",xlabel="Fidelity RMSE / value fit",ylabel="Sensor RMSE / value fit")
axes[1].axhline(1,color=".6",ls="--",lw=.8)
axes[1].plot([],[],"o",color=".4",label="Values")
axes[1].plot([],[],"^",color=".4",label="Values + slopes")
axes[1].legend(frameon=False,fontsize=8)
for i,(color,(sensor,record)) in enumerate(zip(colors,compression.items())):
    m=record["methods"]
    speed=m["teacher"]["microseconds"]["128"]/m["taylor"]["microseconds"]["128"]
    axes[2].barh(i,speed,color=color,height=.55)
    axes[2].text(speed+.03,i,f"{speed:.2f}x",va="center",fontsize=9)
axes[2].set_yticks(range(3),[s.capitalize() for s in compression])
axes[2].set(title="384 to 128 terms",xlabel="Batch speedup over original",xlim=(0,3.5))
axes[2].axvline(1,color=".5",ls="--",lw=.8)
save(fig,"experiment_story")
