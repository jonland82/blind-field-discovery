"""Build the theorem note's retained numerical summaries and source manifest."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
r=json.loads((HERE/"results.json").read_text())["summary"]
learned=json.loads((HERE/"learned_results.json").read_text())["summary"]
text=(
    f'The blockwise certificate certified {r["certified"]:,} selections with zero failures. '
    f'Including coefficient compatibility certified {r["exact_certified"]:,}, also with zero failures. '
    f'Derivatives supplied certificates for {r["new_certificates"]} teachers without a value-only certificate. '
    f'Some tested positive weight corrected a value-only mistake for {r["rescued_teachers"]} teachers. '
    f'For {r["teachers_derivatives_can_hurt"]} teachers, some positive weight reversed an initially correct selection. '
    'These last counts describe existence on a target-aware weight sweep.\n\n'
    'A second check fits actual Chebyshev teachers to noisy Nguyen-6 observations. '
    'Forty teachers combine 64 readings with degree 12 or 256 readings with degree 24, '
    'four noise levels and five seeds. The target support is the sine pair used in the earlier research. '
    'We exhaustively compare 28 two-term supports from eight elementary features, each with a fitted intercept. '
    f'Across {learned["fits"]:,} selections, the joint-distance certificate held in {learned["certified"]:,} '
    'and none selected a wrong support.\n\n'
    r'\begin{figure}[ht]\centering\includegraphics[width=\linewidth]{thresholds.pdf}'
    r'\caption{Sharp fixed-formula transitions. The rival-minus-target loss is positive when the true formula wins. '
    r'The helpful example crosses at $5/36$, while the harmful example crosses at $0.4$. '
    r'These are analytically constructed examples, not learned-noise performance curves.}\end{figure}'+'\n')
(HERE/"threshold_counts.tex").write_text(text)
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
fig,axes=plt.subplots(1,2,figsize=(8,2.7),layout="constrained")
x=np.linspace(0,1,301)
for ax,y,c,title in [(axes[0],-.5+3.6*x,5/36,"Reliable slopes restore selection"),
                      (axes[1],.8-2*x,.4,"Unreliable slopes reverse selection")]:
    ax.plot(x,y,lw=2,color="#21618c")
    ax.axhline(0,color=".5",lw=.8)
    ax.axvline(c,color="#c65c28",ls="--",lw=1)
    ax.set(xlabel="Derivative weight",ylabel="Rival loss - target loss",title=title)
fig.savefig(HERE/"thresholds.pdf",bbox_inches="tight")
fig.savefig(HERE/"thresholds.png",dpi=160,bbox_inches="tight")
plt.close(fig)
sources=list(HERE.glob("*.py"))+[HERE/"results.json",HERE/"learned_results.json",HERE/"theorem.tex"]
(HERE/"manifest.json").write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2)+"\n")
