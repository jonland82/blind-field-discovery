"""Compare teacher value and derivative errors, used only for post-search diagnosis."""
import json
import numpy as np
from numpy.polynomial import Chebyshev
from run_research import HERE, TASKS

results=[]
for noise,degree in [(0.,24),(.01,24),(.01,12)]:
    for seed in range(5):
        rng=np.random.default_rng(seed+42)
        x=rng.uniform(-1,1,256)
        rng.uniform(-1,1,192)
        z=np.linspace(-.9,.9,201)
        h=1e-4
        for task,truth in TASKS.items():
            q=Chebyshev.fit(x,truth(x)+rng.normal(0,noise,len(x)),degree,domain=[-1,1])
            slope=(truth(z+h)-truth(z-h))/(2*h)
            curvature=(truth(z+h)-2*truth(z)+truth(z-h))/h**2
            def rms(a):
                return float(np.sqrt(np.mean(a*a)))
            results.append(dict(noise=noise,degree=degree,seed=seed,task=task,
                value_error=rms(q(z)-truth(z)),scaled_slope_error=rms(.2*(q.deriv()(z)-slope)),
                scaled_curvature_error=rms(.02*(q.deriv(2)(z)-curvature))))
(HERE/"teacher_diagnostics.json").write_text(json.dumps(results,indent=2)+"\n")
