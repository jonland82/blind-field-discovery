"""Check the refitted-support certificate on learned Nguyen-6 polynomial teachers."""
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from numpy.polynomial import Chebyshev
from run_threshold import residual

HERE=Path(__file__).resolve().parent


def run():
    x=np.linspace(-.9,.9,12)
    s=np.sqrt(len(x))
    target=(np.sin(x)+np.sin(x+x*x))/s
    slope=.2*(np.cos(x)+(1+2*x)*np.cos(x+x*x))/s
    features=np.column_stack([np.sin(x),np.sin(x+x*x),x,x*x,x**3,np.exp(x),np.cos(x),np.sin(2*x)])/s
    derivatives=.2*np.column_stack([np.cos(x),(1+2*x)*np.cos(x+x*x),np.ones_like(x),2*x,3*x*x,np.exp(x),-np.sin(x),2*np.cos(2*x)])/s
    supports=list(combinations(range(8),2))
    matrices=[np.column_stack([np.ones(len(x))/s,features[:,ix]]) for ix in supports]
    gradients=[np.column_stack([np.zeros(len(x)),derivatives[:,ix]]) for ix in supports]
    weights=np.r_[0.,np.geomspace(1e-4,1e3,50)]
    clean=np.r_[target,slope]
    distances=[]
    for weight in weights:
        distances.append([np.linalg.norm(residual(np.vstack([a,np.sqrt(weight)*d]),
                        np.r_[target,np.sqrt(weight)*slope])) for a,d in zip(matrices,gradients)])
    records=[]
    for n,degree in [(64,12),(256,24)]:
        for noise in (0.,.001,.01,.05):
            for seed in range(5):
                rng=np.random.default_rng(seed+42)
                train=rng.uniform(-1,1,n)
                y=np.sin(train)+np.sin(train+train*train)+rng.normal(0,noise,n)
                q=Chebyshev.fit(train,y,degree,domain=[-1,1])
                value=q(x)/s
                gradient=.2*q.deriv()(x)/s
                eta0=np.linalg.norm(value-target)
                eta1=np.linalg.norm(gradient-slope)
                for k,weight in enumerate(weights):
                    teacher=np.r_[value,np.sqrt(weight)*gradient]
                    losses=[np.linalg.norm(residual(np.vstack([a,np.sqrt(weight)*d]),teacher))**2
                            for a,d in zip(matrices,gradients)]
                    correct=int(np.argmin(losses))==0
                    certified=min(distances[k][1:])>2*np.sqrt(eta0*eta0+weight*eta1*eta1)+1e-12
                    assert not certified or correct
                    records.append(dict(n=n,degree=degree,noise=noise,seed=seed,weight=float(weight),
                                         eta0=float(eta0),eta1=float(eta1),certified=bool(certified),correct=correct))
    return dict(summary=dict(teachers=40,fits=len(records),supports=len(supports),
                    certified=sum(r["certified"] for r in records),
                    certified_failures=sum(r["certified"] and not r["correct"] for r in records)),
                records=records)


if __name__=="__main__":
    result=run()
    (HERE/"learned_results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["summary"],indent=2))
