"""Check sharp fixed-formula and refitted-support derivative reliability thresholds."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def residual(matrix,target):
    return target-matrix@np.linalg.lstsq(matrix,target,rcond=None)[0]


def run():
    weights=np.r_[0.,np.geomspace(1e-4,1e3,50)]
    x=np.linspace(-.9,.9,12)
    n=len(x)
    h=.2
    target=np.sin(x)/np.sqrt(n)
    derivative=h*np.cos(x)/np.sqrt(n)
    features=[np.sin(x),x,np.sin(2*x),np.exp(x),x*x]
    derivatives=[np.cos(x),np.ones(n),2*np.cos(2*x),np.exp(x),2*x]
    matrices=[np.column_stack([np.ones(n),a])/np.sqrt(n) for a in features]
    gradients=[h*np.column_stack([np.zeros(n),a])/np.sqrt(n) for a in derivatives]
    value_gap=np.array([np.linalg.norm(residual(a,target)) for a in matrices[1:]])
    slope_gap=np.array([np.linalg.norm(residual(a,derivative)) for a in gradients[1:]])
    rng=np.random.default_rng(173)
    records=[]
    for frequency in (.25,1.,3.,10.,30.):
        for amplitude in (.002,.005,.01,.02,.05,.1):
            for rep in range(20):
                phase=rng.uniform(-np.pi,np.pi)
                error=amplitude*np.sin(frequency*x+phase)/np.sqrt(n)
                slope_error=h*amplitude*frequency*np.cos(frequency*x+phase)/np.sqrt(n)
                teacher=target+error
                teacher_slope=derivative+slope_error
                eta0,eta1=np.linalg.norm(error),np.linalg.norm(slope_error)
                margin0=value_gap**2-4*eta0**2
                margin1=slope_gap**2-4*eta1**2
                for weight in weights:
                    stacked_target=np.r_[teacher,np.sqrt(weight)*teacher_slope]
                    losses=[]
                    clean_distances=[]
                    compatibility=[]
                    for a,d in zip(matrices,gradients):
                        stacked=np.vstack([a,np.sqrt(weight)*d])
                        losses.append(float(np.linalg.norm(residual(stacked,stacked_target))**2))
                        clean_distances.append(float(np.linalg.norm(residual(stacked,np.r_[target,np.sqrt(weight)*derivative]))))
                        # Complete the square with independently fitted block coefficients.
                        beta0=np.linalg.lstsq(a,target,rcond=None)[0]
                        beta1=np.linalg.lstsq(d,derivative,rcond=None)[0]
                        G0=a.T@a
                        G1=d.T@d
                        Q=G0-G0@np.linalg.solve(G0+weight*G1,G0)
                        contribution=float((beta0-beta1)@Q@(beta0-beta1))
                        separated=np.linalg.norm(residual(a,target))**2+weight*np.linalg.norm(residual(d,derivative))**2
                        assert np.isclose(clean_distances[-1]**2,separated+contribution,atol=1e-10)
                        compatibility.append(contribution)
                    bound_margin=float(np.min(margin0+weight*margin1))
                    certified=bound_margin>1e-12
                    winner=int(np.argmin(losses))
                    exact_certified=min(clean_distances[1:])**2>4*(eta0**2+weight*eta1**2)+1e-12
                    assert not exact_certified or winner==0
                    assert not certified or winner==0, "Certificate violated"
                    for j in range(1,len(matrices)):
                        assert clean_distances[j]**2+1e-12>=value_gap[j-1]**2+weight*slope_gap[j-1]**2
                    records.append(dict(frequency=frequency,amplitude=amplitude,rep=rep,
                        weight=float(weight),eta0=float(eta0),eta1=float(eta1),
                        certified=bool(certified),exact_certified=bool(exact_certified),correct=winner==0,margin=bound_margin,winner=winner))
    paired=[]
    for group in np.array(records,dtype=object).reshape(-1,len(weights)):
        base=group[0]
        paired.append(dict(value_certified=base["certified"],value_correct=base["correct"],
            some_derivative_certified=any(z["certified"] for z in group[1:]),
            some_derivative_correct=any(z["correct"] for z in group[1:]),
            derivative_can_hurt=base["correct"] and any(not z["correct"] for z in group[1:])))
    summary=dict(teachers=len(paired),fits=len(records),certified=sum(z["certified"] for z in records),
        exact_certified=sum(z["exact_certified"] for z in records),
        exact_certified_failures=sum(z["exact_certified"] and not z["correct"] for z in records),
        certified_failures=sum(z["certified"] and not z["correct"] for z in records),
        correct_uncertified=sum(z["correct"] and not z["certified"] for z in records),
        new_certificates=sum(not z["value_certified"] and z["some_derivative_certified"] for z in paired),
        rescued_teachers=sum(not z["value_correct"] and z["some_derivative_correct"] for z in paired),
        teachers_derivatives_can_hurt=sum(z["derivative_can_hurt"] for z in paired),
        value_gap=value_gap.tolist(),scaled_derivative_gap=slope_gap.tolist())
    # Sharp scalar examples at one anchor. True t=0; rival g=1+2x.
    sharp=[]
    for name,e0,e1,critical in [("help",.75,.1,5/36),("hurt",.1,1.5,.4)]:
        for weight in [0.,critical*.99,critical*1.01,1.]:
            margin=1-2*e0+weight*(4-4*e1)
            losses=[e0*e0+weight*e1*e1,(1-e0)**2+weight*(2-e1)**2]
            assert np.isclose(losses[1]-losses[0],margin)
            sharp.append(dict(case=name,weight=weight,threshold=critical,margin=margin,
                              correct=bool(losses[0]<losses[1])))
    return dict(summary=summary,sharp=sharp,records=records)


if __name__=="__main__":
    result=run()
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["summary"],indent=2))
    print(json.dumps(result["sharp"],indent=2))
