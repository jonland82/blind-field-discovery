"""Elementary-expression search against learned polynomials, with derivative ablations."""
import json
from pathlib import Path
from time import perf_counter
from timeit import repeat

import numpy as np
from numpy.polynomial import Chebyshev
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
SEEDS = range(5)
NOISE = .01
DEGREE = 24
METHODS = ("values12","values24","values36","taylor1","taylor2")
TASKS = {
    "Nguyen-1": lambda x:x+x*x+x**3,
    "Nguyen-5": lambda x:np.sin(x*x)*np.cos(x)-1,
    "Nguyen-6": lambda x:np.sin(x)+np.sin(x+x*x),
    "exp_polynomial": lambda x:np.exp(x)+x*x,
    "damped_sine": lambda x:np.exp(-x)*np.sin(x),
    "sine_product": lambda x:x*np.sin(x),
    "rational_outside_grammar": lambda x:1/(1+4*x*x),
    "oscillatory_outside_budget": lambda x:np.sin(7*x)+.2*x,
}


def grammar():
    levels = {1: [("x",)]}
    for cost in range(2, 8):
        expressions = []
        for child in levels[cost-1]:
            for op in ("square","sin","cos","exp","neg"):
                if op == "neg" and child[0] == "neg":
                    continue
                expressions.append((op, child))
        for left_cost in range(1, cost-1):
            right_cost = cost-1-left_cost
            for left in levels[left_cost]:
                for right in levels[right_cost]:
                    if str(left) > str(right):
                        continue
                    expressions.extend([("add",left,right),("mul",left,right)])
        # Fixed, target-independent cap limits nested exponential growth of search.
        expressions = [e for e in expressions if transcendental_depth(e)<=1]
        rng = np.random.default_rng(100+cost)
        if cost==7 and len(expressions)>1000:
            expressions = [expressions[i] for i in sorted(rng.choice(len(expressions),1000,replace=False))]
        levels[cost] = expressions
    return [e for level in levels.values() for e in level]


def nodes(e):
    return 1 if e[0]=="x" else 1+sum(nodes(c) for c in e[1:])


def transcendental_depth(e):
    if e[0]=="x": return 0
    return int(e[0] in ("sin","cos","exp"))+max(transcendental_depth(c) for c in e[1:])


def value(e,x):
    if e[0]=="x": return x
    a=value(e[1],x)
    if e[0]=="add": return a+value(e[2],x)
    if e[0]=="mul": return a*value(e[2],x)
    return {"square":np.square,"sin":np.sin,"cos":np.cos,"exp":np.exp,"neg":np.negative}[e[0]](a)


def evaluate(e,x):
    if e[0] == "x":
        return x, np.ones_like(x), np.zeros_like(x)
    a,b,c = evaluate(e[1],x)
    if e[0] in ("add","mul"):
        d,f,g = evaluate(e[2],x)
        if e[0] == "add":
            return a+d,b+f,c+g
        return a*d,b*d+a*f,c*d+2*b*f+a*g
    if e[0] == "neg":
        return -a,-b,-c
    if e[0] == "square":
        return a*a,2*a*b,2*b*b+2*a*c
    if e[0] == "sin":
        return np.sin(a),np.cos(a)*b,np.cos(a)*c-np.sin(a)*b*b
    if e[0] == "cos":
        return np.cos(a),-np.sin(a)*b,-np.sin(a)*c-np.cos(a)*b*b
    d=np.exp(a)
    return d,d*b,d*(b*b+c)


def label(e):
    if e[0]=="x": return "x"
    if e[0] in ("add","mul"): return f"({label(e[1])}{'+' if e[0]=='add' else '*'}{label(e[2])})"
    return f"{e[0]}({label(e[1])})"


def run():
    pool=grammar()
    # The exact same candidate expressions are evaluated for every method.
    grid=np.linspace(-1.25,1.25,1601)
    accepted=[]
    with np.errstate(over="ignore",invalid="ignore"):
        for e in pool:
            if transcendental_depth(e)>1:
                continue
            arrays=evaluate(e,grid)
            if all(np.isfinite(a).all() and np.max(abs(a))<1e8 for a in arrays):
                accepted.append(e)
    results=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed+42)
        x=rng.uniform(-1,1,256)
        anchors=np.linspace(-.9,.9,12)
        nearby=np.concatenate([anchors-.05,anchors,anchors+.05])
        validation=rng.uniform(-1,1,192)
        test=np.linspace(-1,1,1001)
        extrap=np.r_[np.linspace(-1.25,-1.001,200),np.linspace(1.001,1.25,200)]
        # Cache feature values and exact analytic derivatives without truth access.
        points=np.r_[anchors,nearby,validation,test,extrap]
        features=np.array([evaluate(e,points) for e in accepted]).transpose(1,2,0)
        for task,truth in TASKS.items():
            teacher=Chebyshev.fit(x,truth(x)+rng.normal(0,NOISE,len(x)),DEGREE,domain=[-1,1])
            for method in METHODS:
                start=perf_counter()
                if method=="values24":
                    matrix=np.vstack([features[0,12:24],features[0,36:48]])
                    y=teacher(np.r_[nearby[:12],nearby[24:]])
                    constant=np.ones(24)
                elif method=="values36":
                    matrix=features[0,12:48]
                    y=teacher(nearby)
                    constant=np.ones(36)
                else:
                    blocks=[features[0,:12]]
                    targets=[teacher(anchors)]
                    constant=np.r_[np.ones(12)]
                    for order in range(1,1+{"values12":0,"taylor1":1,"taylor2":2}[method]):
                        scale=.2**order/(2 if order==2 else 1)
                        blocks.append(scale*features[order,:12])
                        targets.append(scale*teacher.deriv(order)(anchors))
                        constant=np.r_[constant,np.zeros(12)]
                    matrix=np.vstack(blocks);y=np.concatenate(targets)
                offset=(constant@matrix)/(constant@constant)
                matrix=matrix-constant[:,None]*offset
                matrix=np.column_stack([constant,matrix])
                norm=np.linalg.norm(matrix,axis=0).clip(1e-12)
                selected=[0];residual=y-constant*np.dot(constant,y)/np.dot(constant,constant)
                candidates=[]
                for k in range(1,6):
                    scores=abs(matrix.T@residual)/norm/np.r_[1,[1+.15*nodes(e) for e in accepted]]
                    scores[selected]=-np.inf
                    selected.append(int(np.argmax(scores)))
                    w=np.linalg.lstsq(matrix[:,selected],y,rcond=1e-8)[0]
                    raw_w=w.copy()
                    w[0]-=np.dot(offset[np.array(selected[1:])-1],w[1:])
                    residual=y-matrix[:,selected]@raw_w
                    def predict(z):
                        return w[0]+sum(coef*value(accepted[j-1],z) for j,coef in zip(selected[1:],w[1:]))
                    loss=np.mean((predict(validation)-teacher(validation))**2)
                    complexity=1+sum(nodes(accepted[j-1]) for j in selected[1:])
                    candidates.append((loss+1e-6*complexity,selected.copy(),w.copy()))
                # Exhaustively score all two-term supports in the centered design.
                normalized=matrix[:,1:]/norm[1:]
                gram=normalized.T@normalized
                cross=normalized.T@(y-constant*np.dot(constant,y)/(constant@constant))
                denom=1-gram*gram
                with np.errstate(divide="ignore",invalid="ignore"):
                    improvement=(cross[:,None]**2+cross[None,:]**2-2*gram*cross[:,None]*cross[None,:])/denom
                complexity=np.array([nodes(e) for e in accepted])
                objective=np.dot(y,y)-improvement+len(y)*1e-6*(1+complexity[:,None]+complexity[None,:])
                objective[np.tril_indices(len(accepted))]=np.inf
                objective[denom<1e-9]=np.inf
                best=np.argsort(objective.ravel())[:40]
                for flat in best:
                    i,j=np.unravel_index(flat,objective.shape)
                    ids=[0,i+1,j+1]
                    for extra in range(2):
                        raw=np.linalg.lstsq(matrix[:,ids],y,rcond=1e-8)[0]
                        coef=raw.copy()
                        coef[0]-=np.dot(offset[np.array(ids[1:])-1],coef[1:])
                        pred=coef[0]+sum(k*value(accepted[z-1],validation) for z,k in zip(ids[1:],coef[1:]))
                        cost=1+sum(nodes(accepted[z-1]) for z in ids[1:])
                        candidates.append((np.mean((pred-teacher(validation))**2)+1e-6*cost,ids.copy(),coef))
                        resid=y-matrix[:,ids]@raw
                        score=abs(matrix.T@resid)/norm/np.r_[1,[1+.15*nodes(e) for e in accepted]]
                        score[ids]=-np.inf
                        ids.append(int(np.argmax(score)))
                _,selected,w=min(candidates,key=lambda a:a[0])
                seconds=perf_counter()-start
                def predict(z):
                    return w[0]+sum(coef*value(accepted[j-1],z) for j,coef in zip(selected[1:],w[1:]))
                def rms(a):return float(np.sqrt(np.mean(a*a)))
                times=[min(repeat(lambda:fn(test),number=20,repeat=3))/20 for fn in [teacher,predict]]
                results.append(dict(seed=seed,task=task,method=method,noise=NOISE,degree=DEGREE,
                    terms=[label(accepted[j-1]) for j in selected[1:]],weights=w.tolist(),
                    rmse=rms(predict(test)-truth(test)),teacher_rmse=rms(teacher(test)-truth(test)),
                    fidelity=rms(predict(test)-teacher(test)),extrap_rmse=rms(predict(extrap)-truth(extrap)),
                    seconds=seconds,speedup=times[0]/times[1],candidates=len(accepted)))
        print("Completed seed",seed,flush=True)
    return results


if __name__=="__main__":
    with threadpool_limits(limits=1):
        results=[]
        for NOISE,DEGREE in [(0.,24),(.01,24),(.01,12)]:
            results.extend(run())
            (HERE/"results.json").write_text(json.dumps(results,indent=2)+"\n")
