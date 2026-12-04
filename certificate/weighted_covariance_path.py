"""Floating covariance-path formula for weights (2,1,1).

Uses only univariate conditional normal probabilities. This implementation
is an exploratory precursor to interval integration, not a certificate.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from itertools import combinations
from functools import lru_cache
import numpy as np
from scipy import integrate,special,stats

WEIGHTS=(2,1,1)
EDGES=list(combinations(range(3),2))
CUT=stats.norm.isf(np.arange(1,5)/160)


def rejection(b):
    return int(any(sum(WEIGHTS[i] for i in range(3) if b[i]<k)>=k for k in range(1,5)))


@lru_cache(None)
def stencil(edge):
    i,j=EDGES[edge];other=3-i-j;entries=[]
    for a in range(4):
        for b in range(4):
            d=[]
            for u in range(1,5):
                bins=[0]*3;bins[i]=a;bins[j]=b;bins[other]=u
                value=rejection(bins)
                bins[i]+=1;value-=rejection(bins)
                bins[j]+=1;value+=rejection(bins)
                bins[i]-=1;value-=rejection(bins)
                d.append(value)
            w=np.array(d)-np.r_[0,d[:-1]]
            for u in np.where(w)[0]:
                for sign in [1,-1]:entries.append((a,b,u,sign,2*sign*w[u]))
    return np.array(entries)


def gradient(gamma):
    ans=[]
    for edge,(i,j) in enumerate(EDGES):
        other=3-i-j;a,b,u,sign,w=stencil(edge).T
        x=CUT[a];y=sign*CUT[b];rho=gamma[i,j];den=1-rho*rho
        beta=(gamma[other,i]-rho*gamma[other,j])/den
        delta=(gamma[other,j]-rho*gamma[other,i])/den
        var=1-beta*gamma[other,i]-delta*gamma[other,j]
        sd=np.sqrt(max(var,1e-30))
        mean=beta*x+delta*y
        central=special.ndtr((CUT[u]-mean)/sd)-special.ndtr((-CUT[u]-mean)/sd)
        density=np.exp(-(x-y)**2/(4*(1-rho))-(x+y)**2/(4*(1+rho)))/(2*np.pi*np.sqrt(den))
        ans.append(float(np.sum(w*density*central)))
    return np.array(ans)


def probability(gamma,epsabs=1e-10):
    off=gamma-np.eye(3);edges=np.array([off[i,j] for i,j in EDGES])
    value,error=integrate.quad(lambda t:float(gradient(np.eye(3)+t*off)@edges),0,1,
                               epsabs=epsabs,epsrel=1e-10,limit=200)
    return .05+value,error


if __name__=='__main__':
    import json,time
    from pathlib import Path
    from covariance_path import probability as full_probability
    rng=np.random.default_rng(2611269101);cases=[]
    for rank in [2,3,3]:
        rows=rng.normal(size=(3,rank));rows/=np.linalg.norm(rows,axis=1,keepdims=True)
        cases.append((f'rank{rank}',rows@rows.T))
    for rho in [.4375,.8,.9998]:
        g=np.eye(3);g[1,2]=g[2,1]=rho;cases.append((f'edge_{rho}',g))
    results=[]
    for name,g in cases:
        start=time.time();value,error=probability(g)
        full=g[np.ix_([0,0,1,2],[0,0,1,2])]
        other,err=full_probability(full,64)
        row={'name':name,'gamma':g.tolist(),'weighted_path':value,'reported_error':error,
             'full_path':other,'difference':value-other,'seconds':time.time()-start}
        results.append(row);print(json.dumps(row),flush=True)
    Path(__file__).with_name('weighted_path_audit.json').write_text(json.dumps(
        {'status':'Floating diagnostic, not a rigorous certificate','results':results},indent=2))
