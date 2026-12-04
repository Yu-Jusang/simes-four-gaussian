"""Interval covariance-path enclosures for three weighted representatives.

Infrastructure for a global certificate. A successful point/cell bound
does NOT constitute a cover of the whole correlation space.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
import heapq,json,time
from pathlib import Path
import numpy as np
from interval_arithmetic import Interval as I,Jet,Tables,DerivativeUnavailable,down,up

EDGES=list(combinations(range(3),2))
STARTS=[24977054744,22414027276,20802784525,19599639845]
CUT=I([down(float(F(n,10**10))) for n in STARTS],
      [up(float(F(n+1,10**10))) for n in STARTS])


@lru_cache(None)
def stencil(weights,edge):
    i,j=EDGES[edge];other=3-i-j;entries=[]
    def reject(b):return int(any(sum(weights[x] for x in range(3) if b[x]<k)>=k for k in range(1,5)))
    for a in range(4):
        for b in range(4):
            d=[]
            for u in range(1,5):
                z=[0]*3;z[i]=a;z[j]=b;z[other]=u
                val=reject(z);z[i]+=1;val-=reject(z);z[j]+=1;val+=reject(z);z[i]-=1;val-=reject(z)
                d.append(val)
            w=np.array(d)-np.r_[0,d[:-1]]
            for u in np.where(w)[0]:
                for sign in [1,-1]:entries.append((a,b,u,sign,2*sign*w[u]))
    return np.array(entries)


def gradient(rhos,tables,weights=(2,1,1),variance_floor=0):
    jets=isinstance(rhos[0],Jet);wrap=Jet if jets else I
    corr=[[wrap(1) if i==j else None for j in range(3)] for i in range(3)]
    for (i,j),v in zip(EDGES,rhos):corr[i][j]=corr[j][i]=v
    ans=[]
    for edge,(i,j) in enumerate(EDGES):
        other=3-i-j;a,b,u,sign,w=stencil(weights,edge).T
        x=Jet(CUT[a]) if jets else CUT[a]
        y=(Jet(CUT[b]) if jets else CUT[b])*sign
        bound=Jet(CUT[u]) if jets else CUT[u]
        rho=corr[i][j];cross1=corr[other][i];cross2=corr[other][j]
        den=1-rho.square()
        beta=(cross1-rho*cross2)/den
        delta=(cross2-rho*cross1)/den
        var=1-beta*cross1-delta*cross2
        var=var.clip_value(variance_floor,1) if jets else var.clip(variance_floor,1)
        sd=var.sqrt();mean=beta*x+delta*y
        if jets:
            z1=(bound-mean)/sd;z2=(-bound-mean)/sd
        else:
            z1=(bound-mean).divide_nonnegative(sd)
            z2=(-bound-mean).divide_nonnegative(sd)
        central=tables.cdf(z1)-tables.cdf(z2)
        central=central.clip_value(0,1) if jets else central.clip(0,1)
        exponent=((x-y).square()/(1-rho)+(x+y).square()/(1+rho))/4
        exponent=exponent.clip_value(0,np.inf) if jets else exponent.clip(0,np.inf)
        density=tables.exp_minus(exponent)*tables.k2/den.sqrt()
        ans.append((density*central*w).sum())
    return ans


def integrand_slow(base,t,tables,weights=(2,1,1),jets=False):
    if jets:
        T=Jet(t,1,0);rhos=[T*x for x in base]
    else:
        T=t;rhos=[T*x for x in base]
    floor=max(0,float(down(1-t.hi)))
    grad=gradient(rhos,tables,weights,floor)
    value=Jet(0) if jets else I(0)
    for x,g in zip(base,grad):value=value+g*x
    return value


@lru_cache(None)
def combined_stencil(weights):
    return np.concatenate([np.column_stack((np.full(len(stencil(weights,e)),e),stencil(weights,e)))
                           for e in range(3)])


def integrand_direct(base,t,tables,weights=(2,1,1),jets=False):
    # Batch all boundary terms from the three correlation derivatives.
    base=I([float(x.lo) for x in base],[float(x.hi) for x in base])
    T=Jet(t,1,0) if jets else t
    rhos=T*base
    e,a,b,u,sign,w=combined_stencil(weights).T
    rho=rhos[e];cross1=rhos[np.array([1,0,0])[e]];cross2=rhos[np.array([2,2,1])[e]]
    x=Jet(CUT[a]) if jets else CUT[a]
    y=(Jet(CUT[b]) if jets else CUT[b])*sign
    bound=Jet(CUT[u]) if jets else CUT[u]
    den=1-rho.square()
    beta=(cross1-rho*cross2)/den;delta=(cross2-rho*cross1)/den
    var=1-beta*cross1-delta*cross2
    floor=max(0,float(down(1-t.hi)))
    var=var.clip_value(floor,1) if jets else var.clip(floor,1)
    sd=var.sqrt();mean=beta*x+delta*y
    if jets:
        z1=(bound-mean)/sd;z2=(-bound-mean)/sd
    else:
        z1=(bound-mean).divide_nonnegative(sd);z2=(-bound-mean).divide_nonnegative(sd)
    central=tables.cdf(z1)-tables.cdf(z2)
    central=central.clip_value(0,1) if jets else central.clip(0,1)
    exponent=((x-y).square()/(1-rho)+(x+y).square()/(1+rho))/4
    exponent=exponent.clip_value(0,np.inf) if jets else exponent.clip(0,np.inf)
    density=tables.exp_minus(exponent)*tables.k2/den.sqrt()
    return (density*central*w*base[e]).sum()


@lru_cache(None)
def pair_stencil(weights):
    entries=[]
    for e,(i,j) in enumerate(EDGES):
        a,b=weights[i]-1,weights[j]-1;c=weights[i]+weights[j]-1
        for u,v,coef in [(c,c,1),(a,c,-1),(c,b,-1)]:
            for sign in [1,-1]:entries.append((e,u,v,sign,2*sign*coef))
    return np.array(entries)


def integrand(base,t,tables,weights=(2,1,1),jets=False,return_gradient=False):
    # Exact pair-plus-residual decomposition avoids cancellation among
    # conditional central probabilities close to one. The residual boundary
    # terms use small conditional tail probabilities instead.
    base=I([float(x.lo) for x in base],[float(x.hi) for x in base])
    T=Jet(t,1,0) if jets else t;rhos=T*base
    e,a,b,u,sign,w=combined_stencil(weights).T
    rho=rhos[e];cross1=rhos[np.array([1,0,0])[e]];cross2=rhos[np.array([2,2,1])[e]]
    x=Jet(CUT[a]) if jets else CUT[a];y=(Jet(CUT[b]) if jets else CUT[b])*sign
    bound=Jet(CUT[u]) if jets else CUT[u]
    den=1-rho.square()
    beta=(cross1-rho*cross2)/den;delta=(cross2-rho*cross1)/den
    var=1-beta*cross1-delta*cross2;floor=max(0,float(down(1-t.hi)))
    var=var.clip_value(floor,1) if jets else var.clip(floor,1)
    sd=var.sqrt();mean=beta*x+delta*y
    if jets:z1=(-bound-mean)/sd;z2=(mean-bound)/sd
    else:z1=(-bound-mean).divide_nonnegative(sd);z2=(mean-bound).divide_nonnegative(sd)
    tail=tables.cdf(z1)+tables.cdf(z2)
    tail=tail.clip_value(0,1) if jets else tail.clip(0,1)
    exponent=((x-y).square()/(1-rho)+(x+y).square()/(1+rho))/4
    exponent=exponent.clip_value(0,np.inf) if jets else exponent.clip(0,np.inf)
    density=tables.exp_minus(exponent)*tables.k2/den.sqrt()
    residual_terms=density*tail*(-w)
    residual=(residual_terms*base[e]).sum()
    if return_gradient:
        gradient_parts=[residual_terms[e==k].sum() for k in range(3)]
    e,a,b,sign,w=pair_stencil(weights).T
    rho=rhos[e];x=Jet(CUT[a]) if jets else CUT[a];y=(Jet(CUT[b]) if jets else CUT[b])*sign
    exponent=((x-y).square()/(1-rho)+(x+y).square()/(1+rho))/4
    exponent=exponent.clip_value(0,np.inf) if jets else exponent.clip(0,np.inf)
    density=tables.exp_minus(exponent)*tables.k2/(1-rho.square()).sqrt()
    if return_gradient:
        return [gradient_parts[k]+(density*w)[e==k].sum() for k in range(3)]
    return residual+(density*w*base[e]).sum()


def segment(base,left,right,tables,weights,evaluator=None):
    t=I(left,right);width=right-left
    calculate=(lambda a,b,derivatives: evaluator.integrand(base,a,b,derivatives)) if evaluator else (lambda a,b,derivatives: integrand(base,I(a,b),tables,weights,derivatives))
    val=calculate(left,right,False)*width
    used_jet=False
    try:
        jet=calculate(left,right,True)
        if jet is None:raise DerivativeUnavailable()
        magnitude=float(max(abs(jet.dd.lo),abs(jet.dd.hi)))
        if np.isfinite(magnitude):
            middle=left+width/2
            mid=calculate(middle,middle,False)
            radius=float((I(width).square()*width*magnitude/24).hi)
            bound=mid*width+I(-radius,radius)
            val=I(max(float(val.lo),float(bound.lo)),min(float(val.hi),float(bound.hi)))
            used_jet=True
    except DerivativeUnavailable:
        pass
    return {'left':left,'right':right,'lo':float(val.lo),'hi':float(val.hi),'jet':used_jet}


def enclose(base,weights=(2,1,1),tolerance=1e-6,max_segments=1024,stop_if_valid=False,tables=None,evaluator=None,stop_integral_upper=None):
    tables=tables or Tables();start=time.time()
    base=[x if isinstance(x,I) else I.fraction(x) for x in base]
    first=segment(base,0.,1.,tables,weights,evaluator);counter=0
    heap=[(-(first['hi']-first['lo']),counter,first)]
    low=first['lo'];high=first['hi']
    while len(heap)<max_segments and float(up(high-low))>tolerance:
        if stop_if_valid and high<0:break
        if stop_integral_upper is not None and high<stop_integral_upper:break
        _,_,old=heapq.heappop(heap)
        middle=(old['left']+old['right'])/2
        if not old['left']<middle<old['right']:raise RuntimeError('unresolvable integration segment')
        child1=segment(base,old['left'],middle,tables,weights,evaluator)
        child2=segment(base,middle,old['right'],tables,weights,evaluator)
        low=float(down(down(down(low-old['lo'])+child1['lo'])+child2['lo']))
        high=float(up(up(up(high-old['hi'])+child1['hi'])+child2['hi']))
        for child in [child1,child2]:
            counter+=1;heapq.heappush(heap,(-(child['hi']-child['lo']),counter,child))
    result=I.fraction(F(1,20))+I(low,high)
    return {'enclosure':result.report(),'deficit_integral_enclosure':[low,high],
            'segments':len(heap),'segment_data':sorted((x[2] for x in heap),key=lambda s:s['left']),
            'elapsed_seconds':time.time()-start,'certified_below_alpha':F(float(result.hi))<F(1,20),
            'width_tolerance_met':float(up(result.hi-result.lo))<=tolerance}


if __name__=='__main__':
    tables=Tables();results=[]
    for edges in [(F(0),F(0),F(1,2)),(F(3,5),F(1,5),F(1,10)),(F(1,2),F(1,2),F(-1,2))]:
        result=enclose(edges,tables=tables,tolerance=1e-5,max_segments=128,stop_if_valid=True)
        result['edges']=[str(x) for x in edges];results.append(result)
        print(json.dumps({k:v for k,v in result.items() if k!='segment_data'}),flush=True)
    Path(__file__).with_name('weighted_interval_point_checks.json').write_text(json.dumps(
        {'scope':'Three point checks only, not a global covariance cover','results':results},indent=2))
