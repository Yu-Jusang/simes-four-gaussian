"""Exact Hermite bound for the symmetrized fixed triple majorant.

If verified, this is a local trivariate inequality. Its four-variable
consequence requires the separately checked finite majorant and q threshold.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product,combinations
from math import prod,factorial
from pathlib import Path
import json,time
import numpy as np
from certify_neighborhood import B,S,hermite
from certify_local import K,exp_minus,phi_cdf
from expand_neighborhood import compositions


def exact_scale(value,factor):
    """Scale fixed-point endpoints by an exact rational before rounding.

In particular, do not round 1/n! to160 bits before multiplying a huge
Hermite moment; that remains valid but is useless at high degree.
"""
    factor=F(factor);assert factor>=0
    lo=F(value.lo)*factor;hi=F(value.hi)*factor
    return B(lo.numerator//lo.denominator,-((-hi.numerator)//hi.denominator),raw=True)


if __name__=='__main__':
    root=Path(__file__).parent;source=json.loads((root/'symmetric_triple_majorant_diagnostics.json').read_text());values=np.array([F(x) for x in source['coefficients'][:125]],dtype=object).reshape(5,5,5)
    import argparse,hashlib
    from triple_majorant_intervals import TripleMajorant
    p=argparse.ArgumentParser();p.add_argument('--degree',type=int,default=20);p.add_argument('--legacy-rounding',action='store_true');args=p.parse_args();D=args.degree;legacy=args.legacy_rounding;assert D%2==0
    TripleMajorant(source['coefficients'])
    weights=[F(1,80)]*4+[F(19,20)];bins=list(product(range(5),repeat=3));edges=list(combinations(range(3),2));start=time.time()
    mean=sum((values[b]*prod(weights[x] for x in b) for b in bins),F(0));conditional=[[F(0) for b in range(5)] for i in range(3)]
    for b in bins:
        for i in range(3):conditional[i][b[i]]+=values[b]*prod(weights[b[j]] for j in range(3) if j!=i)
    variance=sum(((values[b]-sum(conditional[i][b[i]] for i in range(3))+2*mean)**2*prod(weights[x] for x in b) for b in bins),F(0))
    pair_conditional=[{} for e in edges]
    for e,(i,j) in enumerate(edges):
        for x,y in product(range(5),repeat=2):
            pair_conditional[e][x,y]=sum((values[b]*weights[b[3-i-j]] for b in bins if b[i]==x and b[j]==y),F(0))
    pair_variances=[sum(((pair_conditional[e][x,y]-conditional[i][x]-conditional[j][y]+mean)**2*weights[x]*weights[y] for x,y in product(range(5),repeat=2)),F(0)) for e,(i,j) in enumerate(edges)]
    third_variance=sum(((values[b]-sum(pair_conditional[e][b[i],b[j]] for e,(i,j) in enumerate(edges))+sum(conditional[i][b[i]] for i in range(3))-mean)**2*prod(weights[x] for x in b) for b in bins),F(0))
    assert variance==sum(pair_variances)+third_variance
    cuts=[];dens=[]
    for k,num in enumerate([24977054744,22414027276,20802784525,19599639845],1):
        lo=F(num,10**10);hi=F(num+1,10**10);assert phi_cdf(lo).hi<1-F(k,160)<phi_cdf(hi).lo
        cuts.append(B(lo,hi));dens.append(B(K.lo,K.hi)*B(exp_minus(hi*hi/2).lo,exp_minus(lo*lo/2).hi))
    integrals={0:[B(p) for p in weights]}
    for d in range(2,D+1,2):
        tails=[B(0)]+[2*f*hermite(d-1,c) for f,c in zip(dens,cuts)]+[B(0)]
        integrals[d]=[tails[k+1]-tails[k] for k in range(5)]
    @lru_cache(None)
    def moment(degrees):
        total=B(0)
        for b in bins:
            if not values[b]:continue
            term=B(values[b])
            for d,i in zip(degrees,b):term=term*integrals[d][i]
            total=total+term
        return total
    bounds=[];count=0
    for degree in range(2,D+1):
        a=[B(0) for e in edges]
        for n in compositions(degree,3):
            deg=[0]*3
            for (i,j),k in zip(edges,n):deg[i]+=k;deg[j]+=k
            if any(d%2 for d in deg):continue
            count+=1;denominator=prod(factorial(k) for k in n)
            coefficient=moment(tuple(deg))/denominator if legacy else exact_scale(moment(tuple(deg)),F(1,denominator))
            if sum(k>0 for k in n)==1:
                for e,k in enumerate(n):
                    if k:a[e]=a[e]+coefficient
            else:
                upper=coefficient.pos_upper() if all(k%2==0 for k in n) else coefficient.abs_upper()
                for e,k in enumerate(n):a[e]=a[e]+upper*F(k,degree)
        bounds.append(a)
    norms=[F(0)]*(D+1)
    for poly,w in [([1,-6,9,-4],F(1,4)),([1,2,1,-4],F(3,4))]:
        seq=[F(1)]
        for n in range(1,D+1):seq.append(-sum(F(poly[j]*(2*n-j))*seq[n-j] for j in range(1,min(3,n)+1))/(2*n))
        norms=[x+w*y for x,y in zip(norms,seq)]
    records=[]
    for radius in (F(7,25),F(2,5),F(7,16),F(9,20),F(19,40),F(12,25)):
        r=B(radius);z=r*r;M=B(F(1,4))/((B(1)-3*z)**2-4*z**3).sqrt()+B(F(3,4))/((B(1)+z)**2-4*z**3).sqrt()
        partial=sum((B(n)*r**(2*k) if legacy else B(n*radius**(2*k)) for k,n in enumerate(norms)),B(0))
        tail=M-partial;assert tail.hi>=0
        tail=B(max(0,tail.lo),tail.hi,raw=True)
        pair_tail=B(max(pair_variances)).sqrt()*r**D if legacy else exact_scale(B(max(pair_variances)).sqrt(),radius**D)
        epsilon=B(third_variance).sqrt()/r**2*tail.sqrt()+pair_tail/(B(1)-r**4).sqrt()
        quadratic=B(max(a.hi for a in bounds[0]),raw=True)
        finite=B(0)
        for j,row in enumerate(bounds,2):
            if j<3:continue
            coefficient=B(max(0,max(value.hi for value in row)),raw=True)
            finite=finite+(coefficient*r**(j-2) if legacy else exact_scale(coefficient,radius**(j-2)))
        margin=-quadratic-finite-epsilon
        record={'radius':str(radius),'quadratic':quadratic.report(),'finite':finite.report(),'tail':epsilon.report(),'margin':margin.report(),'target':'3/10000','verified':margin.lo>F(3,10000)*S}
        records.append(record);print(json.dumps(record),flush=True)
    out={'scope':'Local trivariate majorant expectation, not global Simes','exact_pointwise_majorant_checks':625,'mean':str(mean),'projected_variance':str(variance),'pair_variances':list(map(str,pair_variances)),'third_variance':str(third_variance),'degree':D,'coefficient_count':count,'records':records,'elapsed':time.time()-start}
    suffix='' if legacy else '_exactscale'
    (root/f'symmetric_triple_local_degree{D}{suffix}_certificate.json').write_text(json.dumps(out,indent=2))
