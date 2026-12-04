"""Exploratory finite Hermite majorants (floating point, not a certificate)."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import itertools
import json
import math
from functools import lru_cache
from pathlib import Path
from fractions import Fraction

EDGES=list(itertools.combinations(range(4),2))
ROOT=Path(__file__).resolve().parent


def compositions(n,k):
    if k==1:
        yield (n,)
    else:
        for i in range(n+1):
            for rest in compositions(n-i,k-1):
                yield (i,)+rest


def norm_coefficients(D):
    # In z=r^2, the three determinant types for coordinate sign averaging.
    polys=([1,-12,30,-28,9], [1,0,6,-16,9], [1,4,-2,-12,9])
    weights=(Fraction(1,8),Fraction(1,2),Fraction(3,8))
    out=[Fraction(0) for _ in range(D+1)]
    for poly,w in zip(polys,weights):
        a=[Fraction(1)]
        for n in range(1,D+1):
            a.append(-sum(Fraction(poly[j]*(2*n-j))*a[n-j]
                          for j in range(1,min(len(poly)-1,n)+1))/(2*n))
        out=[x+w*y for x,y in zip(out,a)]
    assert out[:4]==[1,0,6,32],out[:4]
    return out


def norm_value(r):
    import mpmath as mp
    return (mp.mpf(1)/8/mp.sqrt((1-9*r*r)*(1-r*r)**3)
            +mp.mpf(1)/2/((1-r*r)*mp.sqrt(1+2*r*r+9*r**4))
            +mp.mpf(3)/8/((1-r*r)*(1+3*r*r)))


def main(D=20):
    import numpy as np
    from scipy import special, stats
    import mpmath as mp
    bins=np.array(list(itertools.product(range(5),repeat=4)))
    H=np.any(np.column_stack([(bins<k).sum(axis=1)>=k for k in range(1,5)]),axis=1)
    cut=stats.norm.isf(np.arange(1,5)/160)
    ints={0:np.r_[np.repeat(1/80,4),.95]}
    for d in range(2,2*D+1,2):
        tail=2*stats.norm.pdf(cut)*special.eval_hermitenorm(d-1,cut)
        ints[d]=np.diff(np.r_[0,tail,0])
    @lru_cache(None)
    def moment(degrees):
        return np.prod(np.column_stack([ints[d][bins[:,i]] for i,d in enumerate(degrees)]),axis=1)[H].sum()
    majors=[]; terms=[]; pure=[]; counts=[]
    for j in range(2,D+1):
        mixed=0.; pure_c=0.; count=0
        for n in compositions(j,6):
            degrees=[0]*4
            for (a,b),k in zip(EDGES,n):
                degrees[a]+=k;degrees[b]+=k
            if any(d%2 for d in degrees):continue
            count+=1
            c=moment(tuple(sorted(degrees)))/math.prod(math.factorial(k) for k in n)
            isp=sum(k>0 for k in n)==1
            if isp:
                pure_c=c
            else:
                mixed+=max(c,0) if all(k%2==0 for k in n) else abs(c)
        major=pure_c+mixed/6
        majors.append(major);pure.append(pure_c);counts.append(count)
        print('degree',j,'count',count,'major',major,flush=True)
    mp.mp.dps=60
    norms=norm_coefficients(D)
    results=[]
    for rad in ['.20','.25','.28','.30','.31']:
        r=mp.mpf(rad)
        B=norm_value(r)-sum(mp.mpf(n.numerator)/n.denominator*r**(2*k) for k,n in enumerate(norms))
        assert B>=0,B
        eps=mp.sqrt(mp.mpf(3)/32000)/r**2*mp.sqrt(B)+mp.sqrt(2)/80*r**D/mp.sqrt(1-r**4)
        finite=sum(max(mp.mpf(a),0)*r**(j-2) for j,a in enumerate(majors,2) if j>=3)
        margin=-majors[0]-finite-eps
        rec={'radius':rad,'degree':D,'finite_majorant':float(finite),'tail_majorant':float(eps),
             'margin':float(margin),'tail_norm_squared':float(B)}
        results.append(rec);print(rec,flush=True)
    out={'status':'FLOATING EXPLORATION ONLY, NOT CERTIFIED','degree':D,
         'majorants':majors,'pure_coefficients':pure,'counts':counts,
         'moment_cache_size':moment.cache_info().currsize,'results':results,
         'norm_coefficients':[str(n) for n in norms]}
    (ROOT/'neighborhood_exploration.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':main()
