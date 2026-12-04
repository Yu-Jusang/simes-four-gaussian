"""Exact Hermite certificate for multiplicities (2,1,1), four physical tests."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import factorial, prod
from pathlib import Path
import json
from certify_neighborhood import B, S, hermite
from certify_local import K, exp_minus, phi_cdf
from expand_neighborhood import compositions


def main():
    weights=(2,1,1);edges=list(combinations(range(3),2));D=20
    cut=[];dens=[]
    for k,num in enumerate([24977054744,22414027276,20802784525,19599639845],1):
        lo=F(num,10**10);hi=F(num+1,10**10)
        assert phi_cdf(lo).hi<1-F(k,160)<phi_cdf(hi).lo
        cut.append(B(lo,hi))
        dens.append(B(K.lo,K.hi)*B(exp_minus(hi*hi/2).lo,exp_minus(lo*lo/2).hi))
    ints={0:[B(F(1,80))]*4+[B(F(19,20))]}
    for d in range(2,D+1,2):
        tails=[B(0)]+[2*f*hermite(d-1,c) for f,c in zip(dens,cut)]+[B(0)]
        ints[d]=[tails[k+1]-tails[k] for k in range(5)]
    bins=list(product(range(5),repeat=3));accepted=[];mean=F(0);variance=F(0);mass=F(0)
    for b in bins:
        H=int(any(sum(w for i,w in enumerate(weights) if b[i]<k)>=k for k in range(1,5)))
        if H:accepted.append(b)
        singles=sum(b[i]<w for i,w in enumerate(weights))
        pairs=sum(int(weights[i]<=b[i]<weights[i]+weights[j]
                      and weights[j]<=b[j]<weights[i]+weights[j])
                  -int(b[i]<weights[i] and b[j]<weights[j]) for i,j in edges)
        residual=H-singles-pairs
        p=prod(F(1,80) if x<4 else F(19,20) for x in b)
        mass+=H*p;mean+=residual*p;variance+=residual**2*p
    assert mass==F(1,20) and mean==0 and variance==F(3,64000)
    @lru_cache(None)
    def moment(deg):
        total=B(0)
        for b in accepted:
            z=B(1)
            for d,i in zip(deg,b):z=z*ints[d][i]
            total=total+z
        return total
    bounds=[];count=0
    for j in range(2,D+1):
        a=[B(0) for _ in edges]
        for n in compositions(j,3):
            deg=[0]*3
            for (x,y),k in zip(edges,n):deg[x]+=k;deg[y]+=k
            if any(d%2 for d in deg):continue
            count+=1
            c=moment(tuple(deg))/prod(factorial(k) for k in n)
            if sum(k>0 for k in n)==1:
                for e,k in enumerate(n):
                    if k:a[e]=a[e]+c
            else:
                upper=c.pos_upper() if all(k%2==0 for k in n) else c.abs_upper()
                for e,k in enumerate(n):a[e]=a[e]+upper*F(k,j)
        bounds.append(a)
    norms=[F(0)]*(D+1)
    for poly,w in [([1,-6,9,-4],F(1,4)),([1,2,1,-4],F(3,4))]:
        seq=[F(1)]
        for n in range(1,D+1):
            seq.append(-sum(F(poly[j]*(2*n-j))*seq[n-j]
                            for j in range(1,min(3,n)+1))/(2*n))
        norms=[x+w*y for x,y in zip(norms,seq)]
    assert norms[:4]==[1,0,3,8]
    results=[]
    for rad,desired in [(F(1,4),F(1,1000)),(F(7,16),F(1,1000))]:
        r=B(rad);z=r*r
        M=B(F(1,4))/((B(1)-3*z)**2-4*z**3).sqrt()+B(F(3,4))/((B(1)+z)**2-4*z**3).sqrt()
        tail=M-sum((B(n)*r**(2*k) for k,n in enumerate(norms)),B(0))
        assert tail.lo>0
        eps=B(variance).sqrt()/r**2*tail.sqrt()+B(F(1,40))*r**D/(B(1)-r**4).sqrt()
        minquadratic=B(max(a.hi for a in bounds[0]),raw=True)
        finite=sum((B(max(0,max(a.hi for a in row)),raw=True)*r**(j-2)
                    for j,row in enumerate(bounds,2) if j>=3),B(0))
        margin=-minquadratic-finite-eps
        success=margin.lo>desired*S
        results.append({'radius':str(rad),'target_deficit':str(desired),'verified':success,
                        'finite':finite.report(),'tail':eps.report(),'margin':margin.report()})
        print('radius',str(rad),'quadratic',minquadratic.hi/S,'finite',finite.hi/S,
              'tail',eps.hi/S,'margin',margin.lo/S,'passed',success,flush=True)
    assert all(result['verified'] for result in results)
    out={'scope':'Multiplicity (2,1,1), m=4, alpha=1/20','degree':D,'coefficient_count':count,
         'independent_mass':str(mass),'residual_mean':str(mean),'residual_variance':str(variance),
         'degree_edge_majorants':[[a.report() for a in row] for row in bounds],
         'results':results,'primary_assertion_passed':True}
    Path(__file__).with_name('weighted_three_certificate.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':main()
