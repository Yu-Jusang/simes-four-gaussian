"""Exact fixed-point interval certificate for a larger independence region.

All decisions use integers/rational numbers. Float conversions only report
diagnostic decimals. Certifies finite inequalities, not the analytic proof.
"""
from fractions import Fraction as F
from math import factorial, isqrt, prod
from itertools import product
from functools import lru_cache
from pathlib import Path
import json
import time
from certify_local import K, exp_minus, phi_cdf
from expand_neighborhood import compositions, norm_coefficients, EDGES

S=2**160


class B:
    def __init__(self,lo,hi=None,raw=False):
        if raw:
            self.lo=lo;self.hi=lo if hi is None else hi
        else:
            lo=F(lo);hi=lo if hi is None else F(hi)
            self.lo=lo.numerator*S//lo.denominator
            self.hi=-((-hi.numerator*S)//hi.denominator)
        assert self.lo<=self.hi
    def __add__(self,b):
        b=b if isinstance(b,B) else B(b)
        return B(self.lo+b.lo,self.hi+b.hi,raw=True)
    __radd__=__add__
    def __neg__(self):return B(-self.hi,-self.lo,raw=True)
    def __sub__(self,b):return self+(-b if isinstance(b,B) else -F(b))
    def __mul__(self,b):
        b=b if isinstance(b,B) else B(b)
        v=(self.lo*b.lo,self.lo*b.hi,self.hi*b.lo,self.hi*b.hi)
        return B(min(v)//S,-((-max(v))//S),raw=True)
    __rmul__=__mul__
    def __truediv__(self,b):
        if isinstance(b,B):
            assert b.lo>0
            return self*B(S*S//b.hi,-((-S*S)//b.lo),raw=True)
        return self*B(1/F(b))
    def __pow__(self,n):
        assert n>=0
        ans=B(1)
        for _ in range(n):ans=ans*self
        return ans
    def sqrt(self):
        assert self.lo>=0
        return B(isqrt(self.lo*S),isqrt(self.hi*S)+1,raw=True)
    def abs_upper(self):return B(max(abs(self.lo),abs(self.hi)),raw=True)
    def pos_upper(self):return B(max(self.hi,0),raw=True)
    def report(self):
        return {'lower':str(F(self.lo,S)),'upper':str(F(self.hi,S)),
                'decimal_lower':self.lo/S,'decimal_upper':self.hi/S}


def hermite(n,x):
    if n==0:return B(1)
    p,q=B(1),x
    for k in range(1,n):p,q=q,x*q-k*p
    return q


def main(D=20):
    start=time.time()
    assert D%2==0
    cut=[];dens=[]
    for k,num in enumerate([24977054744,22414027276,20802784525,19599639845],1):
        lo=F(num,10**10);hi=F(num+1,10**10)
        assert phi_cdf(lo).hi < 1-F(k,160) < phi_cdf(hi).lo
        cut.append(B(lo,hi))
        e=exp_minus(hi*hi/2);f=exp_minus(lo*lo/2)
        dens.append(B(K.lo,K.hi)*B(e.lo,f.hi))
    ints={0:[B(F(1,80))]*4+[B(F(19,20))]}
    for d in range(2,D+1,2):
        tails=[B(0)]+[2*f*hermite(d-1,c) for c,f in zip(cut,dens)]+[B(0)]
        ints[d]=[tails[k+1]-tails[k] for k in range(5)]
    bins=[b for b in product(range(5),repeat=4)
          if any(sum(x<k for x in b)>=k for k in range(1,5))]
    @lru_cache(None)
    def moment(degrees):
        total=B(0)
        for b in bins:
            z=B(1)
            for d,i in zip(degrees,b):z=z*ints[d][i]
            total=total+z
        return total
    # Check exact residual norm under the independent five-bin law.
    mean=F(0);var=F(0)
    for b in product(range(5),repeat=4):
        h=int(any(sum(x<k for x in b)>=k for k in range(1,5)))
        residual=h-sum(x==0 for x in b)-sum(
            int(b[i]==b[j]==1)-int(b[i]==b[j]==0) for i,j in EDGES)
        prob=prod(F(1,80) if x<4 else F(19,20) for x in b)
        mean+=residual*prob;var+=residual**2*prob
    assert mean==0 and var==F(3,32000)
    majors=[];count_list=[]
    for j in range(2,D+1):
        mixed=B(0);pure=B(0);count=0
        for n in compositions(j,6):
            deg=[0]*4
            for (a,b),k in zip(EDGES,n):deg[a]+=k;deg[b]+=k
            if any(d%2 for d in deg):continue
            count+=1
            c=moment(tuple(sorted(deg)))/prod(factorial(k) for k in n)
            if sum(k>0 for k in n)==1:
                pure=c
            elif all(k%2==0 for k in n):mixed=mixed+c.pos_upper()
            else:mixed=mixed+c.abs_upper()
        majors.append(pure+mixed/6);count_list.append(count)
        print('certified degree',j,'major upper',majors[-1].hi/S,
              'elapsed',round(time.time()-start,1),flush=True)
    norms=norm_coefficients(D)
    assert all(n>=0 for n in norms)
    results=[]
    for rad,desired in [(F(1,4),F(1,500)),(F(7,25),F(1,1000))]:
        r=B(rad);z=r*r
        M=(B(F(1,8))/((B(1)-9*z)*(B(1)-z)**3).sqrt()
           +B(F(1,2))/((B(1)-z)*(B(1)+2*z+9*z*z).sqrt())
           +B(F(3,8))/((B(1)-z)*(B(1)+3*z)))
        tail=M-sum((B(n)*r**(2*k) for k,n in enumerate(norms)),B(0))
        assert tail.lo>0
        eps=B(var).sqrt()/r**2*tail.sqrt()+B(2).sqrt()/80*r**D/(B(1)-r**4).sqrt()
        finite=sum((a.pos_upper()*r**(j-2) for j,a in enumerate(majors,2) if j>=3),B(0))
        margin=-majors[0]-finite-eps
        assert margin.lo>desired*S
        result={'max_absolute_correlation':str(rad),'deficit_coefficient':str(desired),
                'finite_majorant':finite.report(),'tail_majorant':eps.report(),
                'margin':margin.report(),'verified':True}
        results.append(result)
        print('CERTIFIED',str(rad),'margin lower',margin.lo/S,'target',str(desired),flush=True)
    out={'scope':'Local in max correlation, dimension four, alpha=1/20',
         'degree':D,'precision_bits':160,'residual_mean':str(mean),'residual_variance':str(var),
         'majorants':[a.report() for a in majors],'counts':count_list,
         'norm_coefficients':[str(n) for n in norms],'results':results,
         'all_assertions_passed':True,'elapsed_seconds':time.time()-start}
    Path(__file__).with_name('neighborhood_certificate.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':main()
