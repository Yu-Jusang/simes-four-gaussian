"""Exact rational certificate for two finite Hermite coefficients.

No floating-point transcendental computation enters a pass/fail decision.
Machin's identity and alternating Taylor remainders enclose pi, Phi and phi.
This certifies coefficients used in a LOCAL result, not the full conjecture.
"""
from fractions import Fraction as F
from math import isqrt
from itertools import product
from pathlib import Path
import json


class I:
    def __init__(self,lo,hi=None):
        self.lo=F(lo);self.hi=F(lo if hi is None else hi)
        assert self.lo<=self.hi
    def __add__(self,b):
        if not isinstance(b,I):b=I(b)
        return I(self.lo+b.lo,self.hi+b.hi)
    __radd__=__add__
    def __neg__(self):return I(-self.hi,-self.lo)
    def __sub__(self,b):return self+-b if isinstance(b,I) else self+I(-F(b))
    def __mul__(self,b):
        if not isinstance(b,I):b=I(b)
        p=[self.lo*b.lo,self.lo*b.hi,self.hi*b.lo,self.hi*b.hi]
        return I(min(p),max(p))
    __rmul__=__mul__
    def reciprocal(self):
        assert self.lo>0
        return I(1/self.hi,1/self.lo)
    def out(self):
        # Outward-round only for compact serialization; assertions use the full
        # exact fractions, whose denominators can contain thousands of digits.
        scale=10**14
        lo=F(self.lo.numerator*scale//self.lo.denominator,scale)
        hi=F(-((-self.hi.numerator*scale)//self.hi.denominator),scale)
        assert lo<=self.lo<=self.hi<=hi
        return {'lower':str(lo),'upper':str(hi),
                'approx_lower':float(lo),'approx_upper':float(hi)}


def atan_interval(x,n=50):
    x=F(x);term=x;s=term
    for k in range(1,n+1):
        term*= -x*x
        s+=term/(2*k+1)
    nxt=term*(-x*x)/(2*n+3)
    return I(min(s,s+nxt),max(s,s+nxt))


PI=16*atan_interval(F(1,5))-4*atan_interval(F(1,239))


def sqrt_interval(x):
    scale=10**70
    lo=isqrt(x.lo.numerator*scale*scale//x.lo.denominator)
    hi=isqrt(x.hi.numerator*scale*scale//x.hi.denominator)+1
    return I(F(lo,scale),F(hi,scale))


K=sqrt_interval(2*PI).reciprocal()


def exp_minus(x,n=90):
    x=F(x);term=F(1);s=term
    for k in range(1,n+1):
        term*= -x/k;s+=term
    nxt=term*(-x)/(n+1)
    assert x < n+1
    return I(min(s,s+nxt),max(s,s+nxt))


def phi_cdf(x,n=90):
    x=F(x);term=x;s=term
    for k in range(1,n+1):
        term*= -x*x/(2*k)
        s+=term/(2*k+1)
    nxt=term*(-x*x)/(2*(n+1))/(2*n+3)
    assert x*x < 2*(n+1)
    integ=I(min(s,s+nxt),max(s,s+nxt))
    return I(F(1,2))+K*integ


def rejection(b):
    return any(sum(j<k for j in b)>=k for k in range(1,5))


def main():
    # Rational brackets around Phi^{-1}(1-k/160), k=1,...,4.
    starts=[24977054744,22414027276,20802784525,19599639845]
    js=[I(0)];quantile_checks=[]
    for k,num in enumerate(starts,1):
        lo=F(num,10**10);hi=F(num+1,10**10);target=1-F(k,160)
        low_cdf=phi_cdf(lo);high_cdf=phi_cdf(hi)
        assert low_cdf.hi<target<high_cdf.lo
        # J(t)=2 c(t) phi(c(t)); interval multiplication is conservative.
        expi=I(exp_minus(hi*hi/2).lo,exp_minus(lo*lo/2).hi)
        js.append(2*I(lo,hi)*K*expi)
        quantile_checks.append({'k':k,'lo':str(lo),'hi':str(hi),'verified':True})
    js.append(I(0))
    hs=[js[i+1]-js[i] for i in range(5)]
    ws=[F(1,80)]*4+[F(19,20)]
    h2=I(0);h3=I(0);mass=F(0)
    for b in product(range(5),repeat=4):
        if not rejection(b):continue
        mass+=ws[b[0]]*ws[b[1]]*ws[b[2]]*ws[b[3]]
        h2+=hs[b[0]]*hs[b[1]]*ws[b[2]]*ws[b[3]]
        h3+=hs[b[0]]*hs[b[1]]*hs[b[2]]*ws[b[3]]
    assert mass==F(1,20)
    assert h2.hi/2 < -F(57,25000)
    assert -F(1,10000)<h3.lo<=h3.hi<F(1,10000)
    # Remainder bound and final algebra, all rational.
    alpha=F(1,20);qmax=F(1,250)
    assert alpha*(1-alpha)*F(35,8)/(1-2*qmax) < F(23,50)**2
    assert qmax < F(1,15)**2
    margin=F(57,25000)-F(1,150000)-F(23,50)*qmax
    assert margin > F(1,2500)
    result={'scope':'LOCAL ONLY: q=sum_{i<j} rho_ij^2 <= 1/250',
            'quantiles':quantile_checks,'independent_mass':str(mass),
            'h2':h2.out(),'h3':h3.out(),
            'h2_half_upper_bound':'-57/25000','h3_absolute_upper_bound':'1/10000',
            'probability_bound':'F(Sigma) <= 1/20 - q/2500',
            'rational_margin_before_relaxation':str(margin),'all_assertions_passed':True}
    Path(__file__).with_name('local_certificate.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('h2','h3')},indent=2))
    print('h2 interval',float(h2.lo),float(h2.hi))
    print('h3 interval',float(h3.lo),float(h3.hi))


if __name__=='__main__':main()
