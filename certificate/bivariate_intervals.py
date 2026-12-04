"""Rigorous-value prototype for bivariate standard-normal CDFs.

Uses a finite Hermite series, an L2 tail bound, and a perfect-correlation
comparison. Bounds can be wide; no requested accuracy is assumed. This is
infrastructure for a future four-dimensional cover, not such a cover.
"""
import math
import numpy as np
from numba import njit
from weighted_interval_fast import (add,sub,neg,mul,div,sq,root,clip,dn,up,
                                   cdf_point,exp_minus)
from interval_arithmetic import Tables,Interval as I
from bivariate_endpoint_integral import integral as endpoint_integral


@njit(cache=True)
def indicator_hermite(x,n,el,eu,k):
    """u_j(x)=phi(x) He_(j-1)(x)/sqrt(j!), j>=1.

    Mehler's formula with r=(j-1)/j gives |u_j(x)|<=exp(-x^2/4).
    This independently valid bound also controls interval recurrence growth.
    """
    out=np.zeros((n+1,2));xx=(x,x)
    exponent=clip(div(sq(xx),(4.,4.)),0.,np.inf)
    envelope=exp_minus(exponent,el,eu)[1]
    if abs(x)>12:
        for j in range(1,n+1):out[j,0]=-envelope;out[j,1]=envelope
        return out
    phi=mul(k,exp_minus(clip(div(sq(xx),(2.,2.)),0.,np.inf),el,eu))
    out[1,0]=phi[0];out[1,1]=phi[1]
    if n>=2:
        value=div(mul(xx,phi),root((2.,2.)));out[2,0]=value[0];out[2,1]=value[1]
    for j in range(2,n):
        first=div(mul(xx,(out[j,0],out[j,1])),root((float(j+1),float(j+1))))
        coefficient=div((float(j-1),float(j-1)),root((float(j*(j+1)),float(j*(j+1)))))
        second=mul(coefficient,(out[j-1,0],out[j-1,1]))
        value=clip(sub(first,second),-envelope,envelope)
        out[j+1,0]=value[0];out[j+1,1]=value[1]
    return out


@njit(cache=True)
def marginal_bounds(h,k,pl,pu):
    ph=cdf_point(h,pl,pu);pk=cdf_point(k,pl,pu)
    lower=max(0.,sub(add(ph,pk),(1.,1.))[0]);upper=min(ph[1],pk[1])
    return ph,pk,(lower,upper)


@njit(cache=True)
def positive_point(h,k,r,n,pl,pu,el,eu,normalizer,k2):
    assert 0<=r<=1
    ph,pk,frechet=marginal_bounds(h,k,pl,pu)
    if frechet[1]-frechet[0]<1e-12:return frechet
    if r==1:return cdf_point(min(h,k),pl,pu)
    independent=mul(ph,pk)
    if r==0:return clip(independent,frechet[0],frechet[1])
    used=1;choice_power=r
    while used<n and choice_power>1e-10:
        used+=1;choice_power*=r
    uh=indicator_hermite(h,used,el,eu,normalizer)
    uk=indicator_hermite(k,used,el,eu,normalizer)
    value=independent;power=(r,r);squares_h=(0.,0.);squares_k=(0.,0.)
    for j in range(1,used+1):
        a=(uh[j,0],uh[j,1]);b=(uk[j,0],uk[j,1])
        value=add(value,mul(power,mul(a,b)))
        power=mul(power,(r,r));squares_h=add(squares_h,sq(a));squares_k=add(squares_k,sq(b))
    variance_h=clip(mul(ph,sub((1.,1.),ph)),0.,.25)
    variance_k=clip(mul(pk,sub((1.,1.),pk)),0.,.25)
    residual_h=max(0.,up(variance_h[1]-squares_h[0]))
    residual_k=max(0.,up(variance_k[1]-squares_k[0]))
    remainder=mul(power,root(clip(mul((0.,residual_h),(0.,residual_k)),0.,np.inf)))[1]
    value=add(value,(-remainder,remainder))
    # Integral from r to 1 of the Plackett density. The difference-square
    # exponent can be retained uniformly over this interval. The elementary
    # bound acos(r)<=2*sqrt((1-r)/(1+r)) avoids a transcendental library call.
    one=(1.,1.);rr=(r,r);gap=sub((h,h),(k,k))
    exponent=clip(div(sq(gap),mul((4.,4.),sub(one,rr))),0.,np.inf)
    loss=mul(mul(mul((2.,2.),k2),root(div(sub(one,rr),add(one,rr)))),exp_minus(exponent,el,eu))
    limiting=cdf_point(min(h,k),pl,pu)
    lower=max(frechet[0],independent[0],sub(limiting,loss)[0],value[0])
    upper=min(frechet[1],limiting[1],value[1])
    if upper-lower>2e-8:
        integral_low,integral_high,_=endpoint_integral(h,k,r,2e-9,256,el,eu,k2)
        endpoint=sub(limiting,(integral_low,integral_high))
        lower=max(lower,endpoint[0]);upper=min(upper,endpoint[1])
    assert lower<=upper
    return lower,upper


@njit(cache=True)
def point_cdf(h,k,r,n,pl,pu,el,eu,normalizer,k2):
    assert -1<=r<=1
    ph,pk,frechet=marginal_bounds(h,k,pl,pu)
    if frechet[1]-frechet[0]<1e-12:return frechet
    if r>=0:return positive_point(h,k,r,n,pl,pu,el,eu,normalizer,k2)
    reflected=positive_point(h,-k,-r,n,pl,pu,el,eu,normalizer,k2)
    return clip(sub(ph,reflected),frechet[0],frechet[1])


@njit(cache=True)
def interval_cdf(h,k,r,n,pl,pu,el,eu,normalizer,k2):
    # A bivariate Gaussian CDF increases in each threshold and correlation.
    lower=point_cdf(h[0],k[0],r[0],n,pl,pu,el,eu,normalizer,k2)[0]
    upper=point_cdf(h[1],k[1],r[1],n,pl,pu,el,eu,normalizer,k2)[1]
    assert lower<=upper
    return lower,upper


class BivariateTables:
    def __init__(self,tables=None,terms=64):
        assert 1<=terms<=512
        self.tables=tables or Tables();self.terms=terms;t=self.tables
        self.args=(terms,t.phi_lower,t.phi_upper,t.exp_lower,t.exp_upper,
                   (float(t.k.lo),float(t.k.hi)),(float(t.k2.lo),float(t.k2.hi)))
    def point(self,h,k,r):return I(*point_cdf(float(h),float(k),float(r),*self.args))
    def cdf(self,h,k,r):
        return I(*interval_cdf((float(h.lo),float(h.hi)),(float(k.lo),float(k.hi)),
                              (float(r.lo),float(r.hi)),*self.args))


@njit(cache=True)
def batch_cdf(hlo,hhi,klo,khi,rlo,rhi,n,pl,pu,el,eu,normalizer,k2):
    out=np.empty((len(hlo),2))
    for i in range(len(hlo)):
        value=interval_cdf((hlo[i],hhi[i]),(klo[i],khi[i]),(rlo[i],rhi[i]),n,pl,pu,el,eu,normalizer,k2)
        out[i,0]=value[0];out[i,1]=value[1]
    return out


if __name__=='__main__':
    import time
    b=BivariateTables();started=time.time()
    for r in [0.,.3,.7,.9,.99,.9999,1.,-.5,-1.]:
        value=b.point(-2.,-2.,r)
        print(r,value.report(),'width',float(value.width()),flush=True)
    print('elapsed including compilation',time.time()-started)
