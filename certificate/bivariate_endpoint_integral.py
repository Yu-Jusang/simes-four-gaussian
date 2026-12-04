"""Validated endpoint integral for positive-correlation bivariate CDFs.

Prototype: every returned interval is retained even if the requested width
is not achieved. Uses an eighth-derivative Taylor remainder, not the error
estimate of an ordinary floating quadrature routine.
"""
import numpy as np
from numba import njit
from weighted_interval_fast import add,sub,mul,div,sq,root,clip,exp_minus,cdf_point,dn,up
from interval_taylor import (constant,variable,plus,minus,times,quotient,
                             square_root,negative_exponential)


@njit(cache=True)
def parameters(h,k,r):
    d=clip(sub((1.,1.),(r,r)),0.,1.)
    a=(0.,0.) if h==k else clip(div(sq(sub((h,h),(k,k))),(4.,4.)),0.,np.inf)
    b=clip(div(sq(add((h,h),(k,k))),(4.,4.)),0.,np.inf)
    return d,a,b


@njit(cache=True)
def integrand_range(left,right,d,a,b,el,eu,k2):
    s=(left,right);u2=mul(d,sq(s));den=sub((2.,2.),u2)
    prefactor=div(mul(mul((2.,2.),k2),root(d)),root(den))
    if a[1]==0:
        exponent=clip(div(b,den),0.,np.inf)
        return mul(prefactor,exp_minus(exponent,el,eu))
    if left==0:
        if u2[1]<=0:return (0.,0.)
        exponent=clip(div(a,(u2[1],u2[1])),0.,np.inf)
        upper=mul(prefactor,exp_minus(exponent,el,eu))[1]
        return 0.,upper
    exponent=clip(add(div(a,u2),div(b,den)),0.,np.inf)
    return mul(prefactor,exp_minus(exponent,el,eu))


@njit(cache=True)
def integrand_jet(left,right,d,a,b,el,eu,k2):
    order=8;s=variable((left,right),order)
    u2=times(constant(d,order),times(s,s))
    den=minus(constant((2.,2.),order),u2)
    exponent=quotient(constant(b,order),den)
    if a[1]!=0:exponent=plus(exponent,quotient(constant(a,order),u2))
    factor=mul(mul((2.,2.),k2),root(d))
    return quotient(times(constant(factor,order),negative_exponential(exponent,el,eu)),square_root(den))


@njit(cache=True)
def segment(left,right,d,a,b,el,eu,k2):
    width=right-left;direct=mul(integrand_range(left,right,d,a,b,el,eu,k2),(width,width))
    if left==0 and a[1]!=0:return direct
    jet=integrand_jet(left,right,d,a,b,el,eu,k2)
    magnitude=max(abs(jet[8,0]),abs(jet[8,1]))
    if not np.isfinite(magnitude):return direct
    middle=left+width/2;point=integrand_jet(middle,middle,d,a,b,el,eu,k2)
    if not np.isfinite(point).all():return direct
    half=(width/2,width/2);power=(1.,1.);total=(0.,0.)
    for k in range(4):
        coefficient=(point[2*k,0],point[2*k,1])
        term=div(mul(coefficient,power),(float(2*k+1),float(2*k+1)))
        total=add(total,term);power=mul(power,sq(half))
    remainder=div(mul(mul((magnitude,magnitude),power),(width,width)),(9.,9.))[1]
    bound=add(mul(total,(width,width)),(-remainder,remainder))
    return max(direct[0],bound[0]),min(direct[1],bound[1])


@njit(cache=True)
def integral(h,k,r,tolerance,max_segments,el,eu,k2):
    assert 0<=r<1
    d,a,b=parameters(h,k,r)
    left=np.empty(max_segments);right=np.empty(max_segments)
    lower=np.empty(max_segments);upper=np.empty(max_segments)
    first=segment(0.,1.,d,a,b,el,eu,k2)
    left[0]=0.;right[0]=1.;lower[0]=first[0];upper[0]=first[1]
    low=first[0];high=first[1];count=1
    while count<max_segments and up(high-low)>tolerance:
        index=0;width=upper[0]-lower[0]
        for i in range(1,count):
            if upper[i]-lower[i]>width:index=i;width=upper[i]-lower[i]
        l=left[index];hgh=right[index];middle=l+(hgh-l)/2
        if not l<middle<hgh:break
        x=segment(l,middle,d,a,b,el,eu,k2);y=segment(middle,hgh,d,a,b,el,eu,k2)
        low=dn(dn(dn(low-lower[index])+x[0])+y[0])
        high=up(up(up(high-upper[index])+x[1])+y[1])
        left[index]=l;right[index]=middle;lower[index]=x[0];upper[index]=x[1]
        left[count]=middle;right[count]=hgh;lower[count]=y[0];upper[count]=y[1];count+=1
    return low,high,count


if __name__=='__main__':
    import time
    from interval_arithmetic import Tables
    t=Tables();k2=(float(t.k2.lo),float(t.k2.hi))
    for h,k,r in [(-2.,-2.,.99),(.3,.3,.95),(-2.,-1.9,.99),(0.,1e-7,.8)]:
        start=time.time();out=integral(h,k,r,1e-9,256,t.exp_lower,t.exp_upper,k2)
        p=cdf_point(min(h,k),t.phi_lower,t.phi_upper);answer=sub(p,out[:2])
        print(h,k,r,answer,'segments',out[2],'seconds',time.time()-start,flush=True)
