"""Normalized interval Taylor coefficients through a fixed finite order.

Coefficient n encloses f^(n)(x)/n!, including when x ranges over an
interval. Basic operations reuse the outward scalar interval kernel.
"""
import numpy as np
from numba import njit
from weighted_interval_fast import add,sub,mul,div,neg,root,exp_minus


@njit(cache=True)
def constant(value,order):
    out=np.zeros((order+1,2));out[0,0]=value[0];out[0,1]=value[1];return out
@njit(cache=True)
def variable(value,order):
    out=constant(value,order);out[1,0]=1.;out[1,1]=1.;return out
@njit(cache=True)
def zero(a):return a[0]==0. and a[1]==0.
@njit(cache=True)
def accumulate(a,b):
    if zero(a):return b
    if zero(b):return a
    return add(a,b)
@njit(cache=True)
def plus(a,b):
    out=np.empty_like(a)
    for n in range(len(a)):
        z=accumulate((a[n,0],a[n,1]),(b[n,0],b[n,1]));out[n,0]=z[0];out[n,1]=z[1]
    return out
@njit(cache=True)
def minus(a,b):
    out=np.empty_like(a)
    for n in range(len(a)):
        z=accumulate((a[n,0],a[n,1]),(-b[n,1],-b[n,0]));out[n,0]=z[0];out[n,1]=z[1]
    return out
@njit(cache=True)
def times(a,b):
    out=np.empty_like(a)
    for n in range(len(a)):
        total=(0.,0.)
        for k in range(n+1):
            x=(a[k,0],a[k,1]);y=(b[n-k,0],b[n-k,1])
            if not zero(x) and not zero(y):total=accumulate(total,mul(x,y))
        out[n,0]=total[0];out[n,1]=total[1]
    return out
@njit(cache=True)
def reciprocal(a):
    out=np.zeros_like(a);initial=div((1.,1.),(a[0,0],a[0,1]));out[0,0]=initial[0];out[0,1]=initial[1]
    for n in range(1,len(a)):
        total=(0.,0.)
        for k in range(1,n+1):
            x=(a[k,0],a[k,1]);y=(out[n-k,0],out[n-k,1])
            if not zero(x) and not zero(y):total=accumulate(total,mul(x,y))
        z=neg(mul(initial,total)) if not zero(total) else (0.,0.)
        out[n,0]=z[0];out[n,1]=z[1]
    return out
@njit(cache=True)
def quotient(a,b):return times(a,reciprocal(b))
@njit(cache=True)
def square_root(a):
    out=np.zeros_like(a);initial=root((a[0,0],a[0,1]));out[0,0]=initial[0];out[0,1]=initial[1]
    denominator=mul((2.,2.),initial)
    for n in range(1,len(a)):
        total=(0.,0.)
        for k in range(1,n):
            x=(out[k,0],out[k,1]);y=(out[n-k,0],out[n-k,1])
            if not zero(x) and not zero(y):total=accumulate(total,mul(x,y))
        numerator=sub((a[n,0],a[n,1]),total)
        z=div(numerator,denominator);out[n,0]=z[0];out[n,1]=z[1]
    return out
@njit(cache=True)
def negative_exponential(a,el,eu):
    out=np.zeros_like(a);initial=exp_minus((max(0.,a[0,0]),a[0,1]),el,eu)
    out[0,0]=initial[0];out[0,1]=initial[1]
    for n in range(1,len(a)):
        total=(0.,0.)
        for k in range(1,n+1):
            x=(a[k,0],a[k,1]);y=(out[n-k,0],out[n-k,1])
            if not zero(x) and not zero(y):total=accumulate(total,mul((float(k),float(k)),mul(x,y)))
        z=neg(div(total,(float(n),float(n)))) if not zero(total) else (0.,0.)
        out[n,0]=z[0];out[n,1]=z[1]
    return out
