"""Deterministic floating-point covariance-path integration.

Price's derivative identity is exact; the quadratures here are NOT interval
arithmetic. Reported quadrature errors exclude error in bivariate CDF calls.
This is a diagnostic independent of the spherical randomized-QMC engine.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from functools import lru_cache
from itertools import combinations
import numpy as np
from scipy import integrate,special,stats
from numpy.polynomial.legendre import leggauss

CUT=stats.norm.isf(np.arange(1,5)/160)
EDGES=list(combinations(range(4),2))


def rejection(b):
    return int(any(sum(x<k for x in b)>=k for k in range(1,5)))


def stencil():
    entries=[]
    for a in range(4):
        for b in range(4):
            d=np.array([[rejection([a,b,u,v])-rejection([a+1,b,u,v])
                         -rejection([a,b+1,u,v])+rejection([a+1,b+1,u,v])
                         for v in range(1,5)] for u in range(1,5)])
            padded=np.pad(d,((1,0),(1,0)))
            w=padded[1:,1:]-padded[:-1,1:]-padded[1:,:-1]+padded[:-1,:-1]
            for u,v in zip(*np.where(w)):
                for sign in [1,-1]:entries.append((a,b,u,v,sign,2*sign*w[u,v]))
    return np.array(entries)


STENCIL=stencil()


@lru_cache(None)
def quadrature(n):return leggauss(n)


def bvn_cdf(h,k,rho,n=64):
    h,k=np.broadcast_arrays(np.asarray(h),np.asarray(k))
    if abs(rho)<1e-16:return special.ndtr(h)*special.ndtr(k)
    nodes,weights=quadrature(n)
    angle=np.arcsin(rho)
    theta=angle*(nodes+1)/2
    z=np.sin(theta)
    exponent=-(h[...,None]-k[...,None])**2/(4*(1-z))-(h[...,None]+k[...,None])**2/(4*(1+z))
    correction=angle/(4*np.pi)*(np.exp(exponent)@weights)
    return special.ndtr(h)*special.ndtr(k)+correction


def gradient(c,n=64):
    ans=[]
    a,b,u,v,sign,w=STENCIL.T
    x=CUT[a];y=sign*CUT[b]
    for i,j in EDGES:
        others=[k for k in range(4) if k not in (i,j)]
        rho=c[i,j];den=1-rho*rho
        assert den>0
        inv=np.array([[1,-rho],[-rho,1]])/den
        cross=c[np.ix_(others,[i,j])]
        regression=cross@inv
        residual=c[np.ix_(others,others)]-regression@cross.T
        sd=np.sqrt(np.maximum(np.diag(residual),1e-30))
        conditional_rho=np.clip(residual[0,1]/np.prod(sd),-1+1e-15,1-1e-15)
        mean0=regression[0,0]*x+regression[0,1]*y
        mean1=regression[1,0]*x+regression[1,1]*y
        high0=(CUT[u]-mean0)/sd[0];low0=(-CUT[u]-mean0)/sd[0]
        high1=(CUT[v]-mean1)/sd[1];low1=(-CUT[v]-mean1)/sd[1]
        hs=np.stack([high0,low0,high0,low0])
        ks=np.stack([high1,high1,low1,low1])
        rect=np.array([1,-1,-1,1])@bvn_cdf(hs,ks,conditional_rho,n)
        density=np.exp(-((x-y)**2/(4*(1-rho))+(x+y)**2/(4*(1+rho))))/(2*np.pi*np.sqrt(den))
        ans.append(float(np.sum(w*density*rect)))
    return np.array(ans)


def probability(c,n=64,epsabs=1e-9):
    a=c-np.eye(4)
    off=np.array([a[i,j] for i,j in EDGES])
    fn=lambda t:float(gradient(np.eye(4)+t*a,n)@off)
    value,error=integrate.quad(fn,0,1,epsabs=epsabs,epsrel=1e-8,limit=150)
    return .05+value,error


if __name__=='__main__':
    import time
    for rho in [0,.28,.6,.9]:
        c=np.eye(4);c[0,1]=c[1,0]=rho
        start=time.time()
        print(rho,probability(c),gradient(c),time.time()-start,flush=True)
