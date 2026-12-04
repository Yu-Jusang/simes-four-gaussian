"""Outward covariance-gradient prototype for four two-sided tests.

This provides individual derivative enclosures, not a global probability
bound or a completed four-dimensional covariance cover.
"""
from functools import lru_cache
from fractions import Fraction
import numpy as np
from numba import njit
from interval_arithmetic import Interval as I,Tables
from weighted_interval_path import CUT
from weighted_interval_fast import absolute_tail,pair_gradient_range
from covariance_path import STENCIL,EDGES
from bivariate_intervals import BivariateTables,batch_cdf


@lru_cache(None)
def baseline_stencil():
    coefficients={}
    for a,b,u,v,sign,w in STENCIL:
        key=(0,a,b,sign);coefficients[key]=coefficients.get(key,0)+w*(79-u)*(79-v)
    return np.array([(*key,value) for key,value in sorted(coefficients.items()) if value],dtype=np.int64)


@njit(cache=True)
def batch_absolute_tail(cutlo,cuthi,meanlo,meanhi,sdlo,sdhi,pl,pu):
    out=np.empty((len(cutlo),2))
    for i in range(len(cutlo)):
        t=absolute_tail((cutlo[i],cuthi[i]),(meanlo[i],meanhi[i]),(sdlo,sdhi),pl,pu)
        out[i,0]=t[0];out[i,1]=t[1]
    return out


class QuadGradient:
    def __init__(self,tables=None,terms=64):
        self.tables=tables or Tables();self.bivariate=BivariateTables(self.tables,terms)
    def gradient(self,edges):
        edges=[x if isinstance(x,I) else I.fraction(x) for x in edges]
        covariance=[[I(1) if i==j else None for j in range(4)] for i in range(4)]
        for (i,j),r in zip(EDGES,edges):covariance[i][j]=covariance[j][i]=r
        a,b,u,v,sign,w=STENCIL.T;t=self.tables;ans=[]
        x=CUT[a];y=CUT[b]*sign
        difference=x-y;total=x+y
        same=a==b
        difference.lo[same&(sign==1)]=0;difference.hi[same&(sign==1)]=0
        total.lo[same&(sign==-1)]=0;total.hi[same&(sign==-1)]=0
        for e,(i,j) in enumerate(EDGES):
            other=[k for k in range(4) if k not in (i,j)];rho=edges[e]
            plus=2*(1+rho);minus=2*(1-rho)
            cp=[covariance[k][i]+covariance[k][j] for k in other]
            cm=[covariance[k][i]-covariance[k][j] for k in other]
            variance=[(1-p.square()/plus-m.square()/minus).clip(0,1) for p,m in zip(cp,cm)]
            sd=[z.sqrt() for z in variance]
            residual_covariance=covariance[other[0]][other[1]]-cp[0]*cp[1]/plus-cm[0]*cm[1]/minus
            denominator=(sd[0]*sd[1]).clip(0,np.inf)
            conditional_rho=residual_covariance.divide_nonnegative(denominator).clip(-1,1)
            means=[p*total/plus+m*difference/minus for p,m in zip(cp,cm)]
            cuts=[CUT[u],CUT[v]];tails=[];high=[];low=[]
            for cut,mean,s in zip(cuts,means,sd):
                values=batch_absolute_tail(cut.lo,cut.hi,mean.lo,mean.hi,float(s.lo),float(s.hi),t.phi_lower,t.phi_upper)
                tails.append(I(values[:,0],values[:,1]))
                high.append((cut-mean).divide_nonnegative(s));low.append((-cut-mean).divide_nonnegative(s))
            first=[-high[0],low[0],-high[0],low[0]]
            second=[-high[1],low[1],low[1],-high[1]]
            correlations=[conditional_rho,conditional_rho,-conditional_rho,-conditional_rho]
            n=len(STENCIL)
            values=batch_cdf(np.concatenate([z.lo for z in first]),np.concatenate([z.hi for z in first]),
                             np.concatenate([z.lo for z in second]),np.concatenate([z.hi for z in second]),
                             np.concatenate([np.full(n,float(z.lo)) for z in correlations]),
                             np.concatenate([np.full(n,float(z.hi)) for z in correlations]),*self.bivariate.args).reshape(4,n,2)
            both=I(values[0,:,0],values[0,:,1])
            for k in range(1,4):both=both+I(values[k,:,0],values[k,:,1])
            both=both.clip(np.maximum(0,(tails[0]+tails[1]-1).lo),np.minimum(tails[0].hi,tails[1].hi))
            tau0=I.fraction(Fraction(1,80))*(u+1);tau1=I.fraction(Fraction(1,80))*(v+1)
            centered=(tau0-tails[0])+(tau1-tails[1])+(both-tau0*tau1)
            exponent=(difference.square()/(1-rho)+total.square()/(1+rho))/4
            density=t.exp_minus(exponent.clip(0,np.inf))*t.k2/(1-rho.square()).sqrt()
            residual=(density*centered*w).sum()
            baseline=pair_gradient_range((float(rho.lo),float(rho.hi)),baseline_stencil(),0,
                                         CUT.lo,CUT.hi,t.exp_lower,t.exp_upper,
                                         (float(t.k2.lo),float(t.k2.hi)),6400.)
            ans.append(residual+I(*baseline))
        return ans


if __name__=='__main__':
    import time
    from covariance_path import gradient
    q=QuadGradient();matrices=[]
    c=np.eye(4);c[0,1]=c[1,0]=.5;matrices.append(c)
    matrices.append(np.full((4,4),.2)+.8*np.eye(4))
    matrices.append(np.array([[1,.6,.2,.1],[.6,1,-.1,.2],[.2,-.1,1,.3],[.1,.2,.3,1]]))
    for c in matrices:
        start=time.time();bounds=q.gradient([c[i,j] for i,j in EDGES]);floating=gradient(c,128)
        print('seconds',time.time()-start,'bounds',[v.report() for v in bounds],flush=True)
        assert all(v.lo-1e-10<=x<=v.hi+1e-10 for v,x in zip(bounds,floating)),floating
        print('floating',floating,flush=True)
