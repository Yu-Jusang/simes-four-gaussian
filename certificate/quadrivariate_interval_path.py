"""Validated path integration prototype for four two-sided Gaussian tests.

This file certifies only explicitly evaluated paths, not the full elliptope.
Second directional derivatives use analytic bivariate-CDF partial derivatives.
"""
import numpy as np
from interval_arithmetic import Interval as I,Jet,DerivativeUnavailable
from quadrivariate_interval_gradient import QuadGradient
from bivariate_intervals import batch_cdf
from covariance_path import STENCIL,EDGES
from weighted_interval_path import CUT,enclose


def bivariate_jet(h,k,r,evaluator):
    t=evaluator.tables
    n=h.v.lo.size
    rholo=np.broadcast_to(r.v.lo,(n,));rhohi=np.broadcast_to(r.v.hi,(n,))
    if np.any(rholo<=-1) or np.any(rhohi>=1):raise DerivativeUnavailable()
    values=batch_cdf(h.v.lo,h.v.hi,k.v.lo,k.v.hi,rholo,rhohi,*evaluator.bivariate.args)
    val=I(values[:,0],values[:,1]);x=h.v;y=k.v;rho=r.v
    den=(1-rho.square()).clip(0,1)
    if np.any(den.lo<=0):raise DerivativeUnavailable()
    sd=den.sqrt()
    ph=t.k*t.exp_minus((x.square()/2).clip(0,np.inf))
    pk=t.k*t.exp_minus((y.square()/2).clip(0,np.inf))
    fh=ph*t.cdf((y-rho*x)/sd);fk=pk*t.cdf((x-rho*y)/sd)
    exponent=((x-y).square()/(1-rho)+(x+y).square()/(1+rho))/4
    density=t.k2*t.exp_minus(exponent.clip(0,np.inf))/sd
    fhh=-x*fh-rho*density;fkk=-y*fk-rho*density
    fhr=density*(rho*y-x)/den;fkr=density*(rho*x-y)/den
    frr=density*(rho/den-(x-y).square()/(4*(1-rho).square())
                 +(x+y).square()/(4*(1+rho).square()))
    first=fh*h.d+fk*k.d+density*r.d
    second=(fh*h.dd+fk*k.dd+density*r.dd+fhh*h.d.square()+fkk*k.d.square()
            +frr*r.d.square()+2*density*h.d*k.d+2*fhr*h.d*r.d+2*fkr*k.d*r.d)
    return Jet(val,first,second)


class QuadPath(QuadGradient):
    def gradient_jets(self,edges):
        covariance=[[Jet(1) if i==j else None for j in range(4)] for i in range(4)]
        for (i,j),r in zip(EDGES,edges):covariance[i][j]=covariance[j][i]=r
        a,b,u,v,sign,w=STENCIL.T;t=self.tables;ans=[]
        x=CUT[a];y=CUT[b]*sign;difference=x-y;total=x+y;same=a==b
        difference.lo[same&(sign==1)]=0;difference.hi[same&(sign==1)]=0
        total.lo[same&(sign==-1)]=0;total.hi[same&(sign==-1)]=0
        for e,(i,j) in enumerate(EDGES):
            other=[k for k in range(4) if k not in (i,j)];rho=edges[e]
            plus=2*(1+rho);minus=2*(1-rho)
            cp=[covariance[k][i]+covariance[k][j] for k in other]
            cm=[covariance[k][i]-covariance[k][j] for k in other]
            variance=[(1-p.square()/plus-m.square()/minus).clip_value(0,1) for p,m in zip(cp,cm)]
            sd=[z.sqrt() for z in variance]
            residual=covariance[other[0]][other[1]]-cp[0]*cp[1]/plus-cm[0]*cm[1]/minus
            conditional_rho=(residual/(sd[0]*sd[1])).clip_value(-1,1)
            means=[p*total/plus+m*difference/minus for p,m in zip(cp,cm)]
            high=[(Jet(cut)-mean)/s for cut,mean,s in zip([CUT[u],CUT[v]],means,sd)]
            low=[(-Jet(cut)-mean)/s for cut,mean,s in zip([CUT[u],CUT[v]],means,sd)]
            rect=(bivariate_jet(high[0],high[1],conditional_rho,self)
                  -bivariate_jet(low[0],high[1],conditional_rho,self)
                  -bivariate_jet(high[0],low[1],conditional_rho,self)
                  +bivariate_jet(low[0],low[1],conditional_rho,self)).clip_value(0,1)
            exponent=(Jet(difference.square())/(1-rho)+Jet(total.square())/(1+rho))/4
            density=t.exp_minus(exponent.clip_value(0,np.inf))*t.k2/(1-rho.square()).sqrt()
            ans.append((density*rect*w).sum())
        return ans

    def integrand(self,base,left,right,jets=False):
        if jets:
            edges=[Jet(I(left,right),1,0)*r for r in base]
            grad=self.gradient_jets(edges);result=Jet(0)
        else:
            grad=self.gradient([I(left,right)*r for r in base]);result=I(0)
        for r,g in zip(base,grad):result=result+g*r
        return result


if __name__=='__main__':
    import json,time
    from pathlib import Path
    from fractions import Fraction as F
    evaluator=QuadPath();results=[]
    for base in [(F(1,2),F(0),F(0),F(0),F(0),F(0)),tuple([F(1,5)]*6),
                 (F(3,5),F(1,5),F(1,10),F(-1,10),F(1,5),F(3,10))]:
        out=enclose(base,evaluator=evaluator,tables=evaluator.tables,max_segments=256,
                    tolerance=1e-6,stop_if_valid=True)
        out['edges']=[str(x) for x in base];results.append(out)
        print(json.dumps({k:v for k,v in out.items() if k!='segment_data'}),flush=True)
    Path(__file__).with_name('quadrivariate_interval_point_checks.json').write_text(json.dumps(
        {'scope':'Three isolated four-test point bounds, not a global cover','results':results},indent=2))
