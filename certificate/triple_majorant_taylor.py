"""Higher-order interval Price jets for arbitrary triple-bin majorants.

Taylor coefficient n denotes the nth directional derivative divided by n!.
This is local-bound infrastructure, not a complete covariance cover.
"""
import numpy as np
from numba import njit
from interval_arithmetic import Interval as I
from interval_taylor import constant,plus,minus,times,quotient,square_root,negative_exponential
from normal_taylor import scale,normal_cdf
from weighted_interval_fast import add,sub,mul
from triple_majorant_intervals import EDGE_MAP


@njit(cache=True)
def core(rhos,stencil,pairs,baseline,cutlo,cuthi,pl,pu,el,eu,k,k2):
    order=rhos.shape[1]-1;one=constant((1.,1.),order);out=np.zeros_like(rhos)
    edges=((0,1),(0,2),(1,2));corr=np.zeros((3,3,order+1,2))
    for i in range(3):corr[i,i]=one
    for e in range(3):
        i,j=edges[e];corr[i,j]=rhos[e];corr[j,i]=rhos[e]
    for e in range(3):
        i,j=edges[e];other=3-i-j;rho=rhos[e]
        pd=scale(plus(one,rho),(2.,2.));md=scale(minus(one,rho),(2.,2.))
        if pd[0,0]<=0 or md[0,0]<=0:return np.full_like(out,np.nan)
        cp=plus(corr[other,i],corr[other,j]);cm=minus(corr[other,i],corr[other,j])
        var=minus(minus(one,quotient(times(cp,cp),pd)),quotient(times(cm,cm),md))
        var[0,1]=min(1.,var[0,1])
        # Pure pair components need no conditional variance.
        has_boundary=False
        for row in stencil:
            if row[0]==e:has_boundary=True
        if has_boundary and var[0,0]<=0:return np.full_like(out,np.nan)
        sd=square_root(var) if has_boundary else one
        den=minus(one,times(rho,rho))
        if den[0,0]<=0:return np.full_like(out,np.nan)
        root=square_root(den)
        for a in range(4):
            for b in range(4):
                for sign in (-1,1):
                    x=(cutlo[a],cuthi[a]);y=mul((cutlo[b],cuthi[b]),(float(sign),float(sign)))
                    diff=(0.,0.) if a==b and sign==1 else sub(x,y)
                    total=(0.,0.) if a==b and sign==-1 else add(x,y)
                    dj=constant(diff,order);tj=constant(total,order)
                    exponent=scale(plus(quotient(times(dj,dj),minus(one,rho)),quotient(times(tj,tj),plus(one,rho))),(.25,.25))
                    density=quotient(scale(negative_exponential(exponent,el,eu),k2),root)
                    conditional=constant((0.,0.),order)
                    for row in pairs:
                        if row[0]==e and row[1]==a and row[2]==b and row[3]==sign:
                            conditional=plus(conditional,constant((float(row[4]),float(row[4])),order))
                    if has_boundary:
                        mean=plus(quotient(times(cp,tj),pd),quotient(times(cm,dj),md))
                        for row in stencil:
                            if row[0]!=e or row[1]!=a or row[2]!=b or row[4]!=sign:continue
                            u=row[3];w=float(row[5]);cut=constant((cutlo[u],cuthi[u]),order)
                            high=quotient(minus(cut,mean),sd)
                            low=quotient(minus(scale(cut,(-1.,-1.)),mean),sd)
                            tail=plus(minus(one,normal_cdf(high,pl,pu,el,eu,k)),normal_cdf(low,pl,pu,el,eu,k))
                            tail[0,0]=max(0.,tail[0,0]);tail[0,1]=min(1.,tail[0,1])
                            conditional=minus(conditional,scale(tail,(w,w)))
                    out[e]=plus(out[e],times(density,conditional))
    return out


def gradient(model,anchor,direction,left=0.,right=0.,order=4):
    assert 1<=order<=8
    components=getattr(model,'components',list(zip(model.evaluators,EDGE_MAP)))
    denom=getattr(model,'gradient_denominator',model.denominator)
    result=[[I(0) for n in range(order+1)] for e in range(6)]
    for evaluator,mapping in components:
        rhos=np.zeros((3,order+1,2))
        for j,e in enumerate(mapping):
            x=anchor[e] if isinstance(anchor[e],I) else I.fraction(anchor[e])
            d=direction[e] if isinstance(direction[e],I) else I.fraction(direction[e])
            rhos[j,0,:]=(x+I(left,right)*d).report();rhos[j,1,:]=d.report()
        values=core(rhos,*evaluator.args)
        if not np.isfinite(values).all():return None
        for j,e in enumerate(mapping):
            for n in range(order+1):result[e][n]=result[e][n]+I(*values[j,n])/denom
    return result


def higher_risk(cell,box,order=4):
    """F Taylor polynomial through order, with order+1 remainder."""
    offsets=[x-a for x,a in zip(box,cell.anchor)]
    local=gradient(cell.model,cell.anchor,offsets,order=order)
    wide=gradient(cell.model,cell.anchor,offsets,0.,1.,order=order)
    if local is None or wide is None:return None
    linear=sum((x*g for x,g in zip(offsets,cell.gradient)),I(0));quad=I(0)
    for i in range(6):
        for j in range(i,6):
            term=offsets[i].square()/2 if i==j else offsets[i]*offsets[j]
            quad=quad+cell.hessian[i][j]*term
    polynomial=linear+quad;terms=[linear.report(),quad.report()]
    for n in range(2,order):
        term=sum((dx*row[n] for dx,row in zip(offsets,local)),I(0))/(n+1)
        polynomial=polynomial+term;terms.append(term.report())
    remainder=sum((dx*row[order] for dx,row in zip(offsets,wide)),I(0))/(order+1)
    bound=polynomial+I(0,max(0.,float(remainder.hi)))
    return {'order':order,'terms':terms,'remainder':remainder.report(),'risk_upper':float(bound.hi)}


if __name__=='__main__':
    import json,time,math
    from fractions import Fraction as F
    from pathlib import Path
    from triple_majorant_intervals import TripleMajorant
    from triple_majorant_cells import MajorantCell
    from covariance_path import EDGES
    root=Path(__file__).parent;source=json.loads((root/'triple_marginal_lp_diagnostics.json').read_text());records=[];start=time.time();checks=0
    for row in source['records'][1:6]:
        anchor=[F(str(row['matrix'][i][j])) for i,j in EDGES]
        model=TripleMajorant(row['dual']['coefficients']);cell=MajorantCell(model,anchor)
        direction=[I(.001*(e+1)) for e in range(6)]
        new=gradient(model,cell.anchor,direction,order=4)
        old=model.gradient(direction,0.,0.,True,anchor=cell.anchor)
        for e in range(6):
            for n in range(3):
                x=new[e][n];y=old[e][n]/math.factorial(n)
                assert x.lo<=y.hi and y.lo<=x.hi,(row['name'],e,n,x.report(),y.report())
                checks+=1
        radius=F(1,20);box=[I(float(I.fraction(x-radius).lo),float(I.fraction(x+radius).hi)) for x in anchor]
        risks=[higher_risk(cell,box,order) for order in (3,4,5)]
        record={'name':row['name'],'radius':str(radius),'risks':risks};records.append(record)
        print(json.dumps(record),flush=True)
        (root/'triple_majorant_taylor_diagnostics.json').write_text(json.dumps({'scope':'Local diagnostics, not a global cover','jet_overlap_checks':checks,'records':records,'elapsed':time.time()-start},indent=2))
