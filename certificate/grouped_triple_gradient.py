"""Group conditional bin probabilities before interval multiplication.

The four nested tail probabilities are optimized jointly over their
interval bounds and monotonicity constraints. This is a finite LP, solved
by outward-rounded dynamic programming over all possible vertex levels.
"""
from fractions import Fraction as F
from itertools import product,combinations
import numpy as np
from numba import njit
from symmetric_triple_cover import Function
from weighted_interval_fast import dn,up,add,sub,mul,div,sq,root,clip,exp_minus,absolute_tail,pair_gradient_range

@njit(cache=True)
def conditional_range(delta,tails):
    candidates=np.sort(tails.ravel())
    low=np.full(8,np.inf);high=np.full(8,-np.inf)
    for i in range(4):
        nextlow=np.full(8,np.inf);nexthigh=np.full(8,-np.inf)
        prefixlo=np.inf;prefixhi=-np.inf
        coefficient=float(delta[i]-delta[i+1])
        for j in range(8):
            if i:
                prefixlo=min(prefixlo,low[j]);prefixhi=max(prefixhi,high[j])
            else:prefixlo=0.;prefixhi=0.
            value=candidates[j]
            if tails[i,0]<=value<=tails[i,1]:
                term=mul((coefficient,coefficient),(value,value))
                if np.isfinite(prefixlo):nextlow[j]=dn(prefixlo+term[0])
                if np.isfinite(prefixhi):nexthigh[j]=up(prefixhi+term[1])
        low=nextlow;high=nexthigh
    lower=np.min(low);upper=np.max(high)
    if not np.isfinite(lower) or not np.isfinite(upper):return float(np.min(delta)),float(np.max(delta))
    return dn(float(delta[4])+lower),up(float(delta[4])+upper)

@njit(cache=True)
def refined_conditional_range(delta,mean,sd,cl,ch,pl,pu,original):
    """A union of four rectangles covers the original mean/sd rectangle."""
    if not np.isfinite(mean[0]+mean[1]+sd[0]+sd[1]):return original
    mm=mean[0]+(mean[1]-mean[0])/2;sm=sd[0]+(sd[1]-sd[0])/2
    if not mean[0]<=mm<=mean[1] or not sd[0]<=sm<=sd[1]:return original
    ml=(mean[0],mm);mh=(mm,mean[1]);sl=(sd[0],sm);sh=(sm,sd[1])
    lower=np.inf;upper=-np.inf
    for m in (ml,mh):
        for s in (sl,sh):
            tails=np.empty((4,2))
            for u in range(4):
                a,b=absolute_tail((cl[u],ch[u]),m,s,pl,pu);tails[u,0]=a;tails[u,1]=b
            a,b=conditional_range(delta,tails);lower=min(lower,a);upper=max(upper,b)
    return max(original[0],lower),min(original[1],upper)

@njit(cache=True)
def grouped_core(blo,bhi,anchorlo,anchorhi,variance_floor,tl,th,groups,baseline,cl,ch,pl,pu,el,eu,k2,tight_moments=False,refine_conditionals=False):
    one=(1.,1.);two=(2.,2.);four=(4.,4.)
    r=[add((anchorlo[e],anchorhi[e]),mul((tl,th),(blo[e],bhi[e]))) for e in range(3)]
    parts=[(0.,0.) for e in range(3)];direct=[(0.,0.) for e in range(3)]
    for row in groups:
        e,a,b=row[:3];delta=row[3:];rho=r[e]
        p=r[1 if e==0 else 0];q=r[1 if e==2 else 2]
        cp=add(p,q);cm=sub(p,q);dp=mul(two,add(one,rho));dm=mul(two,sub(one,rho))
        var=clip(sub(sub(one,div(sq(cp),dp)),div(sq(cm),dm)),variance_floor,1.)
        den=sub(one,sq(rho));qrp=sub(q,mul(rho,p));prq=sub(p,mul(rho,q))
        if tight_moments:
            vx=sub(sub(one,sq(p)),div(sq(qrp),den))
            vy=sub(sub(one,sq(q)),div(sq(prq),den))
            var=(max(var[0],vx[0],vy[0]),min(var[1],vx[1],vy[1]))
            # A box with no feasible PSD point may have an empty intersection;
            # the original enclosure remains safe on every feasible point.
            if var[0]>var[1]:var=clip(sub(sub(one,div(sq(cp),dp)),div(sq(cm),dm)),variance_floor,1.)
        sd=root(var)
        mean_numerator=float(delta[0]+delta[1]+delta[2]+delta[3]+76*delta[4])
        independent=div((mean_numerator,mean_numerator),(80.,80.))
        for sign in (-1,1):
            x=(cl[a],ch[a]);y=mul((cl[b],ch[b]),(float(sign),float(sign)))
            difference=(0.,0.) if a==b and sign==1 else sub(x,y)
            total=(0.,0.) if a==b and sign==-1 else add(x,y)
            mean=add(div(mul(cp,total),dp),div(mul(cm,difference),dm))
            if tight_moments:
                mx=add(mul(p,x),div(mul(qrp,sub(y,mul(rho,x))),den))
                my=add(mul(q,y),div(mul(prq,sub(x,mul(rho,y))),den))
                lower=max(mean[0],mx[0],my[0]);upper=min(mean[1],mx[1],my[1])
                if lower<=upper:mean=(lower,upper)
            tails=np.empty((4,2))
            for u in range(4):
                lower,upper=absolute_tail((cl[u],ch[u]),mean,sd,pl,pu);tails[u,0]=lower;tails[u,1]=upper
            uncentered=conditional_range(delta,tails)
            if refine_conditionals:uncentered=refined_conditional_range(delta,mean,sd,cl,ch,pl,pu,uncentered)
            conditional=sub(uncentered,independent)
            exponent=clip(div(add(div(sq(difference),sub(one,rho)),div(sq(total),add(one,rho))),four),0.,np.inf)
            density=div(mul(exp_minus(exponent,el,eu),k2),root(sub(one,sq(rho))))
            parts[e]=add(parts[e],mul(mul(density,conditional),(2.*sign,2.*sign)))
            direct[e]=add(direct[e],mul(mul(density,uncentered),(2.*sign,2.*sign)))
    for e in range(3):parts[e]=add(parts[e],pair_gradient_range(r[e],baseline,e,cl,ch,el,eu,k2,80.))
    out=np.zeros((3,6))
    for e in range(3):
        out[e,0]=max(parts[e][0],direct[e][0]);out[e,1]=min(parts[e][1],direct[e][1])
        assert out[e,0]<=out[e,1]
    return out

class GroupedFunction(Function):
    tight_moments=True
    refine_conditionals=True
    def __init__(self,values,tables):
        super().__init__(values,tables)
        integers=np.array([int(v*self.denominator) for v in values],dtype=np.int64).reshape(5,5,5);groups=[]
        for e,(i,j) in enumerate(combinations(range(3),2)):
            other=3-i-j
            for a,b in product(range(4),repeat=2):
                delta=[]
                for u in range(5):
                    bins=[0]*3;bins[i]=a;bins[j]=b;bins[other]=u
                    value=int(integers[tuple(bins)]);bins[i]+=1;value-=int(integers[tuple(bins)])
                    bins[j]+=1;value+=int(integers[tuple(bins)]);bins[i]-=1;value-=int(integers[tuple(bins)])
                    delta.append(value)
                if any(delta):groups.append([e,a,b,*delta])
        self.groups=np.array(groups,dtype=np.int64).reshape(-1,8)
        assert np.max(np.abs(self.groups),initial=0)*400<2**52
    def gradient(self,base,tl=1.,th=1.,derivatives=False,anchor=None):
        if derivatives:return super().gradient(base,tl,th,derivatives,anchor)
        if anchor is None:alo=np.zeros(3);ahi=np.zeros(3);floor=max(0.,float(np.nextafter(1-th,-np.inf)))
        else:alo=np.array([float(x.lo) for x in anchor]);ahi=np.array([float(x.hi) for x in anchor]);floor=0.
        _,_,baseline,cl,ch,pl,pu,el,eu,k,k2=self.args
        out=grouped_core(np.array([float(x.lo) for x in base]),np.array([float(x.hi) for x in base]),
                         alo,ahi,floor,float(tl),float(th),self.groups,baseline,cl,ch,pl,pu,el,eu,k2,self.tight_moments,self.refine_conditionals)
        out[:,::2]=np.nextafter(out[:,::2]/self.denominator,-np.inf)
        out[:,1::2]=np.nextafter(out[:,1::2]/self.denominator,np.inf)
        old=super().gradient(base,tl,th,False,anchor)
        out[:,0]=np.maximum(out[:,0],old[:,0]);out[:,1]=np.minimum(out[:,1],old[:,1])
        assert np.all(out[:,0]<=out[:,1])
        return out

if __name__=='__main__':
    import json,time
    from pathlib import Path
    from separated_majorant_cover import Cover
    from weighted_interval_cover import parse_box,tighten,box_intervals
    from interval_arithmetic import Interval as I
    projectdir=Path(__file__).parent;cfg=json.loads((projectdir/'separated_middle_v2_config.json').read_bytes());model=Cover(cfg)
    new={k:GroupedFunction(list(v.ravel()),model.tables) for k,v in model.arrays.items()}
    rows=[json.loads(x) for x in (projectdir/'separated_middle_v2_log.jsonl').read_text().splitlines()]
    out=[]
    for row in rows[-100::10]:
        node=row['node'];box=tighten(parse_box(node['box']));key=node['key'];base=box_intervals(box,node['sign'])
        start=time.time();g=new[key].gradient(base);elapsed=time.time()-start;old=model.functions[key].gradient(base)
        assert all(max(x[0],y[0])<=min(x[1],y[1]) for x,y in zip(g,old))
        out.append({'node_id':node['id'],'old_width':float(np.sum(old[:,1]-old[:,0])),
                    'new_width':float(np.sum(g[:,1]-g[:,0])),'elapsed':elapsed})
    (projectdir/'grouped_triple_gradient_diagnostic.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
