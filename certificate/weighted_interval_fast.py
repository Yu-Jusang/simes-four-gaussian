"""Scalar Numba implementation of the outward interval path calculation.

No fastmath or parallel reductions. The Python interval implementation is
retained as an independent implementation check. This module establishes
individual enclosures only; it does not assert a global Simes theorem.
"""
import math
from functools import lru_cache
import numpy as np
from numba import njit
from weighted_interval_path import combined_stencil, pair_stencil, CUT
from interval_arithmetic import Tables


@lru_cache(None)
def independent_remaining_stencil(weights):
    coefficients={}
    for e,a,b,sign,w in pair_stencil(weights):
        key=(e,a,b,sign);coefficients[key]=coefficients.get(key,0)+80*w
    for e,a,b,u,sign,w in combined_stencil(weights):
        key=(e,a,b,sign);coefficients[key]=coefficients.get(key,0)-w*(u+1)
    return np.array([(*key,value) for key,value in sorted(coefficients.items()) if value],dtype=np.int64)


@njit(cache=True)
def dn(x):return np.nextafter(x,-np.inf)
@njit(cache=True)
def up(x):return np.nextafter(x,np.inf)
@njit(cache=True)
def add(a,b):return dn(a[0]+b[0]),up(a[1]+b[1])
@njit(cache=True)
def neg(a):return -a[1],-a[0]
@njit(cache=True)
def sub(a,b):return add(a,neg(b))
@njit(cache=True)
def mul(a,b):
    x=a[0]*b[0];y=a[0]*b[1];z=a[1]*b[0];w=a[1]*b[1]
    return dn(min(x,y,z,w)),up(max(x,y,z,w))
@njit(cache=True)
def inv(a):
    assert a[0]>0
    return dn(1/a[1]),up(1/a[0])
@njit(cache=True)
def div(a,b):return mul(a,inv(b))
@njit(cache=True)
def sq(a):
    lo=0. if a[0]<=0<=a[1] else dn(min(a[0]*a[0],a[1]*a[1]))
    return max(0.,lo),up(max(a[0]*a[0],a[1]*a[1]))
@njit(cache=True)
def root(a):
    assert a[0]>=0
    return max(0.,dn(math.sqrt(a[0]))),up(math.sqrt(a[1]))
@njit(cache=True)
def clip(a,l,h):
    x=max(a[0],l);y=min(a[1],h)
    assert x<=y
    return x,y
@njit(cache=True)
def div_nonnegative(a,b):
    assert b[0]>=0
    if a[0]<0:lo=a[0]/b[0] if b[0]>0 else -np.inf
    else:lo=a[0]/b[1] if b[1]>0 else -np.inf
    if a[1]>0:hi=a[1]/b[0] if b[0]>0 else np.inf
    else:hi=a[1]/b[1] if b[1]>0 else np.inf
    return dn(lo),up(hi)
@njit(cache=True)
def j(v):return v,(0.,0.),(0.,0.)
@njit(cache=True)
def ja(a,b):return add(a[0],b[0]),add(a[1],b[1]),add(a[2],b[2])
@njit(cache=True)
def jn(a):return neg(a[0]),neg(a[1]),neg(a[2])
@njit(cache=True)
def js(a,b):return ja(a,jn(b))
@njit(cache=True)
def jm(a,b):
    return mul(a[0],b[0]),add(mul(a[1],b[0]),mul(a[0],b[1])),add(add(mul(a[2],b[0]),mul((2.,2.),mul(a[1],b[1]))),mul(a[0],b[2]))
@njit(cache=True)
def ji(a):
    v=inv(a[0]);v2=sq(v)
    return v,neg(mul(a[1],v2)),sub(mul((2.,2.),mul(sq(a[1]),mul(v2,v))),mul(a[2],v2))
@njit(cache=True)
def jd(a,b):return jm(a,ji(b))
@njit(cache=True)
def jq(a):return sq(a[0]),mul((2.,2.),mul(a[0],a[1])),add(mul((2.,2.),sq(a[1])),mul((2.,2.),mul(a[0],a[2])))
@njit(cache=True)
def jr(a,derivatives):
    v=root(a[0])
    if not derivatives:return j(v)
    assert v[0]>0
    return v,div(a[1],mul((2.,2.),v)),sub(div(a[2],mul((2.,2.),v)),div(sq(a[1]),mul((4.,4.),mul(sq(v),v))))
@njit(cache=True)
def jc(a,l,h):return clip(a[0],l,h),a[1],a[2]


@njit(cache=True)
def positive_cdf(x,pl,pu):
    if x>=12:return dn(1.),1.
    index=min(int(math.floor(x*4096)),49151)
    theta=x*4096-index;t=(theta,theta);one=(1.,1.)
    line=add(mul(sub(one,t),(pl[index],pu[index])),mul(t,(pl[index+1],pu[index+1])))
    error=div(mul(mul(t,sub(one,t)),(2.**-24,2.**-24)),(8.,8.))
    return max(0.,line[0]),min(1.,up(line[1]+error[1]))
@njit(cache=True)
def cdf_point(x,pl,pu):
    if x>=0:return positive_cdf(x,pl,pu)
    if x<=-12:return 0.,2.**-100
    a=positive_cdf(-x,pl,pu)
    return max(0.,dn(1-a[1])),min(1.,up(1-a[0]))
@njit(cache=True)
def cdf(a,pl,pu):return cdf_point(a[0],pl,pu)[0],cdf_point(a[1],pl,pu)[1]
@njit(cache=True)
def exp_point(x,el,eu):
    assert x>=0
    if x>=80:return 0.,2.**-100
    index=min(int(math.floor(x*4096)),327679)
    theta=x*4096-index;t=(theta,theta);one=(1.,1.)
    line=add(mul(sub(one,t),(el[index],eu[index])),mul(t,(el[index+1],eu[index+1])))
    error=div(mul(mul(mul(t,sub(one,t)),(2.**-24,2.**-24)),(el[index],eu[index])),(2.,2.))
    return max(0.,dn(line[0]-error[1])),min(1.,line[1])
@njit(cache=True)
def exp_minus(a,el,eu):return exp_point(a[1],el,eu)[0],exp_point(a[0],el,eu)[1]
@njit(cache=True)
def je(a,el,eu,derivatives):
    v=exp_minus(a[0],el,eu)
    if not derivatives:return j(v)
    return v,neg(mul(v,a[1])),mul(v,sub(sq(a[1]),a[2]))
@njit(cache=True)
def jphi(a,pl,pu,el,eu,k,derivatives):
    v=cdf(a[0],pl,pu)
    if not derivatives:return j(v)
    exponent=div(sq(a[0]),(2.,2.));exponent=clip(exponent,0.,np.inf)
    density=mul(k,exp_minus(exponent,el,eu))
    return v,mul(density,a[1]),mul(density,sub(a[2],mul(a[0],sq(a[1]))))


@njit(cache=True)
def core(blo,bhi,anchorlo,anchorhi,variance_floor,tl,th,stencil,pairs,baseline,cl,ch,pl,pu,el,eu,k,k2,derivatives):
    one=j((1.,1.));four=j((4.,4.))
    T=((tl,th),(1.,1.),(0.,0.)) if derivatives else j((tl,th))
    r=[ja(j((anchorlo[e],anchorhi[e])),jm(T,j((blo[e],bhi[e])))) for e in range(3)]
    parts=[j((0.,0.)) for e in range(3)]
    for row in stencil:
        e,a,b,u,sign,w=row
        rho=r[e];cross1=r[1 if e==0 else 0];cross2=r[1 if e==2 else 2]
        x=j((cl[a],ch[a]));y=jm(j((cl[b],ch[b])),j((float(sign),float(sign))))
        cut=j((cl[u],ch[u]));den=js(one,jq(rho))
        # Sum/difference coordinates preserve the cancellation at equal
        # boundary thresholds when the selected correlation is close to 1.
        cross_sum=ja(cross1,cross2);cross_difference=js(cross1,cross2)
        plus_den=jm(j((2.,2.)),ja(one,rho))
        minus_den=jm(j((2.,2.)),js(one,rho))
        var=js(js(one,jd(jq(cross_sum),plus_den)),jd(jq(cross_difference),minus_den))
        var=jc(var,variance_floor,1.)
        if derivatives and var[0][0]<=0:
            return np.full((3,6),np.nan)
        sd=jr(var,derivatives)
        difference=j((0.,0.)) if a==b and sign==1 else js(x,y)
        total=j((0.,0.)) if a==b and sign==-1 else ja(x,y)
        mean=ja(jd(jm(cross_sum,total),plus_den),jd(jm(cross_difference,difference),minus_den))
        z1=js(jn(cut),mean);z2=js(mean,cut)
        if derivatives:z1=jd(z1,sd);z2=jd(z2,sd)
        else:z1=j(div_nonnegative(z1[0],sd[0]));z2=j(div_nonnegative(z2[0],sd[0]))
        tail=jc(ja(jphi(z1,pl,pu,el,eu,k,derivatives),jphi(z2,pl,pu,el,eu,k,derivatives)),0.,1.)
        exponent=jd(ja(jd(jq(difference),js(one,rho)),jd(jq(total),ja(one,rho))),four)
        exponent=jc(exponent,0.,np.inf)
        density=jd(jm(je(exponent,el,eu,derivatives),j(k2)),jr(den,derivatives))
        parts[e]=ja(parts[e],jm(jm(density,tail),j((float(-w),float(-w)))))
    for row in pairs:
        e,a,b,sign,w=row;rho=r[e]
        x=j((cl[a],ch[a]));y=jm(j((cl[b],ch[b])),j((float(sign),float(sign))))
        difference=j((0.,0.)) if a==b and sign==1 else js(x,y)
        total=j((0.,0.)) if a==b and sign==-1 else ja(x,y)
        exponent=jd(ja(jd(jq(difference),js(one,rho)),jd(jq(total),ja(one,rho))),four)
        exponent=jc(exponent,0.,np.inf)
        density=jd(jm(je(exponent,el,eu,derivatives),j(k2)),jr(js(one,jq(rho)),derivatives))
        parts[e]=ja(parts[e],jm(density,j((float(w),float(w)))))
    out=np.empty((3,6))
    for e in range(3):
        for order in range(3):
            out[e,2*order]=parts[e][order][0];out[e,2*order+1]=parts[e][order][1]
    return out


@njit(cache=True)
def pair_gradient_range(rho,pairs,edge,cl,ch,el,eu,k2,coefficient_denominator=1.):
    # Preserve cancellation in a one-variable expression by subdividing
    # only the selected correlation, independently of the covariance cell.
    width=sub((rho[1],rho[1]),(rho[0],rho[0]))
    n=1
    while n<64 and width[1]/n>1/1024:n*=2
    lower=np.inf;upper=-np.inf
    one=(1.,1.);four=(4.,4.)
    for k in range(n):
        left=add((rho[0],rho[0]),mul(width,(k/n,k/n)))
        right=add((rho[0],rho[0]),mul(width,((k+1)/n,(k+1)/n)))
        r=(max(rho[0],left[0]),min(rho[1],right[1]));value=(0.,0.)
        for row in pairs:
            e,a,b,sign,w=row
            if e!=edge:continue
            x=(cl[a],ch[a]);y=mul((cl[b],ch[b]),(float(sign),float(sign)))
            difference=(0.,0.) if a==b and sign==1 else sub(x,y)
            total=(0.,0.) if a==b and sign==-1 else add(x,y)
            exponent=clip(div(add(div(sq(difference),sub(one,r)),div(sq(total),add(one,r))),four),0.,np.inf)
            density=div(mul(exp_minus(exponent,el,eu),k2),root(sub(one,sq(r))))
            coefficient=div((float(w),float(w)),(coefficient_denominator,coefficient_denominator))
            value=add(value,mul(density,coefficient))
        lower=min(lower,value[0]);upper=max(upper,value[1])
    return lower,upper


@njit(cache=True)
def absolute_tail(cut,mean,sd,pl,pu):
    lo=0. if mean[0]<=0<=mean[1] else min(abs(mean[0]),abs(mean[1]))
    hi=max(abs(mean[0]),abs(mean[1]))
    # The two-sided normal tail increases in |mean|. When |mean|<=cut,
    # it also increases in standard deviation. This retains the evenness
    # that is lost by independently enclosing its two one-sided tails.
    low_sd=(sd[0],sd[0]) if lo<=cut[0] else sd
    high_sd=(sd[1],sd[1]) if hi<=cut[0] else sd
    lower=add(cdf(div_nonnegative(sub((lo,lo),cut),low_sd),pl,pu),
              cdf(div_nonnegative(sub((-lo,-lo),cut),low_sd),pl,pu))[0]
    upper=add(cdf(div_nonnegative(sub((hi,hi),cut),high_sd),pl,pu),
              cdf(div_nonnegative(sub((-hi,-hi),cut),high_sd),pl,pu))[1]
    return max(0.,lower),min(1.,upper)


@njit(cache=True)
def value_core(blo,bhi,anchorlo,anchorhi,variance_floor,tl,th,stencil,pairs,baseline,cl,ch,pl,pu,el,eu,k,k2):
    one=(1.,1.);four=(4.,4.);two=(2.,2.)
    r=[add((anchorlo[e],anchorhi[e]),mul((tl,th),(blo[e],bhi[e]))) for e in range(3)]
    parts=[(0.,0.) for e in range(3)]
    for row in stencil:
        e,a,b,u,sign,w=row
        rho=r[e];p=r[1 if e==0 else 0];q=r[1 if e==2 else 2]
        x=(cl[a],ch[a]);y=mul((cl[b],ch[b]),(float(sign),float(sign)))
        cut=(cl[u],ch[u]);den=sub(one,sq(rho))
        cp=add(p,q);cm=sub(p,q);dp=mul(two,add(one,rho));dm=mul(two,sub(one,rho))
        var=clip(sub(sub(one,div(sq(cp),dp)),div(sq(cm),dm)),variance_floor,1.)
        sd=root(var)
        difference=(0.,0.) if a==b and sign==1 else sub(x,y)
        total=(0.,0.) if a==b and sign==-1 else add(x,y)
        mean=add(div(mul(cp,total),dp),div(mul(cm,difference),dm))
        tail=absolute_tail(cut,mean,sd,pl,pu)
        tau=div((float(u+1),float(u+1)),(80.,80.))
        tail=sub(tail,tau)
        exponent=clip(div(add(div(sq(difference),sub(one,rho)),div(sq(total),add(one,rho))),four),0.,np.inf)
        density=div(mul(exp_minus(exponent,el,eu),k2),root(den))
        parts[e]=add(parts[e],mul(mul(density,tail),(float(-w),float(-w))))
    for e in range(3):parts[e]=add(parts[e],pair_gradient_range(r[e],baseline,e,cl,ch,el,eu,k2,80.))
    out=np.zeros((3,6))
    for e in range(3):out[e,0]=parts[e][0];out[e,1]=parts[e][1]
    return out


class FastEvaluator:
    def __init__(self,tables=None,weights=(2,1,1)):
        self.tables=tables or Tables();self.weights=weights
        t=self.tables
        self.args=(combined_stencil(weights),pair_stencil(weights),independent_remaining_stencil(weights),CUT.lo,CUT.hi,
                   t.phi_lower,t.phi_upper,t.exp_lower,t.exp_upper,
                   (float(t.k.lo),float(t.k.hi)),(float(t.k2.lo),float(t.k2.hi)))
    def gradient(self,base,tl=1.,th=1.,derivatives=False,anchor=None):
        if anchor is None:
            alo=np.zeros(3);ahi=np.zeros(3);floor=max(0.,float(np.nextafter(1-th,-np.inf)))
        else:
            alo=np.array([float(x.lo) for x in anchor]);ahi=np.array([float(x.hi) for x in anchor]);floor=0.
        args=(np.array([float(x.lo) for x in base]),np.array([float(x.hi) for x in base]),
              alo,ahi,floor,float(tl),float(th),*self.args)
        return core(*args,True) if derivatives else value_core(*args)
    def integrand(self,base,tl,th,derivatives=False):
        from interval_arithmetic import Interval as I,Jet
        g=self.gradient(base,tl,th,derivatives)
        if np.isnan(g).any():return None
        if derivatives:
            value=Jet(I(0))
            for x,row in zip(base,g):value=value+Jet(I(*row[:2]),I(*row[2:4]),I(*row[4:]))*x
        else:
            value=I(0)
            for x,row in zip(base,g):value=value+I(*row[:2])*x
        return value


if __name__=='__main__':
    from interval_arithmetic import Interval as I
    import time
    f=FastEvaluator();base=[I(.6),I(.2),I(.1)]
    start=time.time();print(f.gradient(base));print('compile and first',time.time()-start)
    start=time.time()
    for _ in range(100):f.gradient(base,0.4,0.41,True)
    print('100 jet evaluations',time.time()-start)
