"""Analytic near-pair weighted margin with a one-dimensional certificate.

For 4999/5000 <= max|Gamma_ij| <= 99993/100000, the proposed
loss/gain proof gives F211 <= 1/20-1/10000. The accompanying text must
justify the reduction; this file checks its scalar and integral bounds.
"""
from fractions import Fraction as F
from pathlib import Path
from math import factorial
import argparse,json,time
import numpy as np
from interval_arithmetic import Interval as I,Tables
from weighted_interval_path import CUT

RLO=F(7,50);RHI=F(4999,5000);TARGET=F(101,1000000)

def quantiles(probabilities,tables):
    ps=[I.fraction(p) for p in probabilities]
    target=1-I(np.array([float(p.lo) for p in ps]),np.array([float(p.hi) for p in ps]))/2
    lo=np.zeros(len(ps));hi=np.full(len(ps),8.)
    for _ in range(40):
        mid=(lo+hi)/2;v=tables.cdf(I(mid));ok=v.hi<target.lo
        lo=np.where(ok,mid,lo);hi=np.where(ok,hi,mid)
    lower=lo.copy();lo=np.zeros(len(ps));hi=np.full(len(ps),8.)
    for _ in range(40):
        mid=(lo+hi)/2;v=tables.cdf(I(mid));ok=v.lo>target.hi
        hi=np.where(ok,mid,hi);lo=np.where(ok,lo,mid)
    assert np.all(tables.cdf(I(lower)).hi<target.lo)
    assert np.all(tables.cdf(I(hi)).lo>target.hi)
    return I(lower,hi)

class Integral:
    def __init__(self,n):
        self.n=n;self.tables=Tables();self.data={}
        for u in (1,2):
            a=F(u,80);b=F(4-u,80)
            first=[a*F(j,n) for j in range(1,n+1)]
            second=[b+a*F(j,n) for j in range(n)]
            self.data[u]=(quantiles(first,self.tables),quantiles(second,self.tables),I.fraction(a/n))
    def conditional(self,cut,r):
        sd=(1-r.square()).sqrt();c=CUT[3]
        return self.tables.cdf((r*cut-c)/sd)+self.tables.cdf((-r*cut-c)/sd)
    def lower(self,left,right):
        r=I(float(I.fraction(left).lo),float(I.fraction(right).hi));out=[]
        for u,(first,second,width) in self.data.items():
            gap=self.conditional(first,r)-self.conditional(second,r)
            val=(I(np.maximum(0,gap.lo),np.maximum(0,gap.hi))*width).sum()
            out.append(float(val.lo))
        return out

def scalars():
    t=Tables();eta=I.fraction(F(1,100));v=I.fraction(F(23,20));h=I.fraction(F(59,50));q=I.fraction(RLO)
    umax=I.fraction(F(1127,500));s=(1-eta.square()).sqrt()
    assert all((CUT[k]-CUT[k+1]).lo>float(F(3,25)) for k in range(3))
    assert CUT[3].lo>float(F(3,25))
    for w in (2,3):
        cut=CUT[w-1];previous=CUT[w-2]
        assert (cut+eta*v/s).hi<umax.lo
        assert (s*cut-eta*v).lo>0
        assert (s*cut+2*eta*v).hi<previous.lo
    outside=q*umax+(1-q.square()).sqrt()*(v.square()+h.square()).sqrt()
    assert (umax*(1-q.square()).sqrt()).lo>(q*(v.square()+h.square()).sqrt()).hi
    assert outside.hi<CUT[3].lo
    loss=4*t.k*t.exp_minus(umax.square()/2)*t.k*(1-t.exp_minus(v.square()/2))*(2*t.cdf(h)-1)
    gain=F(25,3)*F(factorial(20),72**20)
    assert gain<F(1,10**8)
    assert F(float(loss.lo))-gain>F(9,500)
    # eta >= sqrt((1-HIGH)/2) > 1/170.
    assert (1-F(99993,100000))/2>F(1,170)**2
    assert F(9,500)*F(1,170)>F(1,10000)
    assert TARGET-F(1,100)*gain>F(1,10000)
    # When the center correlation is above RHI all representatives align.
    near=I.fraction(RHI)
    lower=s*near-eta*(1-near.square()).sqrt()
    assert lower.lo>float(F(2047,2048))
    assert 1-F(99993,100000)>(80*F(1,10000))**2
    return {'loss_coefficient':loss.report(),'gain_coefficient_upper':str(gain),
            'small_center_net_coefficient':'9/500','aligned_correlation_lower':lower.report(),
            'all_scalar_assertions_passed':True}

def certify(n=512,replay=False):
    start=time.time();scalar=scalars();model=Integral(n);leaves=[]
    path=Path(__file__).with_name('weighted_strong_margin_certificate.json')
    if replay:
        data=json.loads(path.read_text());queue=[tuple(map(F,row['interval'])) for row in data['leaves']]
    else:queue=[(RLO,RHI)]
    while queue:
        left,right=queue.pop();values=model.lower(left,right)
        if all(F(x)>=TARGET for x in values):
            leaves.append({'interval':[str(left),str(right)],'deficit_lower':values})
        else:
            assert not replay,(left,right,values)
            mid=(left+right)/2;assert right-left>F(1,10**8)
            queue.extend([(left,mid),(mid,right)])
    leaves.sort(key=lambda row:F(row['interval'][0]))
    assert F(leaves[0]['interval'][0])==RLO and F(leaves[-1]['interval'][1])==RHI
    assert all(x['interval'][1]==y['interval'][0] for x,y in zip(leaves,leaves[1:]))
    out={'scope':'Weighted211 near-pair margin scalar and one-dimensional integral certificate',
         'maximum_abs_correlation_range':['4999/5000','99993/100000'],'weighted_gap':'1/10000',
         'two_representative_range':[str(RLO),str(RHI)],'two_representative_gap':str(TARGET),
         'p_subintervals':n,'leaves':leaves,'scalars':scalar,'all_assertions_passed':True,'elapsed':time.time()-start}
    target=path.with_name('weighted_strong_margin_replay.json') if replay else path
    target.write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='leaves'}|{'leaf_count':len(leaves)},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=512);p.add_argument('--replay',action='store_true')
    a=p.parse_args();certify(a.n,a.replay)
