"""Exact separated bin majorant and interval expectation model.

F4 <= 2 sup E[A] + 2 sup E[B] after aligning a strongest pair.
This module defines the reduction; it does not assert the suprema are proved.
"""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
import numpy as np
from interval_arithmetic import Interval as I,Tables
from symmetric_triple_cover import Function
from weighted_interval_path import enclose
from weighted_interval_cover import WEIGHTS
from covariance_path import rejection

LOW=F(9,10);HIGH=F(496751,500000)
TARGETS={'A':F(137,10000),'B':F(113,10000)}
SOURCE='separated_triple_majorant_positive_proposal.json'

def coefficients():
    source=json.loads(Path(__file__).with_name(SOURCE).read_text())
    raw=list(map(F,source['coefficients']))
    # Round upward to a small dyadic denominator. All pointwise inequalities
    # survive; they are checked below independently of the proposal code.
    for offset in (0,125):
        baseline=min(raw[offset:offset+125])
        raw[offset:offset+125]=[baseline+F(-((-(x-baseline)*512).numerator//(-(x-baseline)*512).denominator),512)
                               for x in raw[offset:offset+125]]
    a=np.array(raw[:125],dtype=object).reshape(5,5,5)
    b=np.array(raw[125:],dtype=object).reshape(5,5,5)
    assert np.array_equal(a,a.swapaxes(0,1))
    assert np.array_equal(b,b.swapaxes(1,2))
    for i,j,k,l in product(range(5),repeat=4):
        assert a[i,j,k]+a[i,j,l]+b[i,k,l]+b[j,k,l]>=rejection((i,j,k,l))
    return a,b

class Model:
    def __init__(self):
        a,b=coefficients();self.tables=Tables();self.functions={};self.means={};self.cache={}
        values={'A':a}
        for placement,weights in enumerate(WEIGHTS):
            distinguished=weights.index(2);other=[i for i in range(3) if i!=distinguished]
            arr=np.empty((5,5,5),dtype=object)
            for bins in product(range(5),repeat=3):arr[bins]=b[bins[distinguished],bins[other[0]],bins[other[1]]]
            values['B'+str(placement)]=arr
        w=[F(1,80)]*4+[F(19,20)]
        for key,v in values.items():
            self.functions[key]=Function(list(v.ravel()),self.tables)
            self.means[key]=sum((v[bins]*w[bins[0]]*w[bins[1]]*w[bins[2]] for bins in product(range(5),repeat=3)),F(0))
    def point(self,key,ref,risk=0.,max_segments=256):
        cachekey=(key,ref,risk,max_segments)
        if cachekey not in self.cache:
            target=TARGETS[key[0]]
            threshold=I.fraction(target-self.means[key])-I(risk)
            path=enclose(ref,evaluator=self.functions[key],tables=self.tables,tolerance=1e-7,
                         max_segments=max_segments,stop_integral_upper=float(threshold.lo))
            value=I.fraction(self.means[key])+I(*path['deficit_integral_enclosure'])
            self.cache[cachekey]={'expectation_enclosure':value.report(),'path':path}
        return self.cache[cachekey]

if __name__=='__main__':
    import time
    from scipy.optimize import differential_evolution
    from fast_symmetric_cover import floating_point
    start=time.time();model=Model();out=[]
    def edges(t,key):
        a,b,u=t
        if key=='A':a=float(LOW)+(float(HIGH)-float(LOW))*a
        else:a=float(HIGH)*a
        b=float(HIGH)*b
        r=np.sqrt(max(0.,(1-a*a)*(1-b*b)))
        cl=max(-float(HIGH),a*b-r);ch=min(float(HIGH),a*b+r)
        return (a,b,cl+(ch-cl)*u)
    for key in ('A','B0'):
        f=lambda t:-floating_point(model.functions[key],edges(t,key),model.means[key])
        opt=differential_evolution(f,[(0,1)]*3,popsize=10,maxiter=70,tol=1e-7,seed=100,polish=True)
        record={'key':key,'empirical_max':-float(opt.fun),'edges':edges(opt.x,key),'target':str(TARGETS[key[0]])}
        out.append(record);print(json.dumps(record),flush=True)
    Path(__file__).with_name('separated_triple_bounds_diagnostic.json').write_text(json.dumps({'scope':'Floating optimization only; no supremum certificate','records':out,'elapsed':time.time()-start},indent=2))
