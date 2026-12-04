"""Independent high precision spot checks; not a replacement proof verifier."""
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations,product
import json,time
import mpmath as mp
import numpy as np
from separated_majorant_cover import Cover
from interval_arithmetic import Interval as I
from triple_majorant_taylor import core
mp.mp.dps=60
root=Path(__file__).parent
model=Cover(json.loads((root/'separated_middle_v2_config.json').read_bytes()))
cuts=[mp.sqrt(2)*mp.erfinv(1-mp.mpf(k)/80) for k in range(1,5)]
edges=list(combinations(range(3),2))
def scalar(q):
    q=F(q);return mp.mpf(q.numerator)/q.denominator
def gradient(key,r):
    array=model.arrays[key];out=[]
    for e,(i,j) in enumerate(edges):
        other=3-i-j;rho=r[e]
        p=r[edges.index(tuple(sorted((i,other))))];q=r[edges.index(tuple(sorted((j,other))))]
        variance=1-(p*p-2*rho*p*q+q*q)/(1-rho*rho)
        sd=mp.sqrt(variance);total=mp.mpf(0)
        for a,b in product(range(4),repeat=2):
            d=[]
            for u in range(5):
                bins=[0]*3;bins[i]=a;bins[j]=b;bins[other]=u
                z=F(array[tuple(bins)]);bins[i]+=1;z-=array[tuple(bins)]
                bins[j]+=1;z+=array[tuple(bins)];bins[i]-=1;z-=array[tuple(bins)]
                d.append(scalar(z))
            if not any(d):continue
            for sign in (-1,1):
                x=cuts[a];y=sign*cuts[b]
                mean=((p-rho*q)*x+(q-rho*p)*y)/(1-rho*rho)
                tails=[(mp.erfc((c-mean)/sd/mp.sqrt(2))+mp.erfc((c+mean)/sd/mp.sqrt(2)))/2 for c in cuts]
                bins=[tails[0]]+[tails[k]-tails[k-1] for k in range(1,4)]+[1-tails[3]]
                conditional=sum(v*w for v,w in zip(d,bins))
                density=mp.exp(-(x*x-2*rho*x*y+y*y)/(2*(1-rho*rho)))/(2*mp.pi*mp.sqrt(1-rho*rho))
                total+=2*sign*density*conditional
        out.append(total)
    return out
start=time.time();checks=0
points=[('3/5','1/5','1/10'),('99/100','3/10','3/10'),('1/2','1/3','-1/4'),('9/10','4/5','7/10'),('0','0','0')]
for key in model.functions:
    fn=model.functions[key]
    for pt in points:
        ref=list(map(F,pt));true=gradient(key,list(map(scalar,ref)))
        out=fn.gradient([I.fraction(x) for x in ref])
        for e,z in enumerate(true):
            assert mp.mpf(float(out[e,0]))<=z<=mp.mpf(float(out[e,1])),(key,pt,e,str(z),out[e].tolist())
            checks+=1
        print(key,pt,'gradient passed',flush=True)
    # Fourth-order jets against independently differentiated analytic gradients.
    ref=list(map(F,points[0]));direction=list(map(F,['1/100','-1/200','1/300']))
    rhos=np.zeros((3,5,2))
    for e in range(3):rhos[e,0]=I.fraction(ref[e]).report();rhos[e,1]=I.fraction(direction[e]).report()
    out=core(rhos,*fn.args)
    rr=list(map(scalar,ref));dd=list(map(scalar,direction))
    # One component suffices to test each independently fitted array.
    derivative=lambda t:gradient(key,[x+t*y for x,y in zip(rr,dd)])[0]
    for n in range(5):
        z=mp.diff(derivative,0,n)/mp.factorial(n)
        lo,hi=out[0,n]/fn.denominator
        assert mp.mpf(float(lo))<=z<=mp.mpf(float(hi)),(key,n,str(z),[lo,hi])
        checks+=1
    print(key,'Taylor orders 0--4 passed',flush=True)
report={'scope':'Independent high precision direct Price formula and Taylor spot checks; not exhaustive replay','checks':checks,'precision_digits':60,'all_passed':True,'elapsed_seconds':time.time()-start}
(root/'independent_numeric_probe.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
