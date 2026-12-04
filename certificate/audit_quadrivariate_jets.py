"""Independent derivative checks; not a global Simes certificate."""
import json,time
from pathlib import Path
import mpmath as mp
import numpy as np
from interval_arithmetic import Interval as I,Jet
from quadrivariate_interval_path import QuadPath,bivariate_jet
from covariance_path import EDGES,gradient


def cdf(h,k,r):
    # Smooth Plackett representation. The endpoint/min representation is
    # excellent for values but numerically unsuitable for differentiation
    # across h=k, where separately nonsmooth terms cancel.
    phi=lambda x:mp.erfc(-x/mp.sqrt(2))/2
    def f(s):
        z=r*s
        return mp.exp(-(h-k)**2/(4*(1-z))-(h+k)**2/(4*(1+z)))/mp.sqrt(1-z*z)
    return phi(h)*phi(k)+r*mp.quad(f,[0,mp.mpf('.5'),mp.mpf('.9'),1])/(2*mp.pi)


def main():
    mp.mp.dps=60;start=time.time();q=QuadPath();rng=np.random.default_rng(2611260407)
    cases=[(-2.,-2.,.99),(.3,.3,.8),(-1.,2.,-.7),(0.,0.,0.)]
    cases += [tuple(x) for x in np.column_stack((rng.uniform(-3,3,8),rng.uniform(-3,3,8),rng.uniform(-.8,.8,8)))]
    checks=0
    for h,k,r in cases:
        ds=rng.uniform(-.03,.03,3);dds=rng.uniform(-.01,.01,3)
        a=Jet(I([h]),I([ds[0]]),I([dds[0]]));b=Jet(I([k]),I([ds[1]]),I([dds[1]]))
        corr=Jet(I(r),I(ds[2]),I(dds[2]));out=bivariate_jet(a,b,corr,q)
        p=[mp.mpf(x) for x in (h,k,r)];v=[mp.mpf(float(x)) for x in ds];acc=[mp.mpf(float(x)) for x in dds]
        fn=lambda t:cdf(*[x+t*y+t*t*z/2 for x,y,z in zip(p,v,acc)])
        for n,iv in enumerate((out.v,out.d,out.dd)):
            value=mp.diff(fn,0,n)
            assert mp.mpf(float(iv.lo[0]))<=value<=mp.mpf(float(iv.hi[0])),(h,k,r,n,iv.lo,iv.hi,str(value))
            checks+=1
    # Whole-formula finite-difference diagnostics are supplemental only.
    # The high-precision bivariate partial checks above audit the new analytic component.
    records=[]
    for trial in range(3):
        off=rng.uniform(-.2,.2,6);direction=rng.uniform(-.1,.1,6)
        jets=q.gradient_jets([Jet(I(x),I(y),0) for x,y in zip(off,direction)])
        mat=np.eye(4);step=np.zeros((4,4))
        for (i,j),x,y in zip(EDGES,off,direction):mat[i,j]=mat[j,i]=x;step[i,j]=step[j,i]=y
        g=gradient(mat,128);h=1e-3
        gm2=gradient(mat-2*h*step,128);gm=gradient(mat-h*step,128)
        gp=gradient(mat+h*step,128);gp2=gradient(mat+2*h*step,128)
        d=(gm2-8*gm+8*gp-gp2)/(12*h)
        dd=(-gp2+16*gp-30*g+16*gm-gm2)/(12*h*h)
        for e,j in enumerate(jets):
            for order,(value,iv) in enumerate(zip((g[e],d[e],dd[e]),(j.v,j.d,j.dd))):
                tolerance=(1e-10,1e-9,2e-7)[order]
                assert float(iv.lo)-tolerance<=value<=float(iv.hi)+tolerance,(trial,e,order,value,iv.report())
        records.append({'edges':off.tolist(),'direction':direction.tolist(),
                        'value_enclosures':[j.v.report() for j in jets],
                        'first_enclosures':[j.d.report() for j in jets],
                        'second_enclosures':[j.dd.report() for j in jets]})
    result={'scope':'Implementation audits, not a global four-test certificate',
            'high_precision_bivariate_jet_checks':checks,'decimal_digits':mp.mp.dps,
            'whole_formula_finite_difference_checks':54,'finite_difference_tolerances':[1e-10,1e-9,2e-7],
            'records':records,'elapsed_seconds':time.time()-start}
    Path(__file__).with_name('quadrivariate_jet_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))


if __name__=='__main__':main()
