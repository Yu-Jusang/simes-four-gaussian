"""Arbitrary finite-order normal CDF jets via analytic derivative identities.

No numerical differentiation is used for the enclosures. Taylor coefficient
n means derivative/n!, and values use the certified elementary/CDF kernels.
"""
import numpy as np
from numba import njit
from weighted_interval_fast import mul,div,cdf
from interval_taylor import constant,plus,minus,times,quotient,square_root,negative_exponential
from bivariate_intervals import interval_cdf


@njit(cache=True)
def scale(a,value):
    out=np.empty_like(a)
    for n in range(len(a)):
        if a[n,0]==0. and a[n,1]==0.:out[n,0]=0.;out[n,1]=0.
        else:
            z=mul((a[n,0],a[n,1]),value);out[n,0]=z[0];out[n,1]=z[1]
    return out


@njit(cache=True)
def derivative(a):
    out=np.zeros_like(a)
    for n in range(len(a)-1):
        z=mul((a[n+1,0],a[n+1,1]),(float(n+1),float(n+1)))
        out[n,0]=z[0];out[n,1]=z[1]
    return out


@njit(cache=True)
def antiderivative(a,value):
    out=np.empty_like(a);out[0,0]=value[0];out[0,1]=value[1]
    for n in range(1,len(a)):
        z=div((a[n-1,0],a[n-1,1]),(float(n),float(n)));out[n,0]=z[0];out[n,1]=z[1]
    return out


@njit(cache=True)
def normal_cdf(a,pl,pu,el,eu,k):
    density=scale(negative_exponential(scale(times(a,a),(.5,.5)),el,eu),k)
    diff=times(density,derivative(a))
    return antiderivative(diff,cdf((a[0,0],a[0,1]),pl,pu))


@njit(cache=True)
def bivariate_cdf(h,k,r,terms,pl,pu,el,eu,normalizer,k2):
    order=len(h)-1;one=constant((1.,1.),order)
    den=minus(one,times(r,r));sd=square_root(den)
    ph=scale(negative_exponential(scale(times(h,h),(.5,.5)),el,eu),normalizer)
    pk=scale(negative_exponential(scale(times(k,k),(.5,.5)),el,eu),normalizer)
    zh=quotient(minus(k,times(r,h)),sd);zk=quotient(minus(h,times(r,k)),sd)
    fh=times(ph,normal_cdf(zh,pl,pu,el,eu,normalizer))
    fk=times(pk,normal_cdf(zk,pl,pu,el,eu,normalizer))
    difference=minus(h,k);total=plus(h,k)
    exponent=scale(plus(quotient(times(difference,difference),minus(one,r)),
                        quotient(times(total,total),plus(one,r))),(.25,.25))
    fr=quotient(scale(negative_exponential(exponent,el,eu),k2),sd)
    diff=plus(plus(times(fh,derivative(h)),times(fk,derivative(k))),times(fr,derivative(r)))
    value=interval_cdf((h[0,0],h[0,1]),(k[0,0],k[0,1]),(r[0,0],r[0,1]),
                       terms,pl,pu,el,eu,normalizer,k2)
    return antiderivative(diff,value)


if __name__=='__main__':
    import json,time,math
    from pathlib import Path
    import mpmath as mp
    from bivariate_intervals import BivariateTables
    from audit_quadrivariate_jets import cdf as mp_cdf
    mp.mp.dps=65;b=BivariateTables();start=time.time();checks=0
    for values in [(-2.,-2.,.99),(.3,-.2,.4),(1.,-2.,-.7)]:
        jets=[];directions=[.01,-.02,.003]
        for x,d in zip(values,directions):
            a=constant((x,x),4);a[1,:]=d;jets.append(a)
        out=bivariate_cdf(*jets,*b.args)
        p=[mp.mpf(float(x)) for x in values];v=[mp.mpf(x) for x in directions]
        fn=lambda t:mp_cdf(*[x+t*y for x,y in zip(p,v)])
        for n in range(5):
            exact=mp.diff(fn,0,n)/math.factorial(n)
            assert mp.mpf(float(out[n,0]))<=exact<=mp.mpf(float(out[n,1])),(values,n,out[n],str(exact))
            checks+=1
    result={'scope':'High-order bivariate Taylor component audit, not a Simes cover',
            'checks':checks,'maximum_order':4,'precision_decimal_digits':65,'elapsed':time.time()-start}
    Path(__file__).with_name('normal_taylor_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
