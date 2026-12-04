"""Generate rigorously enclosed exp(-x) and Phi(x) grid tables.

Generation uses exact fixed-point interval arithmetic and Taylor remainder
bounds. Conversion to double endpoints is rounded outward. These tables
are ingredients for a planned interval integration proof, NOT that proof.
"""
from array import array
from fractions import Fraction as F
from math import comb,factorial,nextafter,inf
from pathlib import Path
import hashlib,json,sys,time,zipfile
from certify_neighborhood import B,S
from certify_local import K,exp_minus

ROOT=Path(__file__).resolve().parent
DEN=4096
ORDER=8


def polynomial(coefficients,x):
    ans=B(0)
    for c in reversed(coefficients):ans=ans*x+c
    return ans


def as_doubles(x,lower_limit=-inf,upper_limit=inf):
    # Python's Fraction-to-float conversion is correctly rounded; take one
    # additional representable step outwards before applying known ranges.
    lo=nextafter(float(F(x.lo,S)),-inf)
    hi=nextafter(float(F(x.hi,S)),inf)
    return max(lower_limit,lo),min(upper_limit,hi)


def main():
    start=time.time();h=F(1,DEN)
    exp_coeff=[B(F((-1)**k,factorial(k))) for k in range(ORDER+1)]
    integral_coeff=[F(0)]*(ORDER+1)
    for k in range(ORDER+1):
        for j in range(k+1):
            integral_coeff[k-j]+=F((-1)**k*comb(k,j),factorial(k)*2**j)*h**(k+j+1)/(k+j+1)
    integral_coeff=[B(c) for c in integral_coeff]
    umax=12*h+h*h/2
    remainder=B(umax**(ORDER+1)/factorial(ORDER+1))
    factor_exact=exp_minus(h,n=12)
    fixed_factor=B(factor_exact.lo,factor_exact.hi)
    elo=array('d');ehi=array('d');value=B(1)
    e72=None
    for i in range(80*DEN+1):
        lo,hi=as_doubles(value,0,1);elo.append(lo);ehi.append(hi)
        if i==72*DEN:e72=value
        value=value*fixed_factor
    assert e72.hi < S*F(1,2**100)
    assert value.hi < S*F(1,2**100)
    print('exp table enclosed',len(elo),'nodes',round(time.time()-start,2),'seconds',flush=True)
    plo=array('d');phi=array('d');cdf=B(F(1,2));density=B(K.lo,K.hi)
    for i in range(12*DEN+1):
        lo,hi=as_doubles(cdf,0,1);plo.append(lo);phi.append(hi)
        if i==12*DEN:break
        x=B(F(i,DEN));u=x*h+h*h/2
        integral=polynomial(integral_coeff,x)
        increment=B(integral.lo-(remainder*h).hi,integral.hi,raw=True)
        assert increment.lo>0
        cdf=cdf+density*increment
        exp_step=polynomial(exp_coeff,u)
        exp_step=B(exp_step.lo-remainder.hi,exp_step.hi,raw=True)
        assert exp_step.lo>0
        density=density*exp_step
        if (i+1)%8192==0:
            print('Phi nodes',i+1,'elapsed',round(time.time()-start,2),flush=True)
    assert cdf.lo<=S
    # Global interpolation constants: max_{x>=0} x*phi(x)=phi(1)<1/4.
    assert (K*exp_minus(F(1,2))).hi<F(1,4)
    payloads={name:a.tobytes() for name,a in [('exp_lower',elo),('exp_upper',ehi),
                                            ('phi_lower',plo),('phi_upper',phi)]}
    meta={'status':'Certified elementary-function grid tables, not a covariance cover',
          'step_denominator':DEN,'exp_max':80,'normal_cdf_max':12,'taylor_order':ORDER,
          'fixed_point_bits':160,'byteorder':sys.byteorder,'array_type':'IEEE754 binary64',
          'exp_count':len(elo),'normal_cdf_count':len(plo),
          'cdf_interpolation_error':'h^2/32','exp_interpolation_error':'h^2*exp(left)/8',
          'upper_tail_bound_beyond_cutoffs':'2^-100',
          'generation_elapsed_seconds':time.time()-start,
          'sha256':{k:hashlib.sha256(v).hexdigest() for k,v in payloads.items()}}
    target=ROOT/'interval_tables.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('metadata.json',json.dumps(meta,indent=2))
        for k,v in payloads.items():z.writestr(k+'.bin',v)
    with zipfile.ZipFile(target) as z:assert z.testzip() is None
    (ROOT/'interval_tables_metadata.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2),flush=True)


if __name__=='__main__':main()
