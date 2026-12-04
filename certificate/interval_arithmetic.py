"""Outward binary64 intervals and second-order jets for planned certification.

Assumes IEEE754 round-to-nearest basic operations and square roots, no
unsafe reassociation, and correctly rounded nextafter. Function values use
the independently generated exact fixed-point tables, not library exp/CDF.
The module itself does not establish any Simes inequality.
"""
from fractions import Fraction
from pathlib import Path
import hashlib,json,zipfile
import numpy as np

NEG=-np.inf;POS=np.inf


def down(x):return np.nextafter(x,NEG)
def up(x):return np.nextafter(x,POS)


class Interval:
    def __init__(self,lo,hi=None):
        self.lo=np.asarray(lo,dtype=float)
        self.hi=np.asarray(lo if hi is None else hi,dtype=float)
        assert np.all(self.lo<=self.hi)
    @classmethod
    def fraction(cls,q):
        q=Fraction(q);v=float(q)
        return cls(down(v),up(v))
    def __getitem__(self,key):return Interval(self.lo[key],self.hi[key])
    def __add__(self,b):
        b=as_interval(b)
        return Interval(down(self.lo+b.lo),up(self.hi+b.hi))
    __radd__=__add__
    def __neg__(self):return Interval(-self.hi,-self.lo)
    def __sub__(self,b):return self+-as_interval(b)
    def __rsub__(self,b):return as_interval(b)+-self
    def __mul__(self,b):
        b=as_interval(b)
        vals=np.broadcast_arrays(self.lo*b.lo,self.lo*b.hi,self.hi*b.lo,self.hi*b.hi)
        return Interval(down(np.minimum.reduce(vals)),up(np.maximum.reduce(vals)))
    __rmul__=__mul__
    def reciprocal(self):
        assert np.all(self.lo>0)
        return Interval(down(1/self.hi),up(1/self.lo))
    def __truediv__(self,b):return self*as_interval(b).reciprocal()
    def __rtruediv__(self,b):return as_interval(b)*self.reciprocal()
    def square(self):
        lo=np.where((self.lo<=0)&(self.hi>=0),0,np.minimum(self.lo*self.lo,self.hi*self.hi))
        hi=np.maximum(self.lo*self.lo,self.hi*self.hi)
        return Interval(np.maximum(0,down(lo)),up(hi))
    def sqrt(self):
        assert np.all(self.lo>=0)
        return Interval(np.maximum(0,down(np.sqrt(self.lo))),up(np.sqrt(self.hi)))
    def absolute(self):
        return Interval(np.where((self.lo<=0)&(self.hi>=0),0,np.minimum(abs(self.lo),abs(self.hi))),
                        np.maximum(abs(self.lo),abs(self.hi)))
    def clip(self,lo,hi):
        return Interval(np.maximum(self.lo,lo),np.minimum(self.hi,hi))
    def sum(self):
        n=self.lo.size
        assert n<10**6
        # A conservative gamma_n enclosure for any ordinary summation order.
        # The factor 2*eps=4u also covers rounding in the magnitude sum and
        # error-bound products. Subnormal absolute errors are added separately.
        magnitude=np.sum(np.maximum(abs(self.lo),abs(self.hi)))
        err=up(2*n*np.finfo(float).eps*magnitude)+n*np.nextafter(0.,1.)
        return Interval(down(np.sum(self.lo)-err),up(np.sum(self.hi)+err))
    def divide_nonnegative(self,b):
        b=as_interval(b)
        assert np.all(b.lo>=0)
        with np.errstate(divide='ignore',invalid='ignore'):
            lo=np.where(self.lo<0,self.lo/b.lo,self.lo/b.hi)
            hi=np.where(self.hi>0,self.hi/b.lo,self.hi/b.hi)
        lo=np.where(np.isnan(lo),NEG,lo);hi=np.where(np.isnan(hi),POS,hi)
        return Interval(down(lo),up(hi))
    def width(self):return self.hi-self.lo
    def report(self):return [float(self.lo),float(self.hi)]


def as_interval(x):return x if isinstance(x,Interval) else Interval(x)


class DerivativeUnavailable(Exception):pass


class Jet:
    def __init__(self,value,first=0,second=0):
        self.v=as_interval(value);self.d=as_interval(first);self.dd=as_interval(second)
    def __getitem__(self,key):
        def index(x):
            return x if x.lo.ndim==0 and x.hi.ndim==0 else x[key]
        return Jet(index(self.v),index(self.d),index(self.dd))
    def __add__(self,b):
        b=as_jet(b);return Jet(self.v+b.v,self.d+b.d,self.dd+b.dd)
    __radd__=__add__
    def __neg__(self):return Jet(-self.v,-self.d,-self.dd)
    def __sub__(self,b):return self+-as_jet(b)
    def __rsub__(self,b):return as_jet(b)+-self
    def __mul__(self,b):
        b=as_jet(b)
        return Jet(self.v*b.v,self.d*b.v+self.v*b.d,
                   self.dd*b.v+2*self.d*b.d+self.v*b.dd)
    __rmul__=__mul__
    def reciprocal(self):
        inv=self.v.reciprocal()
        return Jet(inv,-self.d*inv.square(),
                   2*self.d.square()*inv.square()*inv-self.dd*inv.square())
    def __truediv__(self,b):return self*as_jet(b).reciprocal()
    def __rtruediv__(self,b):return as_jet(b)*self.reciprocal()
    def square(self):return Jet(self.v.square(),2*self.v*self.d,2*self.d.square()+2*self.v*self.dd)
    def sqrt(self):
        if np.any(self.v.lo<=0):raise DerivativeUnavailable()
        root=self.v.sqrt()
        return Jet(root,self.d/(2*root),self.dd/(2*root)-self.d.square()/(4*root.square()*root))
    def clip_value(self,lo,hi):
        # Intersect with a known range of the true smooth value; derivatives
        # still enclose the original function, not the derivative of clipping.
        return Jet(self.v.clip(lo,hi),self.d,self.dd)
    def sum(self):return Jet(self.v.sum(),self.d.sum(),self.dd.sum())


def as_jet(x):return x if isinstance(x,Jet) else Jet(x)


class Tables:
    def __init__(self,path=None):
        path=Path(path) if path else Path(__file__).with_name('interval_tables.zip')
        with zipfile.ZipFile(path) as z:
            self.meta=json.loads(z.read('metadata.json'))
            dtype='<f8' if self.meta['byteorder']=='little' else '>f8'
            for name,sha in self.meta['sha256'].items():
                raw=z.read(name+'.bin');assert hashlib.sha256(raw).hexdigest()==sha
                setattr(self,name,np.frombuffer(raw,dtype=dtype).astype(float))
        self.den=self.meta['step_denominator'];self.h2=Interval.fraction(Fraction(1,self.den**2))
        from certify_local import K
        self.k=Interval(down(float(K.lo)),up(float(K.hi)))
        self.k2=self.k.square()
    def _positive_cdf(self,x):
        x=np.asarray(x,dtype=float);inside=np.minimum(x,12.)
        index=np.minimum(np.floor(inside*self.den).astype(int),12*self.den-1)
        theta=inside*self.den-index
        t=Interval(theta)
        left=Interval(self.phi_lower[index],self.phi_upper[index])
        right=Interval(self.phi_lower[index+1],self.phi_upper[index+1])
        line=(1-t)*left+t*right
        error=t*(1-t)*self.h2/8
        lo=np.where(x>=12,down(1.),line.lo)
        hi=np.where(x>=12,1.,up(line.hi+error.hi))
        return Interval(np.maximum(lo,0),np.minimum(hi,1))
    def cdf_point(self,x):
        x=np.asarray(x,dtype=float);p=self._positive_cdf(abs(x))
        lo=np.where(x<0,down(1-p.hi),p.lo)
        hi=np.where(x<0,up(1-p.lo),p.hi)
        lo=np.where(x<=-12,0.,lo)
        hi=np.where(x<=-12,2.**-100,hi)
        return Interval(np.maximum(lo,0),np.minimum(hi,1))
    def cdf_interval(self,x):
        x=as_interval(x)
        return Interval(self.cdf_point(x.lo).lo,self.cdf_point(x.hi).hi)
    def exp_point(self,x):
        x=np.asarray(x,dtype=float)
        assert np.all(x>=0)
        inside=np.minimum(x,80.)
        index=np.minimum(np.floor(inside*self.den).astype(int),80*self.den-1)
        theta=inside*self.den-index;t=Interval(theta)
        left=Interval(self.exp_lower[index],self.exp_upper[index])
        right=Interval(self.exp_lower[index+1],self.exp_upper[index+1])
        line=(1-t)*left+t*right
        error=t*(1-t)*self.h2*left/2
        lo=np.where(x>=80,0.,down(line.lo-error.hi))
        hi=np.where(x>=80,2.**-100,line.hi)
        return Interval(np.maximum(lo,0),np.minimum(hi,1))
    def exp_interval(self,x):
        x=as_interval(x)
        assert np.all(x.lo>=0)
        return Interval(self.exp_point(x.hi).lo,self.exp_point(x.lo).hi)
    def exp_minus(self,x):
        if not isinstance(x,Jet):return self.exp_interval(x)
        val=self.exp_interval(x.v)
        return Jet(val,-val*x.d,val*(x.d.square()-x.dd))
    def cdf(self,x):
        if not isinstance(x,Jet):return self.cdf_interval(x)
        val=self.cdf_interval(x.v)
        density=self.k*self.exp_interval((x.v.square()/2).clip(0,POS))
        return Jet(val,density*x.d,density*(x.dd-x.v*x.d.square()))


if __name__=='__main__':
    t=Tables()
    for x in [-20,-3,-.5,0,.5,1,2,8,20]:
        print(x,t.cdf(Interval(x)).report())
