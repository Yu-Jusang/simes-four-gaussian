"""Certified exclusions of global maximizers, not pointwise Simes bounds.

A strict feasible ascent direction excludes a whole cell from containing
a global maximum. The gradient is bounded on an explicitly enlarged cell
so the argument also applies at singular positive-semidefinite endpoints.
"""
from fractions import Fraction as F
from itertools import product
from functools import lru_cache
import numpy as np
from interval_arithmetic import Interval as I


MARGIN=F(1,2**20)


@lru_cache(None)
def targets():
    g=1-MARGIN;out=[(F(0),F(0),F(0))]
    for e in range(3):
        for sign in [-1,1]:
            x=[F(0)]*3;x[e]=sign*g;out.append(tuple(x))
    for s,t in product([-1,1],repeat=2):out.append((s*g,t*g,s*t*g))
    return tuple(out)


def determinant(edges):
    a,b,c=edges;return 1-a*a-b*b-c*c+2*a*b*c


def corner_minimum(box,sign):
    return min(determinant((a,b,sign*d)) for a,b,d in product(*box))


def exclude(evaluator,box,sign,intervals):
    margin=I.fraction(MARGIN)
    expanded=[I(float((x-margin).lo),float((x+margin).hi)) for x in intervals]
    assert all(x.lo>-1 and x.hi<1 for x in expanded)
    gradient=evaluator.gradient(expanded)
    for target in targets():
        increase=I(0)
        for t,x,g in zip(target,intervals,gradient):
            increase=increase+(I.fraction(t)-x)*I(*g[:2])
        if increase.lo>0:
            return {'kind':'ascent','target':[str(t) for t in target],
                    'directional_lower':float(increase.lo),'expansion':str(MARGIN),
                    'gradient_enclosures':gradient[:,:2].tolist()}
    # All eight corner matrices positive definite imply the whole box is
    # positive definite by convexity. A nonzero coordinate derivative then
    # excludes a global maximum, even on an artificial canonical face.
    minimum=corner_minimum(box,sign)
    if minimum>0:
        for e,g in enumerate(gradient):
            if g[0]>0 or g[1]<0:
                return {'kind':'nonstationary','coordinate':e,
                        'gradient_enclosure':g[:2].tolist(),
                        'minimum_corner_determinant':str(minimum),'expansion':str(MARGIN)}
    return None
