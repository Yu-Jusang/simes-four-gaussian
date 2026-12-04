"""Exact comparisons for a simpler near-boundary quantitative profile.

The analytic proof yields deficit min(sqrt(1-M)/80,1/10000) for
weighted211 whenever 4999/5000 <= M < 1. This certificate reuses the
already revalidated scalar and one-dimensional comparisons.
"""
from fractions import Fraction as F
from pathlib import Path
import json
from weighted_strong_margin_bound import verify_dependencies

def certificate():
    assert verify_dependencies()
    # Small-center loss, after its splitting gain, is at least .018*eta_w;
    # eta_w=sqrt((1-M)/2). This dominates sqrt(1-M)/80.
    assert F(9,500)**2>F(2,80**2)
    # The intermediate-center integral loses at most 1e-10 to splitting.
    assert F(101,10**6)-F(1,10**10)>F(1,10000)
    # The original cap gives the former uniform-margin special case.
    assert 1-F(99993,100000)>(80*F(1,10000))**2
    # If a=1-2t is strongest, M<=a/sqrt(1-t)<=1-t.
    # Squaring the last inequality gives t*(1-t-t^2)>=0.
    tmax=F(57,1000)**2
    assert 0<tmax<F(1,2) and 1-tmax-tmax*tmax>0
    assert F(1,80)>F(17,10000)
    assert F(1,10000)>F(17,10000)*F(57,1000)
    return {'scope':'Analytic boundary profile and exact gluing comparisons; not full m4',
            'weighted_maximum_lower':'4999/5000','weighted_maximum_upper_exclusive':'1',
            'profile':'min(sqrt(1-M)/80,1/10000)',
            'strongest_pair_lower':'496751/500000','all_assertions_passed':True}

if __name__=='__main__':
    result=certificate();Path(__file__).with_name('weighted_boundary_profile_certificate.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
