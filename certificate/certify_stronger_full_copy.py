"""Sharpen only the constants in the existing full-duplication proof.

For aligned delta<=1/2048 the deficit is at least sqrt(delta)/80.
All scalar comparisons here use rational interval arithmetic.
"""
from fractions import Fraction as F
from pathlib import Path
import json
from certify_local import K,exp_minus,phi_cdf

def certificate():
    assert (K*exp_minus(F(2))).lo>F(53,1000)
    assert phi_cdf(-F(1,2)).lo-phi_cdf(-F(3)).hi>F(3,10)
    loss=F(53,1000)*F(3,10)
    # Existing proof has gain<=sqrt(delta)/400 on this unchanged domain.
    assert loss-F(1,400)>F(1,80)
    lower_delta=1-F(99993,100000)
    assert lower_delta>(F(1,10000)*80)**2
    return {'scope':'Constant improvement of existing full-copy theorem only',
            'delta_max':'1/2048','loss_coefficient_lower':str(loss),
            'gain_coefficient_upper':'1/400','deficit_coefficient':'1/80',
            'weighted_cap':'99993/100000','weighted_deficit_greater_than':'1/10000',
            'all_assertions_passed':True}

if __name__=='__main__':
    r=certificate();Path(__file__).with_name('stronger_full_copy_certificate.json').write_text(json.dumps(r,indent=2))
    print(json.dumps(r,indent=2))
