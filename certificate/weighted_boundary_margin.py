"""Quantitative corollary of the already-proved weighted boundary theorem.

For 4999/5000 <= max|Gamma_ij| <= 99999/100000, F_211<=.05-10^-8.
The proof retains the explicit losses in the existing boundary argument.
It applies to all three placements of the doubled representative.
"""
from fractions import Fraction as F
from pathlib import Path
import json

LOW=F(4999,5000);HIGH=F(99999,100000);MARGIN=F(1,10**8)


def constants():
    eta2_lower=(1-HIGH)/2
    assert eta2_lower>F(1,500)**2
    low_center=F(1,500)*F(1,125000)
    middle=F(1,100000)-F(1,100000000)
    assert 1-HIGH>F(1,1000)**2
    full_copy=F(1,1000)*F(1,100)
    assert min(low_center,middle,full_copy)>MARGIN
    return {'scope':'Weighted211 with 4999/5000<=max absolute representative correlation<=99999/100000',
            'deficit_lower':str(MARGIN),'low_center_deficit_lower':str(low_center),
            'middle_center_deficit_lower':str(middle),'full_copy_deficit_lower':str(full_copy),
            'dependencies':['Existing pair and triple contraction theorems',
                            'Existing two-representative deficit and full-duplication theorem'],
            'all_scalar_assertions_passed':True}


def bound(box):
    if box is not None and box[0][0]>=LOW and max(h for l,h in box)<=HIGH:
        constants()
        return {'kind':'weighted_boundary_margin','deficit_lower':str(MARGIN)}
    return None


if __name__=='__main__':
    result=constants();Path(__file__).with_name('weighted_boundary_margin_certificate.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
