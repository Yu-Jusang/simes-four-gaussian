"""Certified shortcut for the near-pair part of the weighted margin cover."""
from fractions import Fraction as F
from pathlib import Path
import json
from functools import lru_cache

LOW=F(4999,5000);HIGH=F(99993,100000);GAP=F(1,10000)

@lru_cache(None)
def verify_dependencies():
    from certify_weighted_strong_margin import scalars,Integral,RLO,RHI,TARGET
    assert scalars()['all_scalar_assertions_passed']
    root=Path(__file__).parent
    for name,n in [('weighted_strong_margin_certificate.json',512),('weighted_strong_margin_replay.json',1024)]:
        data=json.loads((root/name).read_bytes());assert data['all_assertions_passed'] and data['p_subintervals']==n
        leaves=data['leaves'];assert F(leaves[0]['interval'][0])==RLO and F(leaves[-1]['interval'][1])==RHI
        assert all(x['interval'][1]==y['interval'][0] for x,y in zip(leaves,leaves[1:]))
        assert all(F(v)>=TARGET for row in leaves for v in row['deficit_lower'])
        if n==1024:
            model=Integral(n)
            assert all(F(v)>=TARGET for row in leaves for v in model.lower(*map(F,row['interval'])))
    data=json.loads((root/'stronger_full_copy_certificate.json').read_bytes())
    assert data['all_assertions_passed'] and data['deficit_coefficient']=='1/80'
    from certify_stronger_full_copy import certificate
    assert certificate()['all_assertions_passed']
    return True

def bound(box):
    if box is not None and box[0][0]>=LOW and max(h for l,h in box)<=HIGH:
        assert verify_dependencies()
        return {'kind':'strong_weighted_boundary','deficit_lower':str(GAP)}
    return None
