"""Certify individual cells using exact pair-function majorants.

This is not an exhaustive cover. It leaves the ongoing cover unchanged.
"""
from pathlib import Path
from fractions import Fraction as F
from itertools import product,combinations
import json,time
from interval_arithmetic import Interval as I
from separated_majorant_cover import Cover
from symmetric_triple_cover import Function
from weighted_interval_cover import tighten,parse_box,box_intervals
from triple_quartic_path import enclose

def evaluate(model,node,coefficients,ref,floating_upper=None):
    a,b,c=ref
    assert max(abs(a),abs(b),abs(c))<1 and 1-a*a-b*b-c*c+2*a*b*c>=0
    co=list(map(F,coefficients));assert len(co)==75
    edges=list(combinations(range(3),2));bins=list(product(range(5),repeat=3))
    values=[sum(co[25*e+5*b[i]+b[j]] for e,(i,j) in enumerate(edges)) for b in bins]
    original=list(model.arrays[node['key']].ravel())
    assert all(v>=g for v,g in zip(values,original))
    fn=Function(values,model.tables)
    assert len(fn.args[0])==0,'Pair majorants must have no conditional stencil.'
    weights=[F(1,80)]*4+[F(19,20)]
    mean=sum(v*weights[b[0]]*weights[b[1]]*weights[b[2]] for v,b in zip(values,bins))
    box=tighten(parse_box(node['box']));assert box is not None
    intervals=box_intervals(box,node['sign'])
    risk,method,_=model.anchored_risk(fn,intervals,ref)
    target=F(model.config['targets'][node['key'][0]])
    # Generation-only early rejection. A numerical replay never supplies
    # this hint, and no true result can be returned through this branch.
    if floating_upper is not None and floating_upper+risk>float(target)+1e-6:
        return {'passed':False,'proposal_rejected':True,'risk':risk}
    threshold=I.fraction(target-mean)-I(risk)
    path=enclose(ref,fn,max_segments=128,tolerance=1e-8,stop_integral_upper=float(threshold.lo))
    bound=I.fraction(mean)+I(*path['deficit_integral_enclosure'])+I(risk)
    return {'passed':F(float(bound.hi))<=target,'upper':float(bound.hi),'target':str(target),
            'risk':risk,'risk_method':method,'mean':str(mean),'path':path}

def run():
    root=Path(__file__).parent;start=time.time()
    model=Cover(json.loads((root/'separated_middle_v2_config.json').read_bytes()))
    proposals=json.loads((root/'pair_marginal_relaxation_diagnostic.json').read_bytes())['records']
    records=[]
    for proposal in proposals:
        if not proposal['below_target_at_reference']:continue
        ref=tuple(map(F,proposal['reference']))
        result=evaluate(model,proposal['node'],proposal['pair_coefficients'],ref)
        row={'node':proposal['node'],'pair_coefficients':proposal['pair_coefficients'],
             'reference':proposal['reference'],'result':result}
        records.append(row)
        print(json.dumps({'id':row['node']['id'],'passed':result['passed'],'upper':result['upper'],
                          'elapsed':time.time()-start}),flush=True)
        (root/'pair_marginal_cell_certificates.json').write_text(json.dumps({'scope':'Individual cells only; no full cover',
            'records':records,'elapsed':time.time()-start},indent=2))

if __name__=='__main__':run()
