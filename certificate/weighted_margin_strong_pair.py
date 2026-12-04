"""New quantitative weighted cover, isolated from all older certificates.

The target gap is 1/10000 for .5 <= maxabs <= .99993. No claim is made
unless the exhaustive tree terminates and a separate replay succeeds.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse
import weighted_strict_cover as base
from weighted_interval_path import enclose
from weighted_interval_cover import WEIGHTS
from weighted_interval_cover import tighten,parse_box

LOW=F(1,2);HIGH=F(99993,100000);GAP=F(1,10000)

class Model(base.StrictCover):
    def evaluate(self,node,reference_override=None,tight=False):
        box=tighten(parse_box(node['box']))
        from weighted_strong_margin_bound import bound
        boundary=bound(box)
        if boundary is not None:return boundary,None
        if box is not None and node['sign']==1 and min(l for l,h in box)>=1-F(1,2048):
            assert max(h for l,h in box)<=HIGH
            assert 1-HIGH>(80*GAP)**2
            return {'kind':'stronger_full_copy','deficit_lower':str(GAP),
                    'delta_lower':str(1-HIGH),'coefficient':'1/80'},None
        return super().evaluate(node,reference_override,tight)
    def point(self,ref,placement,tight=False,risk=None):
        key=(placement,ref,risk)
        if key not in self.cache:
            evaluator=self.evaluators[placement]
            self.cache[key]=enclose(ref,WEIGHTS[placement],tolerance=1e-6,
                                   max_segments=384,evaluator=evaluator,tables=evaluator.tables,
                                   stop_integral_upper=None if risk is None else -risk)
        return self.cache[key]

def initialize():
    base.LOW=LOW;base.HIGH=HIGH;base.GAP=GAP;base.MODEL=Model()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=300)
    p.add_argument('--workers',type=int,default=3);p.add_argument('--resume',action='store_true')
    p.add_argument('--max-nodes',type=int,default=50000)
    p.add_argument('--prefix',type=Path,default=Path(__file__).with_name('weighted_margin_strong_pair'))
    args=p.parse_args();base.LOW=LOW;base.HIGH=HIGH;base.GAP=GAP;base.initialize=initialize
    base.run(args.prefix,args.seconds,args.max_nodes,args.workers,args.resume)
