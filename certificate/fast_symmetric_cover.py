"""Heuristic-only speedup: floating quadrature can request subdivisions.

All accepted leaves still use the unchanged rigorous base evaluator and
are independently replayed by verify_symmetric_triple_cover.py.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse,time
import numpy as np
from scipy.special import ndtr,ndtri
import symmetric_triple_cover as base
from weighted_interval_cover import tighten,parse_box,box_intervals

CUT=ndtri(1-np.arange(1,5)/160)
NODES,WEIGHTS=np.polynomial.legendre.leggauss(32)


def floating_point(evaluator,ref,mean):
    stencil,pairs=evaluator.args[:2];rho0=np.array(list(map(float,ref)));value=0.
    for t,weight in zip((NODES+1)/2,WEIGHTS/2):
        r=t*rho0;gradient=np.zeros(3)
        if len(stencil):
            e,a,b,u,sign,w=stencil.T;rho=r[e];p=r[np.where(e==0,1,0)];q=r[np.where(e==2,1,2)]
            cs=p+q;cm=p-q;pd=2*(1+rho);md=2*(1-rho);sd=np.sqrt(np.maximum(1-cs*cs/pd-cm*cm/md,1e-30))
            x=CUT[a];y=sign*CUT[b];difference=x-y;total=x+y
            conditional_mean=cs*total/pd+cm*difference/md
            tails=ndtr((-CUT[u]-conditional_mean)/sd)+ndtr((conditional_mean-CUT[u])/sd)
            density=np.exp(-difference**2/(4*(1-rho))-total**2/(4*(1+rho)))/(2*np.pi*np.sqrt(1-rho*rho))
            gradient+=np.bincount(e,weights=-w*density*tails,minlength=3)
        if len(pairs):
            e,a,b,sign,w=pairs.T;rho=r[e];x=CUT[a];y=sign*CUT[b]
            density=np.exp(-(x-y)**2/(4*(1-rho))-(x+y)**2/(4*(1+rho)))/(2*np.pi*np.sqrt(1-rho*rho))
            gradient+=np.bincount(e,weights=w*density,minlength=3)
        value+=weight*float(gradient@rho0)/evaluator.denominator
    return float(mean)+value


class SkipPoint(Exception):pass


class FastCover(base.Cover):
    def point(self,ref,risk):
        estimate=floating_point(self.evaluator,ref,self.mean)
        if estimate+float(base.KAPPA*sum(x*x for x in ref))+risk>float(self.mean)+1e-5:
            raise SkipPoint(estimate)
        return super().point(ref,risk)
    def evaluate(self,node):
        try:return super().evaluate(node)
        except SkipPoint as error:
            box=tighten(parse_box(node['box']));intervals=box_intervals(box,node['sign']);gradients=self.evaluator.gradient(intervals)
            scores=[float(h-l)*max(abs(row[0]),abs(row[1]),1e-5) for (l,h),row in zip(box,gradients)]
            return {'kind':'split','axis':max(range(3),key=lambda i:scores[i]),'reason':'floating_heuristic_only','floating_reference':error.args[0]},box


def initialize_fast():base.MODEL=FastCover()


def install_checkpoint_retry(state_path):
    original=Path.replace
    def replace(path,target):
        if Path(target)!=state_path:return original(path,target)
        for attempt in range(100):
            try:return original(path,target)
            except PermissionError:
                if attempt==99:raise
                time.sleep(.05)
    Path.replace=replace


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prefix',type=Path,default=Path(__file__).with_name('symmetric_triple_pilot'));p.add_argument('--seconds',type=float,default=900);p.add_argument('--max-nodes',type=int,default=10000);p.add_argument('--workers',type=int,default=2);p.add_argument('--resume',action='store_true');a=p.parse_args()
    base.initialize=initialize_fast
    install_checkpoint_retry(Path(str(a.prefix)+'_state.json'))
    base.run(a.prefix,a.seconds,a.max_nodes,a.workers,a.resume)
