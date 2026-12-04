"""Three-dimensional cover for E[g] + (3/10000) sum rho^2 <= E_I[g].

Only a verified empty queue would complete the stated trivariate domain.
The four-variable implication is a separate finite-majorant argument.
"""
from fractions import Fraction as F
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import lcm
import argparse,json,time,hashlib
import numpy as np
from triple_majorant_intervals import BinFunctionEvaluator,TripleMajorant
from interval_arithmetic import Interval as I,Tables
from weighted_interval_path import enclose
from weighted_interval_cover import tighten,reference,box_intervals,parse_box,strings
from weighted_interval_taylor import third_order_bound

LOW=F(9,20);HIGH=F(9,10);KAPPA=F(3,10000)


class Function(BinFunctionEvaluator):
    def __init__(self,values,tables):
        self.denominator=lcm(*(v.denominator for v in values))
        integers=np.array([int(v*self.denominator) for v in values],dtype=np.int64).reshape(5,5,5)
        super().__init__(integers,tables)
    def gradient(self,*args,**kwargs):
        out=super().gradient(*args,**kwargs)
        out[:,::2]=np.nextafter(out[:,::2]/self.denominator,-np.inf)
        out[:,1::2]=np.nextafter(out[:,1::2]/self.denominator,np.inf)
        return out


class Cover:
    def __init__(self):
        root=Path(__file__).parent;source=json.loads((root/'symmetric_triple_majorant_diagnostics.json').read_text())
        self.tables=Tables();TripleMajorant(source['coefficients'],self.tables)
        self.mean=F(source['single_triple_independent_mean']);self.evaluator=Function([F(x) for x in source['coefficients'][:125]],self.tables)
    def point(self,ref,risk):
        a,b,c=ref;assert 1-a*a-b*b-c*c+2*a*b*c>=0
        threshold=I.fraction(-KAPPA*sum(x*x for x in ref))-I(risk)
        path=enclose(ref,evaluator=self.evaluator,tables=self.tables,tolerance=1e-7,max_segments=96,stop_integral_upper=float(threshold.lo))
        value=I.fraction(self.mean)+I(*path['deficit_integral_enclosure'])
        return {'expectation_enclosure':value.report(),'path':path}
    def evaluate(self,node):
        box=tighten(parse_box(node['box']));sign=node['sign']
        if box is None:return {'kind':'order_empty'},None
        if box[0][1]<=LOW:return {'kind':'local_Hermite'},None
        ref,det=reference(box,sign)
        if det<0:return {'kind':'PSD_empty','maximum_determinant':str(det)},None
        widths=[h-l for l,h in box];axis=max(range(3),key=lambda i:widths[i])
        if max(widths)>F(1,8):return {'kind':'split','axis':axis,'reason':'coarse'},box
        center=tuple((l+h)/2 for l,h in box);a,b,c=center
        if 1-a*a-b*b-c*c+2*sign*a*b*c>0:ref=(a,b,sign*c)
        intervals=box_intervals(box,sign);anchor=[I.fraction(x) for x in ref]
        gradients=self.evaluator.gradient(intervals);first=I(0)
        for x,r,row in zip(intervals,anchor,gradients):first=first+(x-r)*I(*row[:2])
        bound=float(first.hi);method='first_derivative'
        cubic=third_order_bound(self.evaluator,intervals,ref,0.)
        if cubic is not None and cubic['upper_bound']<bound:bound=cubic['upper_bound'];method='third_order_remainder'
        penalty=I.fraction(KAPPA)*sum((x.square()-r.square() for x,r in zip(intervals,anchor)),I(0))
        bound=float((I(bound)+penalty).hi)
        scores=[float(w)*max(abs(row[0]),abs(row[1]),1e-5) for w,row in zip(widths,gradients)];axis=max(range(3),key=lambda i:scores[i])
        # A large risk only triggers a subdivision, never an exclusion.
        if bound>.003:return {'kind':'split','axis':axis,'reason':'large_risk','risk':bound},box
        point=self.point(ref,bound)
        upper=I(point['expectation_enclosure'][1])+I.fraction(KAPPA*sum(x*x for x in ref))+I(bound)
        if F(float(upper.hi))<=self.mean:
            return {'kind':'interval','reference':[str(x) for x in ref],'risk':bound,'method':method,
                    'reference_bound':point,'penalized_expectation_upper':float(upper.hi),'target':str(self.mean)},None
        return {'kind':'split','axis':axis,'reason':'interval_inconclusive','risk':bound,'attempted_upper':float(upper.hi)},box


MODEL=None
def initialize():
    global MODEL
    MODEL=Cover()
def evaluate(node):return MODEL.evaluate(node)


def run(prefix,seconds,max_nodes,workers,resume):
    root=Path(__file__).parent;source=root/'symmetric_triple_majorant_diagnostics.json';digest=hashlib.sha256(source.read_bytes()).hexdigest()
    state=Path(str(prefix)+'_state.json');log=Path(str(prefix)+'_log.jsonl')
    if resume:
        old=json.loads(state.read_text());assert old['majorant_source_sha256']==digest and old['high']==str(HIGH) and old['kappa']==str(KAPPA)
        queue=old['queue'];counts=Counter(old['counts']);processed=old['processed']
        lines=log.read_bytes().splitlines(keepends=True);assert len(lines)>=processed
        if len(lines)>processed:
            Path(str(prefix)+f'_uncheckpointed_{time.time_ns()}.jsonl').write_bytes(b''.join(lines[processed:]));log.write_bytes(b''.join(lines[:processed]))
    else:
        assert not state.exists() and not log.exists();counts=Counter();processed=0
        queue=[{'id':str(s),'sign':s,'box':strings(((LOW,HIGH),(F(0),HIGH),(F(0),HIGH)))} for s in (-1,1)]
    start=time.time();new=0
    def save():
        out={'status':'INCOMPLETE_UNVERIFIED','scope':'Trivariate symmetric-majorant quadratic bound only','majorant_source_sha256':digest,
             'low':str(LOW),'high':str(HIGH),'kappa':str(KAPPA),'processed':processed,'counts':dict(counts),'queue':queue,'elapsed_this_run':time.time()-start}
        temp=state.with_suffix('.tmp');temp.write_text(json.dumps(out));temp.replace(state)
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool,log.open('a') as stream:
        while queue and new<max_nodes and time.time()-start<seconds:
            nodes=[queue.pop() for _ in range(min(workers,len(queue),max_nodes-new))];results=list(pool.map(evaluate,nodes))
            for node,(result,box) in zip(nodes,results):
                if result['kind']=='split':
                    axis=result['axis'];l,h=box[axis];mid=(l+h)/2
                    for suffix,pair in [('1',(mid,h)),('0',(l,mid))]:
                        child=list(box);child[axis]=pair;queue.append({**node,'id':node['id']+suffix,'box':strings(child)})
                stream.write(json.dumps({'node':node,'result':result})+'\n');counts[result['kind']]+=1;processed+=1;new+=1
            stream.flush();save()
            if new%100<workers:print(json.dumps({'processed':processed,'queue':len(queue),'counts':dict(counts),'elapsed':time.time()-start}),flush=True)
        save()
    print(json.dumps({'status':'INCOMPLETE_UNVERIFIED','processed':processed,'queue':len(queue),'counts':dict(counts),'elapsed':time.time()-start}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prefix',type=Path,default=Path(__file__).with_name('symmetric_triple_pilot'));p.add_argument('--seconds',type=float,default=900);p.add_argument('--max-nodes',type=int,default=10000);p.add_argument('--workers',type=int,default=2);p.add_argument('--resume',action='store_true');a=p.parse_args()
    run(a.prefix,a.seconds,a.max_nodes,a.workers,a.resume)
