"""Resumable dyadic cover of the unresolved weighted-three domain.

Canonical correlations are (a,b,sign*d), 0<=d<=b<=a<1. All three
placements of the repeated coordinate are included. Only an EMPTY queue
would establish completion. Every exclusion and interval leaf is logged;
a nonempty queue is explicitly an incomplete calculation.
"""
from fractions import Fraction as F
from pathlib import Path
from collections import Counter
import argparse,json,time
import numpy as np
from interval_arithmetic import Interval as I,up
from weighted_interval_path import enclose
from weighted_interval_fast import FastEvaluator


LOW=F(7,16);HIGH=F(4999,5000)
WEIGHTS=[(2,1,1),(1,2,1),(1,1,2)]


def tighten(box):
    (al,ah),(bl,bh),(dl,dh)=box
    al=max(al,bl,dl);bl=max(bl,dl);bh=min(bh,ah);dh=min(dh,bh,ah)
    if al>ah or bl>bh or dl>dh:return None
    return ((al,ah),(bl,bh),(dl,dh))


def reference(box,sign):
    a=box[0][0];b=box[1][0];l,h=box[2]
    d=l if sign<0 else max(l,min(h,a*b))
    det=1-a*a-b*b-d*d+2*sign*a*b*d
    return (a,b,sign*d),det


def box_intervals(box,sign):
    ans=[I(float(I.fraction(l).lo),float(I.fraction(h).hi)) for l,h in box]
    if sign<0:ans[2]=-ans[2]
    return ans


def strings(box):return [[str(x) for x in pair] for pair in box]
def parse_box(box):return tuple(tuple(F(x) for x in pair) for pair in box)


class Cover:
    def __init__(self):
        self.evaluators=[FastEvaluator(weights=w) for w in WEIGHTS]
        self.cache={};self.cache_hits=0
    def point(self,ref,placement,tight=False,risk=None):
        key=(placement,ref,tight,risk)
        if key in self.cache:self.cache_hits+=1;return self.cache[key]
        r=enclose(ref,WEIGHTS[placement],tolerance=1e-6 if tight else 1e-4,max_segments=256 if tight else 96,
                  evaluator=self.evaluators[placement],tables=self.evaluators[placement].tables,
                  stop_integral_upper=None if tight or risk is None else -risk)
        self.cache[key]=r;return r
    def evaluate(self,node,reference_override=None,tight=False):
        box=tighten(parse_box(node['box']));sign=node['sign'];placement=node['placement']
        if box is None:return {'kind':'order_empty'},None
        if box[0][1]<=LOW:return {'kind':'weak_correlation'},None
        if box[0][0]>=HIGH:return {'kind':'near_perfect_pair'},None
        # On the sorted positive chamber, d>=a*b makes every off-diagonal
        # precision entry nonpositive. Absolute Gaussian MTP2 and PRDS
        # therefore give Simes also after repeating any coordinate.
        if sign>0 and box[2][0]>=box[0][1]*box[1][1]:
            return {'kind':'MTP2'},None
        ref,det=reference(box,sign)
        # Exact determinant maximization: maximize in d by projecting a*b
        # onto [dlo,dhi] (or use dlo in the negative chamber). The resulting
        # maximum decreases in a,b when dlo<=min(alo,blo), so this corner
        # is both a PSD feasibility witness and an exact exclusion test.
        if det<0:return {'kind':'PSD_empty','maximum_determinant':str(det)},None
        # Avoid expensive point integration until the box is reasonably small.
        widths=[h-l for l,h in box]
        if max(widths)>F(1,8):
            axis=max(range(3),key=lambda i:widths[i])
            return {'kind':'split','axis':axis,'reason':'coarse'},box
        intervals=box_intervals(box,sign)
        if reference_override is None:
            from weighted_ascent_exclusion import exclude
            exclusion=exclude(self.evaluators[placement],box,sign,intervals)
            if exclusion is not None:return exclusion,None
        center=tuple((l+h)/2 for l,h in box)
        ca,cb,cd=center
        if 1-ca*ca-cb*cb-cd*cd+2*sign*ca*cb*cd>0:
            ref=(ca,cb,sign*cd)
        if reference_override is not None:ref=reference_override
        gradients=self.evaluators[placement].gradient(intervals)
        if tight:
            from weighted_interval_path import integrand
            other=integrand(intervals,I(1.),self.evaluators[placement].tables,
                            WEIGHTS[placement],return_gradient=True)
            for row,bound in zip(gradients,other):
                row[0]=max(row[0],float(bound.lo));row[1]=min(row[1],float(bound.hi))
                assert row[0]<=row[1]
        upper=I(0);contributions=[]
        for x,r,row in zip(intervals,ref,gradients):
            term=I(*row[:2])*(x-I.fraction(r))
            upper=upper+I(float(term.hi));contributions.append(float(term.hi))
        bound=float(upper.hi)
        method='first_derivative'
        # A directional Taylor bound retains cancellations in the gradient.
        # It is used only when the entire enclosing Schur-complement box
        # has a positive variance; otherwise the Lipschitz bound remains.
        anchor=[I.fraction(r) for r in ref]
        offsets=[x-r for x,r in zip(intervals,anchor)]
        directional=self.evaluators[placement].gradient(offsets,0.,1.,True,anchor=anchor)
        if np.isfinite(directional).all():
            atref=self.evaluators[placement].gradient(anchor)
            linear=I(0);second=I(0)
            for dx,g0,g in zip(offsets,atref,directional):
                linear=linear+dx*I(*g0[:2]);second=second+dx*I(*g[2:4])
            taylor=linear+I(0,max(0.,float(second.hi)))/2
            if float(taylor.hi)<bound:bound=float(taylor.hi);method='directional_Taylor'
        if bound>0:
            from weighted_interval_taylor import third_order_bound
            cubic=third_order_bound(self.evaluators[placement],intervals,ref,0.)
            if cubic is not None and cubic['upper_bound']<bound:
                bound=cubic['upper_bound'];method='third_order_remainder'
        risk=bound
        scores=[float(w)*max(abs(row[0]),abs(row[1]),1e-5) for w,row in zip(widths,gradients)]
        axis=max(range(3),key=lambda i:scores[i])
        if not tight:
            # Floating values only decide whether to subdivide sooner. They
            # NEVER validate or discard a feasible leaf.
            from weighted_covariance_path import probability as floating_probability
            a,b,c=map(float,ref);matrix=np.array([[1,a,b],[a,1,c],[b,c,1.]])
            doubled=WEIGHTS[placement].index(2);perm=[doubled]+[i for i in range(3) if i!=doubled]
            estimate,_=floating_probability(matrix[np.ix_(perm,perm)],epsabs=1e-7)
            if estimate+risk>=.05-5e-5:
                return {'kind':'split','axis':axis,'reason':'floating_heuristic_split_only',
                        'rigorous_risk_upper':risk,'floating_reference_value':estimate},box
        p=self.point(ref,placement,tight,risk)
        bound=float((I(p['enclosure'][1])+I(risk)).hi)
        if F(bound)<F(1,20):
            return {'kind':'interval','reference':[str(x) for x in ref],
                    'reference_enclosure':p['enclosure'],'gradient_enclosures':gradients[:,:2].tolist(),
                    'upper_bound':bound,'method':method,'point_segments':p['segments']},None
        # Split in the direction with the largest estimated uncertainty.
        return {'kind':'split','axis':axis,'reason':'interval_not_decisive',
                'attempted_upper_bound':bound,'reference_upper':p['enclosure'][1]},box


WORKER_COVER=None
def initialize_worker():
    global WORKER_COVER
    WORKER_COVER=Cover()
def evaluate_worker(node):return WORKER_COVER.evaluate(node)


def run(prefix,max_nodes,seconds,resume,workers=1):
    state=Path(str(prefix)+'_state.json');log=Path(str(prefix)+'_log.jsonl')
    if resume and state.exists():
        saved=json.loads(state.read_text());queue=saved['queue'];counts=Counter(saved['counts']);processed=saved['processed']
        lines=log.read_bytes().splitlines(keepends=True)
        assert len(lines)>=processed
        if len(lines)>processed:
            # Retain interrupted work separately, then resume the last
            # coherent checkpoint. No uncheckpointed leaf is silently used.
            recovery=Path(str(prefix)+f'_uncheckpointed_{time.time_ns()}.jsonl')
            recovery.write_bytes(b''.join(lines[processed:]))
            log.write_bytes(b''.join(lines[:processed]))
    else:
        assert not log.exists(),'Choose a fresh prefix or use --resume.'
        queue=[{'id':f'{p}:{s}', 'placement':p,'sign':s,
                'box':strings(((LOW,HIGH),(F(0),HIGH),(F(0),HIGH)))}
               for p in range(3) for s in [-1,1]]
        counts=Counter();processed=0
    cover=Cover() if workers==1 else None;started=time.time();new=0;last_saved=0
    pool=None
    if workers>1:
        from concurrent.futures import ProcessPoolExecutor
        pool=ProcessPoolExecutor(max_workers=workers,initializer=initialize_worker)
    with log.open('a',encoding='utf8') as stream:
        while queue and new<max_nodes and time.time()-started<seconds:
            batch=[queue.pop() for _ in range(min(workers,len(queue),max_nodes-new))]
            results=list(pool.map(evaluate_worker,batch)) if pool else [cover.evaluate(batch[0])]
            for node,(result,box) in zip(batch,results):
                counts[result['kind']]+=1;processed+=1;new+=1
                stream.write(json.dumps({'node':node,'result':result})+'\n')
                if result['kind']=='split':
                    axis=result['axis'];l,h=box[axis];mid=(l+h)/2
                    for suffix,pair in [('1',(mid,h)),('0',(l,mid))]:
                        child=list(box);child[axis]=pair
                        queue.append({**node,'id':node['id']+suffix,'box':strings(child)})
            if new-last_saved>=50:
                stream.flush();save(state,queue,counts,processed,cover,started)
                last_saved=new
                print(json.dumps({'processed':processed,'pending':len(queue),'counts':dict(counts),
                                  'elapsed':time.time()-started}),flush=True)
    save(state,queue,counts,processed,cover,started)
    if pool:pool.shutdown()
    print(state.read_text()[:1000] if not queue else json.dumps(
        {'status':'INCOMPLETE','processed':processed,'pending':len(queue),'counts':dict(counts),
         'elapsed':time.time()-started,'state':str(state)}),flush=True)


def save(path,queue,counts,processed,cover,started):
    data={'status':'COMPLETE' if not queue else 'INCOMPLETE',
          'scope':'Weighted three representatives only; not the general four-test conjecture',
          'processed':processed,'counts':dict(counts),'queue':queue,
          'cached_points_this_run':len(cover.cache) if cover else None,
          'cache_hits_this_run':cover.cache_hits if cover else None,
          'elapsed_seconds_this_run':time.time()-started}
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2));temp.replace(path)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prefix',default=str(Path(__file__).with_name('weighted_cover_pilot')))
    parser.add_argument('--max-nodes',type=int,default=500);parser.add_argument('--seconds',type=float,default=300)
    parser.add_argument('--resume',action='store_true');parser.add_argument('--workers',type=int,default=1);args=parser.parse_args()
    assert 1<=args.workers<=8
    run(Path(args.prefix),args.max_nodes,args.seconds,args.resume,args.workers)
