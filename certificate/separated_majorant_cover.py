"""Resumable rigorous expectation cover for a fixed separated bin majorant.

Only an empty tree and a successful replay can certify the configured bound.
Floating integration is permitted only to choose subdivisions, never leaves.
"""
from fractions import Fraction as F
from itertools import product,permutations,combinations
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse,hashlib,json,time
import numpy as np
from interval_arithmetic import Interval as I,Tables
from grouped_triple_gradient import GroupedFunction as Function
from weighted_interval_cover import WEIGHTS,tighten,reference,parse_box,strings,box_intervals
from weighted_interval_path import enclose
from weighted_interval_taylor import third_order_bound
from covariance_path import rejection
from fast_symmetric_cover import floating_point,install_checkpoint_retry

class Cover:
    def __init__(self,config):
        self.config=config;self.tables=Tables();co=list(map(F,config['coefficients']))
        assert len(co)==250
        a=np.array(co[:125],dtype=object).reshape(5,5,5);b=np.array(co[125:],dtype=object).reshape(5,5,5)
        assert np.array_equal(a,a.swapaxes(0,1)) and np.array_equal(b,b.swapaxes(1,2))
        for i,j,k,l in product(range(5),repeat=4):
            assert a[i,j,k]+a[i,j,l]+b[i,k,l]+b[j,k,l]>=rejection((i,j,k,l))
        assert 2*(F(config['targets']['A'])+F(config['targets']['B']))<=F(1,20)
        assert F(config['low'])>=0 and F(config['high'])<1
        self.functions={};self.means={};self.cache={};arrays={'A':a}
        for placement,weights in enumerate(WEIGHTS):
            distinguished=weights.index(2);other=[i for i in range(3) if i!=distinguished]
            arr=np.empty((5,5,5),dtype=object)
            for bins in product(range(5),repeat=3):arr[bins]=b[bins[distinguished],bins[other[0]],bins[other[1]]]
            arrays['B'+str(placement)]=arr
        self.arrays=arrays
        w=[F(1,80)]*4+[F(19,20)]
        for key,v in arrays.items():
            self.functions[key]=Function(list(v.ravel()),self.tables)
            self.means[key]=sum((v[bins]*w[bins[0]]*w[bins[1]]*w[bins[2]] for bins in product(range(5),repeat=3)),F(0))
        self.symmetries={key:[] for key in arrays};edges=list(combinations(range(3),2))
        for oldkey,old in arrays.items():
            for newkey,new in arrays.items():
                for perm in permutations(range(3)):
                    if all(new[bins]==old[tuple(bins[p] for p in perm)] for bins in product(range(5),repeat=3)):
                        mapping=[edges.index(tuple(sorted((perm[i],perm[j])))) for i,j in edges]
                        self.symmetries[oldkey].append((newkey,mapping))
    def remember(self,key,ref,point):
        """Reuse only exactly checked array permutations and coordinate signs."""
        for newkey,mapping in self.symmetries[key]:
            transformed=[F(0)]*3
            for edge,newedge in enumerate(mapping):transformed[newedge]=ref[edge]
            signs=[1,1 if transformed[0]>=0 else -1,1 if transformed[1]>=0 else -1]
            transformed=tuple(r*signs[i]*signs[j] for r,(i,j) in zip(transformed,combinations(range(3),2)))
            cachekey=(newkey,transformed)
            if cachekey not in self.cache or point['expectation_enclosure'][1]<self.cache[cachekey]['expectation_enclosure'][1]:
                self.cache[cachekey]=point if cachekey==(key,ref) else {
                    'expectation_enclosure':point['expectation_enclosure'],
                    'symmetry_source':{'key':key,'reference':list(map(str,ref))}}
        while len(self.cache)>2048:self.cache.pop(next(iter(self.cache)))
    def point(self,key,ref,risk):
        target=F(self.config['targets'][key[0]])
        cachekey=(key,ref)
        if cachekey in self.cache and F(self.cache[cachekey]['expectation_enclosure'][1])+F(risk)<=target:
            return self.cache[cachekey]
        from triple_factor_enclosure import enclose as factor_enclose
        factor=factor_enclose(self.arrays[key],ref,self.tables,target-F(risk))
        if factor is not None and F(factor['expectation_enclosure'][1])+F(risk)<=target:
            self.remember(key,ref,factor)
            return factor
        threshold=I.fraction(target-self.means[key])-I(risk)
        from triple_quartic_path import enclose as quartic_enclose
        path=quartic_enclose(ref,evaluator=self.functions[key],tolerance=1e-7,max_segments=256,
                            stop_integral_upper=float(threshold.lo))
        if path['deficit_integral_enclosure'][1]>float(threshold.lo):
            old=enclose(ref,evaluator=self.functions[key],tables=self.tables,tolerance=1e-7,max_segments=256,
                        stop_integral_upper=float(threshold.lo))
            if old['deficit_integral_enclosure'][1]<path['deficit_integral_enclosure'][1]:path=old
        val=I.fraction(self.means[key])+I(*path['deficit_integral_enclosure'])
        result=factor if factor is not None and factor['expectation_enclosure'][1]<float(val.hi) else {'expectation_enclosure':val.report(),'path':path}
        self.remember(key,ref,result)
        return self.cache.get(cachekey,result)
    def anchored_risk(self,evaluator,intervals,ref):
        anchor=[I.fraction(r) for r in ref]
        hull=[I(min(float(x.lo),float(r.lo)),max(float(x.hi),float(r.hi))) for x,r in zip(intervals,anchor)]
        gradient=evaluator.gradient(hull);risk=I(0)
        for x,r,g in zip(intervals,anchor,gradient):risk=risk+(x-r)*I(*g[:2])
        bound=float(risk.hi);method='gradient'
        cubic=third_order_bound(evaluator,intervals,ref,0.)
        if cubic is not None and cubic['upper_bound']<bound:bound=cubic['upper_bound'];method='Taylor3'
        return bound,method,gradient
    def evaluate(self,node,heuristic=True,reference_override=None):
        box=tighten(parse_box(node['box']));sign=node['sign'];key=node['key']
        if box is None:return {'kind':'order_empty'},None
        ref,det=reference(box,sign)
        if det<0:return {'kind':'PSD_empty','determinant':str(det)},None
        widths=[h-l for l,h in box];axis=max(range(3),key=lambda i:widths[i])
        if max(widths)>F(1,8):return {'kind':'split','axis':axis,'reason':'coarse'},box
        mid=tuple((l+h)/2 for l,h in box);a,b,c=mid
        if 1-a*a-b*b-c*c+2*sign*a*b*c>0:ref=(a,b,sign*c)
        evaluator=self.functions[key];target=F(self.config['targets'][key[0]])
        intervals=box_intervals(box,sign)
        if reference_override is not None:
            ref=reference_override;a,b,c=ref;assert 1-a*a-b*b-c*c+2*a*b*c>=0
        elif heuristic and self.cache:
            candidates=[(sum(abs(float(x-y)) for x,y in zip(ref,oldref)),oldref,point)
                        for (oldkey,oldref),point in self.cache.items() if oldkey==key]
            for distance,oldref,point in sorted(candidates,key=lambda x:x[0])[:3]:
                if distance>1/32:continue
                risk,method,_=self.anchored_risk(evaluator,intervals,oldref)
                upper=float((I(point['expectation_enclosure'][1])+I(risk)).hi)
                if F(upper)<=target:
                    return {'kind':'interval','upper':upper,'target':str(target),'reference':list(map(str,oldref)),
                            'risk':risk,'method':'cached_'+method,'point':point},None
        bound,method,gradient=self.anchored_risk(evaluator,intervals,ref)
        scores=[float(w)*max(abs(g[0]),abs(g[1]),1e-6) for w,g in zip(widths,gradient)]
        axis=max(range(3),key=lambda i:scores[i])
        if heuristic:
            estimate=floating_point(evaluator,ref,self.means[key])
            if estimate+bound>float(target)+1e-5:
                return {'kind':'split','axis':axis,'reason':'heuristic_only','risk':bound},box
        point=self.point(key,ref,bound)
        upper=float((I(point['expectation_enclosure'][1])+I(bound)).hi)
        if F(upper)<=target:
            return {'kind':'interval','upper':upper,'target':str(target),'reference':list(map(str,ref)),
                    'risk':bound,'method':method,'point':point},None
        return {'kind':'split','axis':axis,'reason':'interval_inconclusive','upper':upper},box

def roots(config):
    lo=F(config['low']);hi=F(config['high'])
    return [{'id':key+':'+str(sign),'key':key,'sign':sign,
             'box':strings(((lo if key=='A' else F(0),hi),(F(0),hi),(F(0),hi)))}
            for key in ('A','B0','B1','B2') for sign in (-1,1)]

MODEL=None
def initialize(config,seedlog=None):
    global MODEL
    MODEL=Cover(config)
    # Generation may reuse recorded proposals. Replay deliberately calls this
    # initializer without a seed and recomputes every accepted reference.
    if seedlog is not None and Path(seedlog).exists():
        payload=Path(seedlog).read_bytes();rows=payload.splitlines()
        if payload and not payload.endswith(b'\n'):rows=rows[:-1]
        accepted=[]
        for raw in reversed(rows):
            row=json.loads(raw);result=row['result']
            if result['kind']=='interval':accepted.append(row)
            if len(accepted)>=340:break
        for row in reversed(accepted):
            result=row['result'];MODEL.remember(row['node']['key'],tuple(map(F,result['reference'])),result['point'])
def evaluate(node):return MODEL.evaluate(node)
def replay(item):
    return MODEL.evaluate(item['node'],heuristic=False,reference_override=tuple(map(F,item['reference'])))

def run(configpath,prefix,seconds,workers,resume,maxnodes):
    raw=configpath.read_bytes();config=json.loads(raw);digest=hashlib.sha256(raw).hexdigest()
    state=Path(str(prefix)+'_state.json');log=Path(str(prefix)+'_log.jsonl')
    install_checkpoint_retry(state)
    if resume:
        old=json.loads(state.read_bytes());assert old['config_sha256']==digest
        queue=old['queue'];counts=Counter(old['counts']);processed=old['processed']
        rows=log.read_bytes().splitlines(keepends=True);assert len(rows)>=processed
        if len(rows)>processed:
            Path(str(prefix)+f'_uncheckpointed_{time.time_ns()}.jsonl').write_bytes(b''.join(rows[processed:]))
            log.write_bytes(b''.join(rows[:processed]))
    else:
        assert not state.exists() and not log.exists();queue=roots(config);counts=Counter();processed=0
    start=time.time();new=0;last=0
    def save():
        data={'scope':'Separated trivariate bounds; replay required','config_sha256':digest,'config_path':str(configpath),
              'processed':processed,'counts':dict(counts),'queue':queue,'elapsed_this_run':time.time()-start}
        temp=state.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2));temp.replace(state)
        return {k:v for k,v in data.items() if k not in ('queue','config_path')}|{'pending':len(queue)}
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(config,str(log))) as pool,log.open('a') as stream:
        while queue and time.time()-start<seconds and new<maxnodes:
            nodes=[queue.pop() for _ in range(min(workers,len(queue),maxnodes-new))]
            for node,(result,box) in zip(nodes,pool.map(evaluate,nodes)):
                stream.write(json.dumps({'node':node,'result':result})+'\n');counts[result['kind']]+=1;processed+=1;new+=1
                if result['kind']=='split':
                    axis=result['axis'];l,h=box[axis];mid=(l+h)/2
                    for suffix,pair in [('1',(mid,h)),('0',(l,mid))]:
                        child=list(box);child[axis]=pair;queue.append({**node,'id':node['id']+suffix,'box':strings(child)})
            if new-last>=50:
                stream.flush();print(json.dumps(save()),flush=True);last=new
        stream.flush();print(json.dumps(save()),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('config',type=Path);p.add_argument('--prefix',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=300);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--max-nodes',type=int,default=100000);p.add_argument('--resume',action='store_true')
    a=p.parse_args();run(a.config.resolve(),a.prefix.resolve(),a.seconds,a.workers,a.resume,a.max_nodes)
