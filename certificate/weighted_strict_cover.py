"""Quantitative weighted-three cover away from independence and perfect pairs.

Target: F_211 <= 1/20 - 10^-20 when 1/2 <= max|rho| <= 99999/100000.
The existing global weighted-three theorem is an explicit dependency for
quantitative ascent leaves.  No MTP2 leaf is accepted without a deficit.
An unfinished queue is not a theorem.
"""
from fractions import Fraction as F
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse,json,time
import numpy as np
from interval_arithmetic import Interval as I
from weighted_interval_cover import Cover,WEIGHTS,tighten,reference,parse_box,strings,box_intervals
from weighted_ascent_exclusion import exclude,MARGIN
from weighted_interval_taylor import third_order_bound
from weighted_covariance_path import probability as floating_probability

LOW=F(1,2);HIGH=F(99999,100000);GAP=F(1,10**20)


class StrictCover(Cover):
    def evaluate(self,node,reference_override=None,tight=False):
        box=tighten(parse_box(node['box']));sign=node['sign'];placement=node['placement']
        if box is None:return {'kind':'order_empty'},None
        ref,det=reference(box,sign)
        if det<0:return {'kind':'PSD_empty','maximum_determinant':str(det)},None
        widths=[h-l for l,h in box]
        if max(widths)>F(1,8):return {'kind':'split','axis':max(range(3),key=lambda i:widths[i]),'reason':'coarse'},box
        intervals=box_intervals(box,sign);evaluator=self.evaluators[placement]
        exclusion=exclude(evaluator,box,sign,intervals)
        if exclusion:
            if exclusion['kind']=='ascent':
                # Direction length <=2 in every coordinate.  This step
                # remains in the explicitly expanded gradient box.
                step=MARGIN/2;gain=step*F(exclusion['directional_lower'])
            else:
                # lambda_min >= det/9 for a 3x3 correlation matrix.
                # A coordinate perturbation of size det/18 stays PD.
                step=min(MARGIN,F(exclusion['minimum_corner_determinant'])/18)
                g=exclusion['gradient_enclosure'];gain=step*min(abs(F(g[0])),abs(F(g[1])))
            if gain>=GAP:
                return {'kind':'quantitative_'+exclusion['kind'],'step':str(step),
                        'deficit_lower':str(gain),'underlying_exclusion':exclusion},None
        center=tuple((l+h)/2 for l,h in box);a,b,c=center
        if 1-a*a-b*b-c*c+2*sign*a*b*c>0:ref=(a,b,sign*c)
        if reference_override is not None:ref=reference_override
        gradients=evaluator.gradient(intervals)
        if tight:
            from weighted_interval_path import integrand
            other=integrand(intervals,I(1),evaluator.tables,WEIGHTS[placement],return_gradient=True)
            for row,value in zip(gradients,other):
                row[0]=max(row[0],float(value.lo));row[1]=min(row[1],float(value.hi));assert row[0]<=row[1]
        risk=I(0)
        for x,r,g in zip(intervals,ref,gradients):risk=risk+I(float((I(*g[:2])*(x-I.fraction(r))).hi))
        bound=float(risk.hi);method='first_derivative'
        anchor=[I.fraction(r) for r in ref];dx=[x-r for x,r in zip(intervals,anchor)]
        directional=evaluator.gradient(dx,0.,1.,True,anchor=anchor)
        if np.isfinite(directional).all():
            atref=evaluator.gradient(anchor);linear=I(0);second=I(0)
            for delta,g,h in zip(dx,atref,directional):linear=linear+delta*I(*g[:2]);second=second+delta*I(*h[2:4])
            candidate=linear+I(0,max(0.,float(second.hi)))/2
            if candidate.hi<bound:bound=float(candidate.hi);method='directional_Taylor'
        if bound>0:
            cubic=third_order_bound(evaluator,intervals,ref,0.)
            if cubic and cubic['upper_bound']<bound:bound=cubic['upper_bound'];method='third_order_remainder'
        axis=max(range(3),key=lambda i:float(widths[i])*max(abs(gradients[i,0]),abs(gradients[i,1]),1e-5))
        if not tight:
            a,b,c=map(float,ref);matrix=np.array([[1,a,b],[a,1,c],[b,c,1.]])
            doubled=WEIGHTS[placement].index(2);perm=[doubled]+[j for j in range(3) if j!=doubled]
            estimate=floating_probability(matrix[np.ix_(perm,perm)],epsabs=1e-7)[0]
            if estimate+bound>=.05-5e-5:
                return {'kind':'split','axis':axis,'reason':'floating_heuristic_only','risk':bound},box
        point=self.point(ref,placement,tight,float((I(bound)+I.fraction(GAP)).hi))
        upper=float((I(point['enclosure'][1])+I(bound)).hi)
        if F(upper)<=F(1,20)-GAP:
            return {'kind':'interval','reference':[str(r) for r in ref],
                    'reference_enclosure':point['enclosure'],'gradient_enclosures':gradients[:,:2].tolist(),
                    'upper_bound':upper,'deficit_lower':str(F(1,20)-F(upper)),
                    'method':method,'point_segments':point['segments']},None
        return {'kind':'split','axis':axis,'reason':'interval_inconclusive','attempted_upper':upper},box


MODEL=None
def initialize():
    global MODEL
    MODEL=StrictCover()

def evaluate(node):return MODEL.evaluate(node)


def run(prefix,seconds,max_nodes,workers,resume):
    state=Path(str(prefix)+'_state.json');log=Path(str(prefix)+'_log.jsonl')
    if resume:
        old=json.loads(state.read_text());assert old['gap']==str(GAP)
        queue=old['queue'];counts=Counter(old['counts']);processed=old['processed']
        rows=log.read_bytes().splitlines(keepends=True);assert len(rows)>=processed
        if len(rows)>processed:
            Path(str(prefix)+f'_uncheckpointed_{time.time_ns()}.jsonl').write_bytes(b''.join(rows[processed:]));log.write_bytes(b''.join(rows[:processed]))
    else:
        assert not state.exists() and not log.exists()
        queue=[{'id':f'{p}:{s}','placement':p,'sign':s,'box':strings(((LOW,HIGH),(F(0),HIGH),(F(0),HIGH)))}
               for p in range(3) for s in [-1,1]]
        counts=Counter();processed=0
    started=time.time();new=0;last=0
    def save():
        data={'status':'COMPLETE_UNVERIFIED' if not queue else 'INCOMPLETE','scope':'Quantitative weighted-three subdomain only',
              'lower':str(LOW),'upper':str(HIGH),'gap':str(GAP),'processed':processed,'counts':dict(counts),'queue':queue,
              'dependency':'Completed global weighted (2,1,1) theorem','elapsed_this_run':time.time()-started}
        temp=state.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2));temp.replace(state)
        return data
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool,log.open('a') as stream:
        while queue and new<max_nodes and time.time()-started<seconds:
            batch=[queue.pop() for _ in range(min(workers,len(queue),max_nodes-new))]
            for node,(result,box) in zip(batch,pool.map(evaluate,batch)):
                stream.write(json.dumps({'node':node,'result':result})+'\n');counts[result['kind']]+=1;processed+=1;new+=1
                if result['kind']=='split':
                    axis=result['axis'];l,h=box[axis];mid=(l+h)/2
                    for suffix,pair in [('1',(mid,h)),('0',(l,mid))]:
                        child=list(box);child[axis]=pair;queue.append({**node,'id':node['id']+suffix,'box':strings(child)})
            if new-last>=50:
                stream.flush();out=save();last=new
                print(json.dumps({k:v for k,v in out.items() if k!='queue'}|{'pending':len(queue)}),flush=True)
        stream.flush();out=save()
    print(json.dumps({k:v for k,v in out.items() if k!='queue'}|{'pending':len(queue)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=900);p.add_argument('--max-nodes',type=int,default=50000)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--resume',action='store_true')
    p.add_argument('--prefix',type=Path,default=Path(__file__).with_name('weighted_strict_pilot'))
    a=p.parse_args();run(a.prefix,a.seconds,a.max_nodes,a.workers,a.resume)
