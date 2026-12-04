"""Check the subdivision tree; optionally recompute all interval leaves.

A structural audit alone is NOT a numerical certificate. Completion also
requires an empty frontier and recomputation of every numerical leaf.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import argparse,json,time,hashlib
from weighted_interval_cover import LOW,HIGH,strings,parse_box,tighten,reference,Cover


VERIFIER_COVER=None
class VerificationCover(Cover):
    def point(self,ref,placement,tight=False,risk=None):
        if not tight or risk is None:return super().point(ref,placement,tight,risk)
        from weighted_interval_path import enclose
        from weighted_interval_cover import WEIGHTS
        key=('verification',placement,ref,risk)
        if key not in self.cache:
            evaluator=self.evaluators[placement]
            self.cache[key]=enclose(ref,WEIGHTS[placement],tolerance=1e-6,max_segments=256,
                                   evaluator=evaluator,tables=evaluator.tables,
                                   stop_integral_upper=-risk-1e-12)
        return self.cache[key]


def initialize_verifier():
    global VERIFIER_COVER
    VERIFIER_COVER=VerificationCover()


def recompute_leaf(row):
    node=row['node'];r=row['result'];box=tighten(parse_box(node['box']))
    if r['kind']=='interval':
        ref=tuple(F(x) for x in r['reference'])
        result,_=VERIFIER_COVER.evaluate(node,reference_override=ref,tight=True)
        assert result['kind']=='interval',(node['id'],'leaf did not revalidate',result)
    else:
        from weighted_ascent_exclusion import exclude
        from weighted_interval_cover import box_intervals
        result=exclude(VERIFIER_COVER.evaluators[node['placement']],box,node['sign'],box_intervals(box,node['sign']))
        assert result is not None,(node['id'],'maximizer exclusion did not revalidate')
    return result


def mathematical_kernel_hash():
    names=['interval_arithmetic.py','weighted_interval_path.py','weighted_interval_fast.py',
           'weighted_interval_cover.py','weighted_interval_taylor.py','weighted_ascent_exclusion.py',
           'generate_interval_tables.py','interval_tables_metadata.json','certify_local.py']
    root=Path(__file__).parent
    return hashlib.sha256(b''.join(name.encode()+b'\0'+(root/name).read_bytes() for name in names)).hexdigest()


def verify(prefix,recheck=False,workers=1,seconds=float('inf'),fresh=False):
    state=json.loads(Path(str(prefix)+'_state.json').read_text())
    nodes={f'{p}:{s}':{'id':f'{p}:{s}','placement':p,'sign':s,
             'box':strings(((LOW,HIGH),(F(0),HIGH),(F(0),HIGH)))}
           for p in range(3) for s in [-1,1]}
    counts=Counter();checked=0;leaves=[];number=0
    with Path(str(prefix)+'_log.jsonl').open() as stream:
        for number in range(1,state['processed']+1):
            line=stream.readline();assert line,'log shorter than saved checkpoint'
            row=json.loads(line);node=row['node'];r=row['result'];kind=r['kind']
            assert nodes.pop(node['id'])==node,(number,'node mismatch')
            box=tighten(parse_box(node['box']));counts[kind]+=1
            if kind=='split':
                assert box is not None;axis=r['axis'];assert axis in range(3)
                l,h=box[axis];assert l<h;mid=(l+h)/2
                for suffix,pair in [('0',(l,mid)),('1',(mid,h))]:
                    child=list(box);child[axis]=pair
                    nodes[node['id']+suffix]={**node,'id':node['id']+suffix,'box':strings(child)}
            elif kind=='order_empty':assert box is None
            elif kind=='weak_correlation':assert box[0][1]<=LOW
            elif kind=='near_perfect_pair':assert box[0][0]>=HIGH
            elif kind=='MTP2':assert node['sign']>0 and box[2][0]>=box[0][1]*box[1][1]
            elif kind=='PSD_empty':assert reference(box,node['sign'])[1]<0
            elif kind in ('ascent','nonstationary'):
                from weighted_ascent_exclusion import targets,corner_minimum,exclude,MARGIN
                assert F(r['expansion'])==MARGIN
                if kind=='ascent':
                    assert tuple(F(x) for x in r['target']) in targets()
                    assert r['directional_lower']>0
                else:
                    assert corner_minimum(box,node['sign'])>0
                    lo,hi=r['gradient_enclosure'];assert lo>0 or hi<0
                leaves.append(row)
            elif kind=='interval':
                assert F(r['upper_bound'])<F(1,20)
                ref=tuple(F(x) for x in r['reference']);a,b,c=ref
                assert 1-a*a-b*b-c*c+2*a*b*c>=0
                coords=(a,b,node['sign']*c)
                assert all(l<=v<=h for v,(l,h) in zip(coords,box))
                leaves.append(row)
            else:raise AssertionError(('unknown leaf kind',kind))
    assert number==state['processed'];assert dict(counts)==state['counts']
    assert nodes=={n['id']:n for n in state['queue']}
    kernel=mathematical_kernel_hash();cached=0;new_checks=0
    if recheck:
        cache=Path(str(prefix)+'_leaf_verifications.jsonl');known=set()
        if cache.exists() and not fresh:
            for line in cache.read_text().splitlines():
                try:entry=json.loads(line)
                except json.JSONDecodeError:continue
                if entry['kernel_sha256']==kernel:known.add(entry['leaf_sha256'])
        todo=[]
        for row in leaves:
            digest=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()
            if digest in known:cached+=1
            else:todo.append((row,digest))
        started=time.time();pool=None
        if workers>1:
            from concurrent.futures import ProcessPoolExecutor
            pool=ProcessPoolExecutor(max_workers=workers,initializer=initialize_verifier)
        else:initialize_verifier()
        with cache.open('a',encoding='utf8') as stream:
            if cache.stat().st_size and cache.read_bytes()[-1:]!=b'\n':stream.write('\n')
            for offset in range(0,len(todo),workers):
                if time.time()-started>=seconds:break
                batch=todo[offset:offset+workers]
                results=list(pool.map(recompute_leaf,[r for r,_ in batch])) if pool else [recompute_leaf(batch[0][0])]
                for (row,digest),result in zip(batch,results):
                    stream.write(json.dumps({'node_id':row['node']['id'],'kernel_sha256':kernel,
                                             'leaf_sha256':digest,'recomputed_result':result})+'\n')
                    new_checks+=1
                stream.flush()
                if new_checks%40<workers:print('rechecked numerical leaves',new_checks,'cached',cached,flush=True)
        if pool:pool.shutdown()
        checked=cached+new_checks
    out={'structure_valid':True,'logged_nodes':number,'pending_cells':len(nodes),
         'counts':dict(counts),'numerical_leaves_recomputed':checked,
         'numerical_leaves_required':len(leaves),'new_leaf_recomputations':new_checks,
         'cached_leaf_recomputations':cached,'kernel_sha256':kernel,
         'complete_certificate':bool(recheck and not nodes and checked==len(leaves)),
         'scope':'Weighted three representatives; a nonempty frontier is not a proof.'}
    Path(str(prefix)+'_verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prefix',default=str(Path(__file__).with_name('weighted_cover_pilot')))
    p.add_argument('--recheck-leaves',action='store_true');p.add_argument('--workers',type=int,default=1)
    p.add_argument('--seconds',type=float,default=float('inf'));p.add_argument('--fresh',action='store_true');a=p.parse_args()
    assert 1<=a.workers<=8
    verify(Path(a.prefix),a.recheck_leaves,a.workers,a.seconds,a.fresh)
