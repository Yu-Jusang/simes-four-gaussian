"""Reconstruct the complete tree and replay old and pair-majorant leaves.

Old numerical replays remain usable only under their unchanged kernel.
Pair-majorant replays have a distinct digest and are checked from their
exact submitted coefficients; neither LP fitting nor floating bivariate
probabilities are trusted by this checker.
"""
from pathlib import Path
from fractions import Fraction as F
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from itertools import product,combinations
import argparse,hashlib,json,time
from separated_majorant_cover import Cover,roots
from weighted_interval_cover import tighten,parse_box,strings,reference
from certify_pair_marginal_cells import evaluate as certify_pair

LEGACY_DEPS=['separated_majorant_cover.py','symmetric_triple_cover.py','triple_majorant_intervals.py',
 'weighted_interval_cover.py','weighted_interval_fast.py','weighted_interval_path.py','weighted_interval_taylor.py',
 'interval_arithmetic.py','generate_interval_tables.py','covariance_path.py','triple_factor_enclosure.py',
 'grouped_triple_gradient.py','triple_quartic_path.py','triple_majorant_taylor.py','interval_taylor.py','normal_taylor.py']
EXPECTED_LEGACY='0e1fdf68c7e2bde91c92650eb411a5eecbd434b81b70a6c7b7af0614c965e260'
MODEL=None

def initialize(config):
    global MODEL
    MODEL=Cover(config)

def replay(row):
    node=row['node'];r=row['result'];ref=tuple(map(F,r['reference']))
    if r['kind']=='interval':
        result,_=MODEL.evaluate(node,heuristic=False,reference_override=ref)
        assert result['kind']=='interval',(node,result)
    else:
        assert r['kind']=='pair_majorant'
        result=certify_pair(MODEL,node,r['pair_coefficients'],ref)
        assert result['passed'],(node,result)
        result={'kind':'pair_majorant','pair_coefficients':r['pair_coefficients'],
                'reference':r['reference'],**result}
    assert F(result['upper'])<=F(MODEL.config['targets'][node['key'][0]])
    return result

def exact_pair_check(model,row):
    co=list(map(F,row['result']['pair_coefficients']));assert len(co)==75
    edges=list(combinations(range(3),2))
    for b in product(range(5),repeat=3):
        assert sum(co[25*e+5*b[i]+b[j]] for e,(i,j) in enumerate(edges))>=model.arrays[row['node']['key']][b]

def verify(configpath,prefix,seconds,workers,legacy_prefix,fresh):
    start=time.time();root=Path(__file__).parent;raw=configpath.read_bytes();config=json.loads(raw)
    digest=hashlib.sha256(raw).hexdigest();model=Cover(config)
    kernel=hashlib.sha256(b''.join(n.encode()+b'\0'+(root/n).read_bytes() for n in LEGACY_DEPS)).hexdigest()
    assert kernel==EXPECTED_LEGACY,'Legacy mathematical kernel changed.'
    pairkernel=hashlib.sha256(kernel.encode()+b''.join(n.encode()+b'\0'+(root/n).read_bytes()
        for n in ['certify_pair_marginal_cells.py','verify_pair_augmented_cover.py'])).hexdigest()
    statebytes=Path(str(prefix)+'_state.json').read_bytes();state=json.loads(statebytes)
    assert state['config_sha256']==digest
    lines=Path(str(prefix)+'_log.jsonl').read_bytes().splitlines(keepends=True)[:state['processed']]
    assert len(lines)==state['processed'];frontier={n['id']:n for n in roots(config)}
    numeric=[];analytic=0;paircount=0
    for line in lines:
        row=json.loads(line);n=row['node'];r=row['result'];kind=r['kind']
        assert frontier.pop(n['id'])==n
        box=tighten(parse_box(n['box']))
        if kind=='split':
            assert box is not None;axis=r['axis'];assert axis in (0,1,2)
            l,h=box[axis];mid=(l+h)/2;assert l<mid<h
            for suffix,pair in [('0',(l,mid)),('1',(mid,h))]:
                child=list(box);child[axis]=pair
                frontier[n['id']+suffix]={**n,'id':n['id']+suffix,'box':strings(child)}
        elif kind=='order_empty':assert box is None;analytic+=1
        elif kind=='PSD_empty':assert box is not None and reference(box,n['sign'])[1]<0;analytic+=1
        else:
            assert kind in ('interval','pair_majorant')
            assert F(r['upper'])<=F(config['targets'][n['key'][0]])
            if kind=='pair_majorant':exact_pair_check(model,row);paircount+=1
            numeric.append(row)
    assert frontier=={n['id']:n for n in state['queue']}
    cache=Path(str(prefix)+'_rechecks.jsonl');checked={}
    if not fresh:
        for source in [Path(str(legacy_prefix)+'_rechecks.jsonl'),cache]:
            if not source.exists():continue
            payload=source.read_bytes();cachelines=payload.splitlines()
            if payload and not payload.endswith(b'\n'):cachelines=cachelines[:-1]
            for line in cachelines:
                r=json.loads(line)
                if r.get('passed') and r['config_sha256']==digest and r['kernel_sha256'] in (kernel,pairkernel):
                    kind=r['result']['kind']
                    if r['kernel_sha256']==(kernel if kind=='interval' else pairkernel):checked[r['node']['id']]=r
    def valid(row):
        c=checked.get(row['node']['id'])
        return c is not None and c['node']==row['node'] and c['result']['kind']==row['result']['kind']
    todo=[row for row in numeric if not valid(row)]
    todo.sort(key=lambda row:row['result']['kind']!='pair_majorant')
    freshcount=0;at=0;inflight={}
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(config,)) as pool,cache.open('a') as stream:
        while at<len(todo) or inflight:
            while at<len(todo) and len(inflight)<workers and time.time()-start<seconds:
                row=todo[at];at+=1;inflight[pool.submit(replay,row)]=row
            if not inflight:break
            done,_=wait(inflight,return_when=FIRST_COMPLETED)
            for future in done:
                row=inflight.pop(future);result=future.result();kind=result['kind']
                record={'node':row['node'],'result':result,'passed':True,'config_sha256':digest,
                        'kernel_sha256':kernel if kind=='interval' else pairkernel}
                checked[row['node']['id']]=record;stream.write(json.dumps(record)+'\n');freshcount+=1
            stream.flush()
            if freshcount%100<len(done):print(json.dumps({'fresh':freshcount,'elapsed':time.time()-start}),flush=True)
    count=sum(valid(row) for row in numeric)
    out={'scope':'Separated middle-region certificate with exact pair majorants',
         'complete_certificate':not frontier and count==len(numeric),'config_sha256':digest,
         'legacy_kernel_sha256':kernel,'pair_kernel_sha256':pairkernel,
         'state_sha256':hashlib.sha256(statebytes).hexdigest(),'log_prefix_sha256':hashlib.sha256(b''.join(lines)).hexdigest(),
         'processed':len(lines),'pending':len(frontier),'analytic_leaves':analytic,
         'numerical_leaves':len(numeric),'pair_majorant_leaves':paircount,'numerical_leaves_revalidated':count,
         'fresh':freshcount,'all_tree_assertions_passed':True,'elapsed':time.time()-start}
    Path(str(prefix)+'_verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('config',type=Path);p.add_argument('--prefix',type=Path,required=True)
    p.add_argument('--legacy-prefix',type=Path,default=Path(__file__).with_name('separated_middle_v2'))
    p.add_argument('--seconds',type=float,default=3600);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--fresh',action='store_true');a=p.parse_args()
    verify(a.config.resolve(),a.prefix.resolve(),a.seconds,a.workers,a.legacy_prefix.resolve(),a.fresh)
