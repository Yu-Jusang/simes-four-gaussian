"""Exact cover-tree reconstruction and fresh scalar interval leaf replay."""
from fractions import Fraction as F
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,json,time,hashlib
from symmetric_triple_cover import LOW,HIGH,KAPPA,initialize,evaluate
from weighted_interval_cover import tighten,reference,parse_box,strings


def main(prefix,seconds,workers):
    root=Path(__file__).parent;state_path=Path(str(prefix)+'_state.json');log_path=Path(str(prefix)+'_log.jsonl')
    raw=state_path.read_bytes();state=json.loads(raw);lines=log_path.read_bytes().splitlines(keepends=True);assert len(lines)>=state['processed']
    rows=[json.loads(x) for x in lines[:state['processed']]]
    assert state['low']==str(LOW) and state['high']==str(HIGH) and state['kappa']==str(KAPPA)
    source=root/'symmetric_triple_majorant_diagnostics.json';assert hashlib.sha256(source.read_bytes()).hexdigest()==state['majorant_source_sha256']
    frontier={str(s):{'id':str(s),'sign':s,'box':strings(((LOW,HIGH),(F(0),HIGH),(F(0),HIGH)))} for s in (-1,1)}
    numeric=[];analytic=0
    for row in rows:
        node=row['node'];result=row['result'];assert frontier.pop(node['id'])==node
        box=tighten(parse_box(node['box']));kind=result['kind']
        if kind=='split':
            assert box is not None;axis=result['axis'];l,h=box[axis];mid=(l+h)/2;assert l<mid<h
            for suffix,pair in [('0',(l,mid)),('1',(mid,h))]:
                child=list(box);child[axis]=pair;new={**node,'id':node['id']+suffix,'box':strings(child)};assert new['id'] not in frontier;frontier[new['id']]=new
        elif kind=='order_empty':assert box is None;analytic+=1
        elif kind=='local_Hermite':assert box is not None and box[0][1]<=LOW;analytic+=1
        elif kind=='PSD_empty':
            assert box is not None;ref,det=reference(box,node['sign']);assert det<0 and str(det)==result['maximum_determinant'];analytic+=1
        elif kind=='interval':
            assert F(result['penalized_expectation_upper'])<=F(result['target']);numeric.append(node)
        else:raise AssertionError(kind)
    assert frontier=={node['id']:node for node in state['queue']}
    dependencies=['symmetric_triple_cover.py','triple_majorant_intervals.py','weighted_interval_cover.py','weighted_interval_taylor.py','weighted_interval_path.py','weighted_interval_fast.py','interval_arithmetic.py','generate_interval_tables.py','symmetric_triple_local_degree40_certificate.json','symmetric_majorant_audit.json']
    kernel=hashlib.sha256(b''.join(name.encode()+b'\0'+(root/name).read_bytes() for name in dependencies)).hexdigest()
    cache=Path(str(prefix)+'_leaf_rechecks.jsonl');verified={}
    if cache.exists():
        for line in cache.read_text().splitlines():
            record=json.loads(line)
            if record['kernel_sha256']==kernel and record['majorant_source_sha256']==state['majorant_source_sha256'] and record['passed']:
                verified[record['node']['id']]=record
    pending=[node for node in numeric if node['id'] not in verified or verified[node['id']]['node']!=node]
    start=time.time();fresh=0
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool,cache.open('a') as stream:
        for at in range(0,len(pending),workers):
            if time.time()-start>=seconds:break
            batch=pending[at:at+workers];replays=list(pool.map(evaluate,batch))
            for node,(result,box) in zip(batch,replays):
                assert result['kind']=='interval',('Previously accepted interval did not revalidate',node,result)
                record={'node':node,'passed':True,'kernel_sha256':kernel,'majorant_source_sha256':state['majorant_source_sha256'],'fresh_result':result}
                stream.write(json.dumps(record)+'\n');verified[node['id']]=record;fresh+=1
            stream.flush()
            if fresh%50<workers:print(json.dumps({'fresh_replays':fresh,'elapsed':time.time()-start}),flush=True)
    count=sum(node['id'] in verified and verified[node['id']]['node']==node for node in numeric)
    complete=not frontier and count==len(numeric)
    out={'scope':'Trivariate symmetric-majorant quadratic domain, not unrestricted m4','complete_trivariate_certificate':complete,
         'state_sha256':hashlib.sha256(raw).hexdigest(),'log_prefix_sha256':hashlib.sha256(b''.join(lines[:state['processed']])).hexdigest(),
         'kernel_sha256':kernel,'processed_nodes':len(rows),'pending_nodes':len(frontier),'analytic_leaves_rechecked':analytic,
         'numeric_leaves':len(numeric),'numeric_leaves_revalidated':count,'fresh_replays_this_run':fresh,
         'all_tree_assertions_passed':True,'elapsed':time.time()-start}
    Path(str(prefix)+'_verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prefix',type=Path,default=Path(__file__).with_name('symmetric_triple_pilot'));p.add_argument('--seconds',type=float,default=300);p.add_argument('--workers',type=int,default=2);a=p.parse_args();main(a.prefix,a.seconds,a.workers)
