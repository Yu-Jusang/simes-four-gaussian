"""Exhaustive-tree replay for the new 1e-4 weighted margin.

The checker never imports earlier qualitative/ascent leaves as numerical
probability bounds. All accepted quantitative leaves are replayed here.
"""
from fractions import Fraction as F
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,json,time,hashlib
from weighted_margin_strong_pair import LOW,HIGH,GAP,initialize
from weighted_strict_cover import evaluate
from weighted_interval_cover import tighten,reference,parse_box,strings

def verify(prefix,seconds,workers,seeded=False):
    root=Path(__file__).parent;sp=Path(str(prefix)+'_state.json');raw=sp.read_bytes();state=json.loads(raw)
    lp=Path(str(prefix)+'_log.jsonl');lines=lp.read_bytes().splitlines(keepends=True)[:state['processed']]
    assert len(lines)==state['processed'] and state['gap']==str(GAP)
    assert F(state['lower'])==LOW and F(state['upper'])==HIGH
    frontier={f'{p}:{s}':{'id':f'{p}:{s}','placement':p,'sign':s,
                          'box':strings(((LOW,HIGH),(F(0),HIGH),(F(0),HIGH)))}
              for p in range(3) for s in (-1,1)}
    inherited={}
    if seeded:
        from weighted_margin_seeded import initial_forest
        frontier,inherited,sources=initial_forest()
        assert sources==state['sources']
    numeric=[];analytic=0
    for rawrow in lines:
        row=json.loads(rawrow);node=row['node'];result=row['result'];kind=result['kind']
        assert frontier.pop(node['id'])==node
        box=tighten(parse_box(node['box']))
        if kind=='split':
            assert box is not None;axis=result['axis'];assert axis in range(3)
            l,h=box[axis];mid=(l+h)/2;assert l<mid<h
            for suffix,pair in [('0',(l,mid)),('1',(mid,h))]:
                child=list(box);child[axis]=pair
                frontier[node['id']+suffix]={**node,'id':node['id']+suffix,'box':strings(child)}
        elif kind=='order_empty':assert box is None;analytic+=1
        elif kind=='PSD_empty':
            assert reference(box,node['sign'])[1]<0;analytic+=1
        elif kind in ('inherited_quantitative','inherited_PSD_empty'):
            assert seeded and inherited[node['id']]==result
            if kind=='inherited_quantitative':assert F(result['deficit_lower'])>=GAP
            analytic+=1
        elif kind=='stronger_full_copy':
            assert node['sign']==1 and min(l for l,h in box)>=1-F(1,2048)
            assert max(h for l,h in box)<=HIGH and 1-HIGH>(80*GAP)**2;analytic+=1
        elif kind=='strong_weighted_boundary':
            from weighted_strong_margin_bound import bound
            assert bound(box)==result;analytic+=1
        else:
            assert kind in ('interval','quantitative_ascent','quantitative_nonstationary')
            assert F(result['deficit_lower'])>=GAP
            numeric.append(node)
    assert frontier=={n['id']:n for n in state['queue']}
    deps=['weighted_margin_strong_pair.py','weighted_strict_cover.py','weighted_interval_cover.py',
          'weighted_interval_fast.py','weighted_interval_path.py','weighted_interval_taylor.py',
          'weighted_ascent_exclusion.py','interval_arithmetic.py','generate_interval_tables.py',
          'certify_stronger_full_copy.py','stronger_full_copy_certificate.json','duplication_certificate.json',
          'weighted_strong_margin_bound.py','certify_weighted_strong_margin.py',
          'weighted_strong_margin_certificate.json','weighted_strong_margin_replay.json']
    if seeded:deps+=['weighted_margin_seeded.py','weighted_strict_seeded.py','verify_weighted_cover.py']
    kernel=hashlib.sha256(b''.join(n.encode()+b'\0'+(root/n).read_bytes() for n in deps)).hexdigest()
    cache=Path(str(prefix)+'_rechecks.jsonl');checked={}
    if cache.exists():
        for line in cache.read_text().splitlines():
            item=json.loads(line)
            if item['kernel_sha256']==kernel and item['passed']:checked[item['node']['id']]=item
    todo=[n for n in numeric if n['id'] not in checked or checked[n['id']]['node']!=n]
    start=time.time();fresh=0
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool,cache.open('a') as stream:
        for at in range(0,len(todo),workers):
            if time.time()-start>=seconds:break
            batch=todo[at:at+workers]
            for node,(result,box) in zip(batch,pool.map(evaluate,batch)):
                assert result['kind'] in ('interval','quantitative_ascent','quantitative_nonstationary','stronger_full_copy','strong_weighted_boundary'),(node,result)
                assert F(result['deficit_lower'])>=GAP
                entry={'node':node,'kernel_sha256':kernel,'passed':True,'result':result}
                checked[node['id']]=entry;stream.write(json.dumps(entry)+'\n');fresh+=1
            stream.flush()
            if fresh%100<workers:print(json.dumps({'fresh':fresh,'elapsed':time.time()-start}),flush=True)
    count=sum(n['id'] in checked and checked[n['id']]['node']==n for n in numeric)
    out={'scope':'Weighted211 quantitative subdomain only','complete_certificate':not frontier and count==len(numeric),
         'lower':str(LOW),'upper':str(HIGH),'gap':str(GAP),'nodes':len(lines),'pending':len(frontier),
         'analytic_leaves':analytic,'numerical_leaves':len(numeric),'numerical_leaves_revalidated':count,
         'fresh_this_run':fresh,'kernel_sha256':kernel,'state_sha256':hashlib.sha256(raw).hexdigest(),
         'log_prefix_sha256':hashlib.sha256(b''.join(lines)).hexdigest(),'all_tree_assertions_passed':True,
         'elapsed':time.time()-start}
    Path(str(prefix)+'_verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=300);p.add_argument('--workers',type=int,default=3)
    p.add_argument('--prefix',type=Path,default=Path(__file__).with_name('weighted_margin_strong_pair'))
    p.add_argument('--seeded',action='store_true')
    a=p.parse_args();verify(a.prefix,a.seconds,a.workers,a.seeded)
