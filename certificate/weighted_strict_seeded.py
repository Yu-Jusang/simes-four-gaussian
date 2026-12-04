"""Refine only the gaps left by the completed weighted-three certificate.

The initial forest is the intersection of its verified leaves with a>=1/2,
plus six new chambers with 4999/5000<=a<=99999/100000. Interval and ascent
leaves with explicit deficits are inherited; qualitative MTP2 leaves are
subdivided afresh. Source files and the verified numerical kernel are hashed.
"""
from fractions import Fraction as F
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse,json,time,hashlib
from weighted_strict_cover import LOW,HIGH,GAP,initialize,evaluate as numerical_evaluate
from weighted_boundary_margin import bound as boundary_margin
from weighted_interval_cover import LOW as OLD_LOW,HIGH as OLD_HIGH,parse_box,strings,tighten,reference
from verify_weighted_cover import mathematical_kernel_hash


def evaluate(node):
    result=boundary_margin(tighten(parse_box(node['box'])))
    return (result,None) if result else numerical_evaluate(node)


def initial_forest():
    root=Path(__file__).parent;prefix=root/'weighted_cover_pilot'
    state=json.loads(Path(str(prefix)+'_state.json').read_text())
    verification=json.loads(Path(str(prefix)+'_verification.json').read_text())
    assert not state['queue'] and verification['complete_certificate']
    assert verification['kernel_sha256']==mathematical_kernel_hash()
    source_rows=[json.loads(line) for line in Path(str(prefix)+'_log.jsonl').read_text().splitlines()[:state['processed']]]
    assert len(source_rows)==state['processed']
    # Reconstruct the original exhaustive tree; the seeded forest must not
    # inherit an unexamined coverage assumption from a status string.
    frontier={f'{p}:{s}':{'id':f'{p}:{s}','placement':p,'sign':s,
              'box':strings(((OLD_LOW,OLD_HIGH),(F(0),OLD_HIGH),(F(0),OLD_HIGH)))}
              for p in range(3) for s in [-1,1]}
    source_counts=Counter()
    for row in source_rows:
        node=row['node'];result=row['result'];kind=result['kind'];source_counts[kind]+=1
        assert frontier.pop(node['id'])==node
        box=tighten(parse_box(node['box']))
        if kind=='split':
            axis=result['axis'];assert axis in range(3);l,h=box[axis];assert l<h;mid=(l+h)/2
            for suffix,pair in [('0',(l,mid)),('1',(mid,h))]:
                child=list(box);child[axis]=pair
                frontier[node['id']+suffix]={**node,'id':node['id']+suffix,'box':strings(child)}
        elif kind=='PSD_empty':assert reference(box,node['sign'])[1]<0
        elif kind=='MTP2':assert node['sign']>0 and box[2][0]>=box[0][1]*box[1][1]
        else:assert kind in ['interval','ascent','nonstationary']
    assert not frontier and dict(source_counts)==state['counts']
    # Use the freshly revalidated result for every original numerical leaf.
    checked={}
    for line in Path(str(prefix)+'_leaf_verifications.jsonl').read_text().splitlines():
        entry=json.loads(line)
        if entry['kernel_sha256']==verification['kernel_sha256']:checked[entry['leaf_sha256']]=entry['recomputed_result']
    nodes={};inherited={}
    for row in source_rows:
        original=row['result'];kind=original['kind']
        if kind=='split':continue
        source_node=row['node'];box=tighten(parse_box(source_node['box']))
        if box is None:continue
        box=list(box);box[0]=(max(LOW,box[0][0]),box[0][1]);box=tighten(tuple(box))
        if box is None:continue
        node={**source_node,'id':'o/'+source_node['id'],'box':strings(box)};nodes[node['id']]=node
        digest=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()
        if kind=='MTP2':continue
        if kind=='PSD_empty':
            inherited[node['id']]={'kind':'inherited_PSD_empty','source_leaf_sha256':digest};continue
        assert kind in ['interval','ascent','nonstationary'],kind
        result=checked[digest];recomputed_kind=result['kind']
        if recomputed_kind=='interval':gap=F(1,20)-F(result['upper_bound']);step=None
        elif recomputed_kind=='ascent':
            step=F(result['expansion'])/2;gap=step*F(result['directional_lower'])
        elif recomputed_kind=='nonstationary':
            step=min(F(result['expansion']),F(result['minimum_corner_determinant'])/18)
            gap=step*min(abs(F(x)) for x in result['gradient_enclosure'])
        else:raise AssertionError(recomputed_kind)
        assert gap>=GAP,(source_node['id'],gap)
        inherited[node['id']]={'kind':'inherited_quantitative','source_leaf_sha256':digest,
                              'deficit_lower':str(gap),'step':None if step is None else str(step),
                              'recomputed_source_kind':recomputed_kind}
    for placement in range(3):
        for sign in [-1,1]:
            name=f'h/{placement}:{sign}'
            nodes[name]={'id':name,'placement':placement,'sign':sign,
                         'box':strings(((OLD_HIGH,HIGH),(F(0),HIGH),(F(0),HIGH)))}
    names=['weighted_cover_pilot_state.json','weighted_cover_pilot_log.jsonl',
           'weighted_cover_pilot_verification.json','weighted_cover_pilot_leaf_verifications.jsonl']
    sources={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}
    return nodes,inherited,sources


def run(prefix,seconds,max_nodes,workers,resume):
    initial,inherited,sources=initial_forest()
    state=Path(str(prefix)+'_state.json');log=Path(str(prefix)+'_log.jsonl')
    if resume:
        old=json.loads(state.read_text());assert old['sources']==sources and F(old['gap'])==GAP
        queue=old['queue'];counts=Counter(old['counts']);processed=old['processed']
        rows=log.read_bytes().splitlines(keepends=True);assert len(rows)>=processed
        if len(rows)>processed:
            Path(str(prefix)+f'_uncheckpointed_{time.time_ns()}.jsonl').write_bytes(b''.join(rows[processed:]));log.write_bytes(b''.join(rows[:processed]))
    else:
        assert not state.exists() and not log.exists()
        queue=[node for name,node in initial.items() if name not in inherited];counts=Counter();processed=0
        with log.open('w') as stream:
            for name,result in inherited.items():
                stream.write(json.dumps({'node':initial[name],'result':result})+'\n');counts[result['kind']]+=1;processed+=1
    started=time.time();new=0;last=0
    def save():
        out={'status':'COMPLETE_UNVERIFIED' if not queue else 'INCOMPLETE','scope':'Seeded quantitative weighted-three subdomain',
             'lower':str(LOW),'upper':str(HIGH),'gap':str(GAP),'processed':processed,'counts':dict(counts),
             'queue':queue,'sources':sources,'initial_forest_size':len(initial),'inherited_leaves':len(inherited),
             'elapsed_this_run':time.time()-started}
        temp=state.with_suffix('.tmp');temp.write_text(json.dumps(out,indent=2));temp.replace(state);return out
    save()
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
                print(json.dumps({'new_nodes':new,'pending':len(queue),'counts':dict(counts),'elapsed':time.time()-started}),flush=True)
        stream.flush();out=save()
    print(json.dumps({k:v for k,v in out.items() if k!='queue'}|{'pending':len(queue)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=900);p.add_argument('--max-nodes',type=int,default=50000)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--resume',action='store_true')
    p.add_argument('--prefix',type=Path,default=Path(__file__).with_name('weighted_strict_seeded'))
    a=p.parse_args();run(a.prefix,a.seconds,a.max_nodes,a.workers,a.resume)
