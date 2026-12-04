"""Reuse already revalidated interval leaves for the stronger 1e-4 gap.

Unlike the old tiny-gap cover, qualitative and ascent leaves are NOT
inherited. All new leaves use the stronger-pair model and a separate replay.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse,hashlib
import weighted_strict_seeded as old
from weighted_margin_strong_pair import LOW,HIGH,GAP,initialize
from weighted_strict_cover import evaluate
from fast_symmetric_cover import install_checkpoint_retry

EXPECTED={
 'weighted_cover_pilot_state.json':'81bd2f7b72101e785f28253239a98e8f201ede476442c356daaf48edd1b383d3',
 'weighted_cover_pilot_log.jsonl':'2e7fe59d1cd74e332704020d89676f4b3c6b005ae18ccba04dd3bbd869b48df8',
 'weighted_cover_pilot_verification.json':'33f16a0c102cfcecae418766154cb9108c6d763ac9d0e66dbf881d68749cf91f',
 'weighted_cover_pilot_leaf_verifications.jsonl':'1b50060373327199d7040a4a47654087eeb09e1654788a94abc70b7f69bfb09d'}
ORIGINAL_FOREST=old.initial_forest

def initial_forest():
    root=Path(__file__).parent
    assert {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in EXPECTED}==EXPECTED
    old.LOW=LOW;old.HIGH=HIGH;old.GAP=F(1,10**20)
    try:nodes,inherited,sources=ORIGINAL_FOREST()
    finally:old.GAP=GAP
    inherited={key:value for key,value in inherited.items()
               if value['kind']=='inherited_PSD_empty' or
               (value.get('recomputed_source_kind')=='interval' and F(value['deficit_lower'])>=GAP)}
    assert sources==EXPECTED
    return nodes,inherited,sources

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=600);p.add_argument('--workers',type=int,default=3)
    p.add_argument('--resume',action='store_true');p.add_argument('--max-nodes',type=int,default=100000)
    p.add_argument('--prefix',type=Path,default=Path(__file__).with_name('weighted_margin_seeded'))
    a=p.parse_args();old.LOW=LOW;old.HIGH=HIGH;old.GAP=GAP;old.initialize=initialize;old.evaluate=evaluate;old.initial_forest=initial_forest
    install_checkpoint_retry(Path(str(a.prefix)+'_state.json'))
    old.run(a.prefix,a.seconds,a.max_nodes,a.workers,a.resume)
