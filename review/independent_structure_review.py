"""Independent, stdlib-only reconstruction of the released covariance trees.

This checks coverage and replay provenance, NOT the correctness of numerical
enclosures. It does not import any original proof module or mutate the release.
"""
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter
import hashlib
import json

ROOT = Path(__file__).parent
DATA = ROOT / 'independent_review_20261202'


def read(name):
    return json.loads((DATA / name).read_bytes())


def rows(prefix):
    state = read(prefix + '_state.json')
    raw = (DATA / (prefix + '_log.jsonl')).read_bytes().splitlines()
    assert len(raw) == state['processed'] and not state['queue']
    return [json.loads(x) for x in raw]


def canonical_box(raw):
    bounds = [[Q(x) for x in pair] for pair in raw]
    # Independently propagate a >= b >= d to a fixed point.
    while True:
        old = [pair[:] for pair in bounds]
        for i in (0, 1):
            bounds[i][0] = max(bounds[i][0], bounds[i+1][0])
            bounds[i+1][1] = min(bounds[i+1][1], bounds[i][1])
        if any(l > h for l, h in bounds):
            return None
        if bounds == old:
            return bounds


def determinant(x):
    a, b, c = x
    return 1 - a*a - b*b - c*c + 2*a*b*c


def det_max(box, sign):
    a, b = box[0][0], box[1][0]
    lo, hi = box[2]
    c = lo if sign < 0 else min(hi, max(lo, a*b))
    return determinant((a, b, sign*c))


def encode(box):
    return [[str(x) for x in pair] for pair in box]


def check_tree(source, roots):
    frontier = {n['id']: n for n in roots}
    leaves = []
    for row in source:
        node, result = row['node'], row['result']
        assert frontier.pop(node['id']) == node
        box = canonical_box(node['box'])
        kind = result['kind']
        if kind == 'split':
            assert box is not None
            axis = result['axis']
            assert axis in range(3)
            low, high = box[axis]
            mid = (low + high) / 2
            assert low < mid < high
            for suffix, pair in [('0', (low, mid)), ('1', (mid, high))]:
                child = [x[:] for x in box]
                child[axis] = pair
                n = dict(node, id=node['id']+suffix, box=encode(child))
                assert n['id'] not in frontier
                frontier[n['id']] = n
            continue
        leaves.append(row)
        if kind == 'order_empty':
            assert box is None
        else:
            assert box is not None
        if kind in ('PSD_empty', 'inherited_PSD_empty'):
            assert det_max(box, node['sign']) < 0
        if kind == 'MTP2':
            assert node['sign'] == 1 and box[2][0] >= box[0][1]*box[1][1]
        if 'reference' in result:
            r = list(map(Q, result['reference']))
            assert max(map(abs, r)) < 1 and determinant(r) >= 0
    assert not frontier
    return leaves


def basic_roots(low, high, symmetric=False):
    ans = []
    for p in ([None] if symmetric else range(3)):
        for sign in (-1, 1):
            n = {'id': str(sign) if symmetric else f'{p}:{sign}', 'sign': sign,
                 'box': encode([(low,high), (Q(0),high), (Q(0),high)])}
            if p is not None:
                n['placement'] = p
            ans.append(n)
    return ans


def main():
    global_rows = rows('weighted_cover_pilot')
    global_leaves = check_tree(global_rows, basic_roots(Q(7,16),Q(4999,5000)))
    sym = check_tree(rows('symmetric_triple_pilot'), basic_roots(Q(9,20),Q(9,10),True))
    cfg = read('separated_middle_v2_config.json')
    high = Q(cfg['high'])
    middle_roots = [dict(id=f'{key}:{s}', key=key, sign=s,
                        box=encode([(Q(9,10) if key=='A' else Q(0),high),(Q(0),high),(Q(0),high)]))
                    for key in ('A','B0','B1','B2') for s in (-1,1)]
    middle = check_tree(rows('separated_middle_v3'), middle_roots)
    # Build the margin forest independently from *every* original source leaf.
    forest = []
    for row in global_leaves:
        n = row['node']; box = canonical_box(n['box'])
        box[0][0] = max(Q(1,2), box[0][0])
        box = canonical_box(encode(box))
        if box is not None:
            forest.append(dict(n, id='o/'+n['id'], box=encode(box)))
    for n in basic_roots(Q(4999,5000), Q(99993,100000)):
        forest.append(dict(n, id='h/'+n['id']))
    margin = check_tree(rows('weighted_margin_seeded'), forest)
    # Check all legacy replay identities using their full leaf contents.
    cache = {}
    for raw in (DATA/'weighted_cover_pilot_leaf_verifications.jsonl').read_text().splitlines():
        entry = json.loads(raw)
        cache[entry['leaf_sha256']] = entry
    required = 0
    for row in global_leaves:
        if row['result']['kind'] not in ('interval','ascent','nonstationary'):
            continue
        digest = hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()
        result = cache[digest]['recomputed_result']
        if result['kind']=='interval':
            assert Q(result['upper_bound']) < Q(1,20)
        elif result['kind']=='ascent':
            assert result['directional_lower'] > 0
        else:
            assert result['kind']=='nonstationary'
            l,h = result['gradient_enclosure']
            assert l>0 or h<0
        required += 1
    # Every numeric result must link to its exact node and satisfy its target.
    matched = {}
    for name, leaves, files in [
        ('symmetric', sym, ['symmetric_triple_pilot_leaf_rechecks.jsonl']),
        ('margin', margin, ['weighted_margin_seeded_rechecks.jsonl']),
        ('middle', middle, ['separated_middle_v2_rechecks.jsonl','separated_middle_v3_rechecks.jsonl'])]:
        cache = {}
        for file in files:
            for raw in (DATA/file).read_text().splitlines():
                entry=json.loads(raw)
                assert entry['passed']
                cache[entry['node']['id']]=entry
        count=0
        for row in leaves:
            if row['result']['kind'] not in ('interval','pair_majorant'):
                continue
            entry=cache[row['node']['id']]
            assert entry['node']==row['node']
            result=entry.get('fresh_result',entry.get('result'))
            if name=='symmetric':
                assert Q(result['target'])==Q(12811,1024000)
                assert Q(result['penalized_expectation_upper'])<=Q(12811,1024000)
            elif name=='margin':
                assert Q(result['deficit_lower'])>=Q(1,10000)
            else:
                assert Q(result['upper'])<=Q(cfg['targets'][row['node']['key'][0]])
                if result['kind']=='pair_majorant':
                    assert result['pair_coefficients']==row['result']['pair_coefficients']
            count+=1
        matched[name]=count
    report={'independent_code_no_proof_module_imports':True,
            'scope':'Exact coverage and provenance only; no fresh numerical leaf replay',
            'tree_node_counts':dict(global_weighted=len(global_rows),symmetric=len(rows('symmetric_triple_pilot')),
                                   margin=len(rows('weighted_margin_seeded')),middle=len(rows('separated_middle_v3'))),
            'leaf_kind_counts':{n:dict(Counter(r['result']['kind'] for r in v)) for n,v in
                                [('global',global_leaves),('symmetric',sym),('margin',margin),('middle',middle)]},
            'replay_records_matched':dict(global_weighted=required,**matched),'passed':True}
    (ROOT/'independent_structure_review.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
