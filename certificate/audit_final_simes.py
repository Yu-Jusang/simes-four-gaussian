"""Read-only joins, artifact identities and analytic dependencies.

This supplements, and never replaces, the exhaustive numerical replays.
The default refuses to issue a full-proof audit while any region is open.
"""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
import argparse
import hashlib
import json

ROOT=Path(__file__).resolve().parent


def digest(name):
    return hashlib.sha256((ROOT/name).read_bytes()).hexdigest()


def kernel(names):
    return hashlib.sha256(b''.join(n.encode()+b'\0'+(ROOT/n).read_bytes() for n in names)).hexdigest()


def data(name):
    return json.loads((ROOT/name).read_bytes())


def state_and_log(prefix,report):
    state=data(prefix+'_state.json')
    assert digest(prefix+'_state.json')==report['state_sha256']
    rows=(ROOT/(prefix+'_log.jsonl')).read_bytes().splitlines(keepends=True)
    assert len(rows)>=state['processed']
    assert hashlib.sha256(b''.join(rows[:state['processed']])).hexdigest()==report['log_prefix_sha256']
    assert not state['queue']
    return state


def run(allow_incomplete=False):
    from verify_weighted_cover import mathematical_kernel_hash
    from weighted_margin_seeded import initial_forest,EXPECTED
    from verify_pair_augmented_cover import LEGACY_DEPS,EXPECTED_LEGACY
    from certify_stronger_pair_contraction import certificate as contraction
    from certify_weighted_boundary_profile import certificate as profile
    finite=data('finite_constant_replay_audit.json')
    assert finite['all_assertions_passed'] and len(finite['records'])==3
    for record in finite['records']:
        assert record['all_mathematical_fields_identical']
        assert digest(record['certificate'])==record['source_sha256']
    tables=data('elementary_table_replay_audit.json')
    assert tables['all_arrays_identical'] and len(tables['records'])==4
    assert digest('interval_tables.zip')==tables['source_zip_sha256']
    assert digest('interval_tables_metadata.json')==tables['source_metadata_sha256']
    reports={name:data(name+'_verification.json') for name in (
        'weighted_cover_pilot','weighted_margin_seeded','symmetric_triple_pilot','separated_middle_v3')}
    w=reports['weighted_cover_pilot'];assert w['complete_certificate']
    assert w['kernel_sha256']==mathematical_kernel_hash()
    assert w['numerical_leaves_recomputed']==w['numerical_leaves_required']==5562
    assert {n:digest(n) for n in EXPECTED}==EXPECTED
    forest,inherited,sources=initial_forest()
    assert sources==EXPECTED
    q=reports['weighted_margin_seeded'];assert q['complete_certificate']
    state_and_log('weighted_margin_seeded',q)
    deps=['weighted_margin_strong_pair.py','weighted_strict_cover.py','weighted_interval_cover.py',
          'weighted_interval_fast.py','weighted_interval_path.py','weighted_interval_taylor.py',
          'weighted_ascent_exclusion.py','interval_arithmetic.py','generate_interval_tables.py',
          'certify_stronger_full_copy.py','stronger_full_copy_certificate.json','duplication_certificate.json',
          'weighted_strong_margin_bound.py','certify_weighted_strong_margin.py',
          'weighted_strong_margin_certificate.json','weighted_strong_margin_replay.json',
          'weighted_margin_seeded.py','weighted_strict_seeded.py','verify_weighted_cover.py']
    assert kernel(deps)==q['kernel_sha256']
    assert q['numerical_leaves']==q['numerical_leaves_revalidated']==2863
    assert tuple(map(F,(q['lower'],q['upper'],q['gap'])))==(F(1,2),F(99993,100000),F(1,10000))
    s=reports['symmetric_triple_pilot'];assert s['complete_trivariate_certificate']
    state_and_log('symmetric_triple_pilot',s)
    deps=['symmetric_triple_cover.py','triple_majorant_intervals.py','weighted_interval_cover.py',
          'weighted_interval_taylor.py','weighted_interval_path.py','weighted_interval_fast.py',
          'interval_arithmetic.py','generate_interval_tables.py',
          'symmetric_triple_local_degree40_certificate.json','symmetric_majorant_audit.json']
    assert kernel(deps)==s['kernel_sha256']
    assert s['numeric_leaves']==s['numeric_leaves_revalidated']==2456
    # Audit the exact short table printed in the new paper.
    entries={}
    for value,strings in [
        (F(1,8),'123'),(F(1,6),'002 003 004'),(F(1,4),'001 011 111 133 333'),
        (F(1,3),'012 013 014 022 023 024 033 034 044'),
        (F(1,2),'000 112 113 114 233'),(F(1),'122 222')]:
        entries.update({tuple(map(int,t)):value for t in strings.split()})
    values=[entries.get(tuple(sorted(b)),F(0)) for b in product(range(5),repeat=3)]
    assert list(map(F,data('symmetric_triple_majorant_diagnostics.json')['coefficients']))==values*4
    for bins in product(range(5),repeat=4):
        rejection=int(any(sum(b<k for b in bins)>=k for k in range(1,5)))
        assert sum(entries.get(tuple(sorted(bins[:i]+bins[i+1:])),F(0)) for i in range(4))>=rejection
    local=data('symmetric_triple_local_degree40_certificate.json')
    assert local['degree']==40
    row=next(r for r in local['records'] if F(r['radius'])==F(9,20))
    assert row['verified'] and F(row['margin']['lower'])>F(3,10000)
    assert F(6,10000)*F(7,25)**2-F(11,256000)==F(3257,800000000)>0
    cfg=data('separated_middle_v2_config.json')
    coefficients=list(map(F,cfg['coefficients']));assert len(coefficients)==250
    assert all(0<=v<=2 and v.denominator&(v.denominator-1)==0 for v in coefficients)
    a=lambda i,j,k:coefficients[25*i+5*j+k]
    b=lambda i,j,k:coefficients[125+25*i+5*j+k]
    for i,j,k in product(range(5),repeat=3):
        assert a(i,j,k)==a(j,i,k) and b(i,j,k)==b(i,k,j)
    for i,j,k,l in product(range(5),repeat=4):
        rejection=int(any(sum(x<t for x in (i,j,k,l))>=t for t in range(1,5)))
        assert a(i,j,k)+a(i,j,l)+b(i,k,l)+b(j,k,l)>=rejection
    assert F(cfg['low'])==F(9,10)
    assert F(cfg['high'])==F(496751,500000)==1-2*F(57,1000)**2
    assert 2*sum(map(F,cfg['targets'].values()))==F(1,20)
    m=reports['separated_middle_v3']
    assert digest('separated_middle_v2_config.json')==m['config_sha256']
    legacy=kernel(LEGACY_DEPS);assert legacy==EXPECTED_LEGACY==m['legacy_kernel_sha256']
    pair=hashlib.sha256(legacy.encode()+b''.join(n.encode()+b'\0'+(ROOT/n).read_bytes()
        for n in ['certify_pair_marginal_cells.py','verify_pair_augmented_cover.py'])).hexdigest()
    assert pair==m['pair_kernel_sha256']
    if m['complete_certificate']:
        state_and_log('separated_middle_v3',m)
        assert m['numerical_leaves']==m['numerical_leaves_revalidated']
        assert m['all_tree_assertions_passed'] and m['pending']==0
        checked={}
        for name in ['separated_middle_v2_rechecks.jsonl','separated_middle_v3_rechecks.jsonl']:
            for line in (ROOT/name).read_bytes().splitlines():
                entry=json.loads(line)
                kind=entry['result']['kind']
                expected=legacy if kind=='interval' else pair
                if entry.get('passed') and entry['config_sha256']==m['config_sha256'] and entry['kernel_sha256']==expected:
                    checked[entry['node']['id']]=entry
        matched=0
        for line in (ROOT/'separated_middle_v3_log.jsonl').read_bytes().splitlines():
            row=json.loads(line);kind=row['result']['kind']
            if kind not in ('interval','pair_majorant'):continue
            entry=checked[row['node']['id']]
            assert entry['node']==row['node'] and entry['result']['kind']==kind
            assert F(entry['result']['upper'])<=F(cfg['targets'][row['node']['key'][0]])
            if kind=='pair_majorant':
                assert entry['result']['pair_coefficients']==row['result']['pair_coefficients']
            matched+=1
        assert matched==m['numerical_leaves']
    elif not allow_incomplete:
        raise AssertionError('Middle-region certificate is incomplete. No full proof audit issued.')
    print('Artifact identities and exact domain joins passed.',flush=True)
    assert contraction()['all_assertions_passed']
    assert profile()['all_assertions_passed']
    out={'scope':'Supplemental audit; relies on exhaustive numerical replay records',
         'complete_certificate':bool(m['complete_certificate']),
         'artifact_and_domain_assertions_passed':True,'analytic_dependencies_recomputed':True,
         'finite_hermite_replay_audit_sha256':digest('finite_constant_replay_audit.json'),
         'elementary_table_replay_audit_sha256':digest('elementary_table_replay_audit.json'),
         'all_middle_replay_records_matched':bool(m['complete_certificate']),
         'source_weighted_forest_size':len(forest),'source_inherited_candidates':len(inherited),
         'verification_report_hashes':{name:digest(name+'_verification.json') for name in reports}}
    if m['complete_certificate']:
        (ROOT/'final_simes_audit.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--allow-incomplete',action='store_true')
    run(p.parse_args().allow_incomplete)
