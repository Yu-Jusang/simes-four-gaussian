"""Recompute the three Hermite certificates in an isolated local copy."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent


def stable(obj):
    if isinstance(obj,dict):return {k:stable(v) for k,v in obj.items() if not k.startswith('elapsed')}
    if isinstance(obj,list):return [stable(v) for v in obj]
    return obj


def main():
    target=ROOT/'finite_constant_replay_20261202'
    assert target.resolve().parent==ROOT
    target.mkdir(exist_ok=True)
    # Never rewrite the source certificates or their frozen hash identities.
    for pattern in ['*.py','*.json']:
        for source in ROOT.glob(pattern):shutil.copy2(source,target/source.name)
    for name in ['interval_tables.zip','mixed_hermite_coefficients.zip']:
        shutil.copy2(ROOT/name,target/name)
    jobs=[(['certify_neighborhood.py'],'neighborhood_certificate.json'),
          (['certify_weighted_three.py'],'weighted_three_certificate.json'),
          (['certify_symmetric_triple_local.py','--degree','40','--legacy-rounding'],
           'symmetric_triple_local_degree40_certificate.json')]
    records=[];start=time.time()
    for args,result in jobs:
        print('Recomputing '+result,flush=True)
        with (target/(args[0]+'.txt')).open('w',encoding='utf8') as log:
            subprocess.run([sys.executable,*args],cwd=target,stdout=log,stderr=subprocess.STDOUT,check=True)
        original=(ROOT/result).read_bytes();fresh=(target/result).read_bytes()
        assert stable(json.loads(original))==stable(json.loads(fresh)),result
        records.append({'certificate':result,'all_mathematical_fields_identical':True,
                        'source_sha256':hashlib.sha256(original).hexdigest(),
                        'fresh_sha256':hashlib.sha256(fresh).hexdigest()})
        print('Passed '+result,flush=True)
    out={'scope':'Fresh exact replay of the three weak-correlation Hermite certificates',
         'all_assertions_passed':True,'records':records,'elapsed':time.time()-start}
    (ROOT/'finite_constant_replay_audit.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()
