from pathlib import Path
from fractions import Fraction as F
from math import lcm
import json
root=Path(__file__).parent
cfg=json.loads((root/'separated_middle_v2_config.json').read_bytes())
co=list(map(F,cfg['coefficients']))
print('majorant denominator',lcm(*(x.denominator for x in co)))
ds=set();mx=0;count=0
for line in (root/'separated_middle_v3_log.jsonl').open():
    row=json.loads(line)
    if row['result']['kind']=='pair_majorant':
        c=list(map(F,row['result']['pair_coefficients']))
        d=lcm(*(x.denominator for x in c));ds.add(d)
        mx=max(mx,max(abs(int(x*d)) for x in c));count+=1
assert all(d<2**52 for d in ds) and mx<2**45
print('pair leaves',count,'denominators',sorted(ds),'maximum scaled coefficient',mx)
