"""Corrected midpoint path integration with outward fourth-order remainder.

This is an optional trivariate integration kernel, not a domain certificate.
The normalized coefficient f_n is f^(n)/n!, so integration on a symmetric
interval of width h gives h*f_0+h^3*f_2/12+h^5*[f_4]/80.
"""
import heapq,time,json
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from interval_arithmetic import Interval as I,down,up
from triple_majorant_taylor import core


def coefficients(evaluator,base,left,right,order):
    rhos=np.zeros((3,order+1,2))
    for e,x in enumerate(base):
        rhos[e,0]=(x*I(left,right)).report()
        rhos[e,1]=x.report()
    values=core(rhos,*evaluator.args)
    if not np.isfinite(values).all():return None
    return [sum((x*I(*values[e,n]) for e,x in enumerate(base)),I(0))/evaluator.denominator
            for n in range(order+1)]


def segment(evaluator,base,left,right):
    width=right-left;middle=left+width/2
    basic=evaluator.integrand(base,left,right,False)*width
    wide=coefficients(evaluator,base,left,right,4)
    used=False
    if wide is not None:
        local=coefficients(evaluator,base,middle,middle,2)
        if local is not None:
            h=I(width);h2=h.square()
            corrected=h*local[0]+h*h2*local[2]/12+h*h2.square()*wide[4]/80
            basic=I(max(float(basic.lo),float(corrected.lo)),min(float(basic.hi),float(corrected.hi)))
            assert basic.lo<=basic.hi
            used=True
    return {'left':left,'right':right,'lo':float(basic.lo),'hi':float(basic.hi),'quartic':used}


def enclose(base,evaluator,tolerance=1e-7,max_segments=256,stop_integral_upper=None):
    start=time.time();base=[x if isinstance(x,I) else I.fraction(x) for x in base]
    first=segment(evaluator,base,0.,1.);counter=0
    heap=[(-(first['hi']-first['lo']),counter,first)];low=first['lo'];high=first['hi']
    while len(heap)<max_segments and float(up(high-low))>tolerance:
        if stop_integral_upper is not None and high<stop_integral_upper:break
        _,_,old=heapq.heappop(heap);middle=(old['left']+old['right'])/2
        assert old['left']<middle<old['right']
        children=[segment(evaluator,base,old['left'],middle),segment(evaluator,base,middle,old['right'])]
        low=float(down(down(down(low-old['lo'])+children[0]['lo'])+children[1]['lo']))
        high=float(up(up(up(high-old['hi'])+children[0]['hi'])+children[1]['hi']))
        for child in children:
            counter+=1;heapq.heappush(heap,(-(child['hi']-child['lo']),counter,child))
    return {'deficit_integral_enclosure':[low,high],'segments':len(heap),'method':'corrected_midpoint_fourth_order',
            'segment_data':sorted((x[2] for x in heap),key=lambda s:s['left']),'elapsed_seconds':time.time()-start}


if __name__=='__main__':
    from separated_majorant_cover import Cover
    from weighted_interval_path import enclose as old_enclose
    folder=Path(__file__).parent;model=Cover(json.loads((folder/'separated_middle_v2_config.json').read_bytes()))
    rows=[json.loads(x) for x in (folder/'separated_middle_v2_log.jsonl').read_text().splitlines()]
    candidates=[r for r in rows if r['result']['kind']=='interval' and 'path' in r['result']['point']][-3:]
    records=[]
    for row in candidates:
        key=row['node']['key'];ref=list(map(F,row['result']['reference']));fn=model.functions[key]
        threshold=float((I.fraction(F(model.config['targets'][key[0]])-model.means[key])-I(row['result']['risk'])).lo)
        # Warm compilation before recording comparative wall times.
        coefficients(fn,[I.fraction(x) for x in ref],0.,.25,4)
        old=old_enclose(ref,evaluator=fn,tables=model.tables,max_segments=256,tolerance=1e-7,stop_integral_upper=threshold)
        new=enclose(ref,fn,stop_integral_upper=threshold)
        a,b=old['deficit_integral_enclosure'],new['deficit_integral_enclosure']
        assert max(a[0],b[0])<=min(a[1],b[1])
        record={'id':row['node']['id'],'reference':list(map(str,ref)),
                'old':{k:v for k,v in old.items() if k!='segment_data'},
                'new':{k:v for k,v in new.items() if k!='segment_data'}}
        records.append(record);print(json.dumps(record),flush=True)
        (folder/'triple_quartic_path_diagnostic.json').write_text(json.dumps(records,indent=2))
