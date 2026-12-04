"""One-factor expectation bounds for nonnegative three-bin functions.

For positive correlations satisfying r_ij*r_ik <= r_jk, represent each
coordinate as lambda_i U + sqrt(1-lambda_i²) E_i. Conditional coordinates
are independent. Riemann interval bounds are rigorous, including zero
idiosyncratic variances. The positive tensor contraction is inflated by
2^-20, exceeding the standard roundoff bound for <1e8 basic operations.
"""
from fractions import Fraction as F
from itertools import product
import time
import numpy as np
from interval_arithmetic import Interval as I
from weighted_interval_path import CUT

def enclose(values,edges,tables,target,max_n=16384):
    a,b,c=edges
    if min(a,b,c)<=0 or a*b>c or a*c>b or b*c>a:return None
    squares=[a*b/c,a*c/b,b*c/a]
    assert all(0<x<=1 for x in squares)
    rational=np.asarray(values,dtype=object)
    assert rational.shape==(5,5,5) and all(x>=0 for x in rational.ravel())
    # All submitted arrays are dyadic with small enough numerators to be
    # represented exactly in binary64; enforce this instead of assuming it.
    co=np.array(rational,dtype=float)
    assert all(F(float(y))==x for x,y in zip(rational.ravel(),co.ravel()))
    assert co.max()<=2
    load=[I.fraction(x).clip(0,1).sqrt() for x in squares]
    sd=[I.fraction(1-x).clip(0,1).sqrt() for x in squares]
    gamma=I.fraction(F(1,2**20));start=time.time();n=32
    # Mills' bound for the symmetric tail outside [-8,8].
    tail=2*tables.k*tables.exp_minus(I(32))/8*I(float(co.max()))
    result=None
    while n<=max_n:
        width=F(8,n);left=np.arange(n,dtype=float)*float(width);right=left+float(width)
        u=I(left,right);prob=[];derivative1=[];derivative2=[]
        smooth=all(float(sigma.lo)>=1e-8 for sigma in sd)
        for lam,sigma in zip(load,sd):
            mu=lam*u
            z=[((mu-cut).divide_nonnegative(sigma),(-cut-mu).divide_nonnegative(sigma)) for cut in CUT]
            tails=[tables.cdf(x)+tables.cdf(y) for x,y in z]
            bins=[tails[0]]+[tails[k]-tails[k-1] for k in range(1,4)]+[1-tails[3]]
            prob.append([x.clip(0,1) for x in bins])
            if smooth:
                d1=[];d2=[];ratio=lam/sigma
                for x,y in z:
                    px=tables.k*tables.exp_minus((x.square()/2).clip(0,np.inf))
                    py=tables.k*tables.exp_minus((y.square()/2).clip(0,np.inf))
                    d1.append(ratio*(px-py));d2.append(-ratio.square()*(x*px+y*py))
                for derivatives,output in [(d1,derivative1),(d2,derivative2)]:
                    bins=[derivatives[0]]+[derivatives[k]-derivatives[k-1] for k in range(1,4)]+[-derivatives[3]]
                    output.append(np.array([x.absolute().hi for x in bins]))
        upper=[np.array([x.hi for x in rows]) for rows in prob]
        lower=[np.array([x.lo for x in rows]) for rows in prob]
        mass=2*tables.k*tables.exp_minus((u.square()/2).clip(0,np.inf))*I.fraction(width)
        # Positive summands only. Each node has at most 125 three-factor
        # products plus their sum; even counting generously gives <1e8
        # operations for n<=65536, so gamma dominates k*u/(1-k*u).
        assert n<=65536 and (10000 if smooth and n<=4096 else 1000)*n<10**8
        hi=float(np.sum(np.einsum('ijk,in,jn,kn->n',co,*upper,optimize=False)*mass.hi))
        lo=float(np.sum(np.einsum('ijk,in,jn,kn->n',co,*lower,optimize=False)*mass.lo))
        high=I(hi)/(1-gamma)+tail+I(1e-200)
        low=I(lo)/(1+gamma)-I(1e-200)
        method='positive_one_factor_Riemann'
        if smooth and n<=4096:
            assert all(np.isfinite(x).all() and np.max(x)<=1e30 for x in derivative1+derivative2)
            # Absolute second derivative bound for 2*phi(u)*E[g|U=u].
            # All tensors below have nonnegative arguments. The same
            # roundoff factor bounds their complete positive arithmetic.
            tensor=lambda args:np.einsum('ijk,in,jn,kn->n',co,*args,optimize=False)
            g0=tensor(upper);g1=np.zeros(n);g2=np.zeros(n)
            for k in range(3):
                args=upper.copy();args[k]=derivative1[k];g1+=tensor(args)
                args=upper.copy();args[k]=derivative2[k];g2+=tensor(args)
                for j in range(k):
                    args=upper.copy();args[k]=derivative1[k];args[j]=derivative1[j];g2+=2*tensor(args)
            phi=tables.k*tables.exp_minus((u.square()/2).clip(0,np.inf))
            second=2*phi.hi*((u.square()-1).absolute().hi*g0+2*u.hi*g1+g2)
            remainder=I(float(np.sum(second)))*I.fraction(width**3/24)/(1-gamma)+I(1e-200)
            mid=I((left+right)/2);pm=[]
            for lam,sigma in zip(load,sd):
                mu=lam*mid
                tails=[tables.cdf((mu-cut)/sigma)+tables.cdf((-cut-mu)/sigma) for cut in CUT]
                pm.append([x.clip(0,1) for x in [tails[0]]+[tails[k]-tails[k-1] for k in range(1,4)]+[1-tails[3]]])
            um=[np.array([x.hi for x in rows]) for rows in pm];lm=[np.array([x.lo for x in rows]) for rows in pm]
            massmid=2*tables.k*tables.exp_minus((mid.square()/2).clip(0,np.inf))*I.fraction(width)
            midhi=I(float(np.sum(tensor(um)*massmid.hi)))/(1-gamma)+remainder+tail+I(1e-200)
            midlo=I(float(np.sum(tensor(lm)*massmid.lo)))/(1+gamma)-remainder-I(1e-200)
            if midhi.hi<high.hi:high=midhi;method='positive_one_factor_midpoint'
            if midlo.lo>low.lo:low=midlo
        result={'expectation_enclosure':[max(0.,float(low.lo)),float(high.hi)],
                'path':{'method':method,'segments':n,
                        'loading_squares':list(map(str,squares)),'roundoff_inflation':'1/1048576',
                        'elapsed_seconds':time.time()-start}}
        if F(float(high.hi))<=target:return result
        n*=2
    return result

if __name__=='__main__':
    import json
    from pathlib import Path
    from separated_majorant_cover import Cover
    cfg=json.loads(Path(__file__).with_name('separated_middle_v2_config.json').read_bytes());model=Cover(cfg)
    rows=[json.loads(x) for x in Path(__file__).with_name('separated_middle_v2_log.jsonl').read_text().splitlines()]
    tested=[]
    for row in reversed(rows):
        if row['result']['kind']!='interval' or row['node']['sign']<0:continue
        key=row['node']['key'];old=row['result'];edges=tuple(map(F,old['reference']))
        # Reconstruct the exact array without requiring a cover-code change.
        from separated_triple_bounds import coefficients
        raw=np.array(list(map(F,cfg['coefficients'])),dtype=object).reshape(2,5,5,5)
        if key=='A':arr=raw[0]
        else:
            from weighted_interval_cover import WEIGHTS
            distinguished=WEIGHTS[int(key[1])].index(2);other=[j for j in range(3) if j!=distinguished]
            arr=np.empty((5,5,5),dtype=object)
            for bins in product(range(5),repeat=3):arr[bins]=raw[1][bins[distinguished],bins[other[0]],bins[other[1]]]
        result=enclose(arr,edges,model.tables,F(cfg['targets'][key[0]])-F(old['risk']))
        if result is None:continue
        assert max(result['expectation_enclosure'][0],old['point']['expectation_enclosure'][0])<=min(result['expectation_enclosure'][1],old['point']['expectation_enclosure'][1])
        record={'key':key,'edges':list(map(str,edges)),'old_point':old['point']['expectation_enclosure'],'new':result}
        tested.append(record);print(json.dumps(record),flush=True)
        if len(tested)>=5:break
    Path(__file__).with_name('triple_factor_enclosure_diagnostic.json').write_text(json.dumps(tested,indent=2))
