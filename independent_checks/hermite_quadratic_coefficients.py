from mpmath import mp,mpf,npdf,sqrt,erfinv
from itertools import product,combinations
from fractions import Fraction as F
mp.dps=30
c=[None]+[sqrt(2)*erfinv(1-mpf(k)/80) for k in range(1,5)]
# per-bin moments of He2 : bin k (0..3) = c_{k+1}<|z|<=c_k (c_0=inf), bin4 |z|<=c4
def T(x): return 0 if x is None else 2*npdf(x)*x   # int_{|z|>x} He2 phi = 2 phi(x) He1(x)
m=[T(c[1])]+[T(c[k+1])-T(c[k]) for k in (1,2,3)]+[-T(c[4])]
def rej(vals): return int(any(sum(1 for x in vals if x<k)>=k for k in range(1,5)))
pr=[mpf(1)/80]*4+[mpf(76)/80]
def c2(w,f=None):
    d=len(w);out=[]
    for i,j in combinations(range(d),2):
        s=0
        for b in product(range(5),repeat=d):
            vals=sum(([b[k]]*w[k] for k in range(d)),[])
            v=rej(vals) if f is None else f(b)
            wt=1
            for k in range(d): wt*= m[b[k]] if k in (i,j) else pr[b[k]]
            s+=v*wt
        out.append(s/2)
    return out
print("h",[float(x) for x in c2([1,1,1,1])])
print("h211",[float(x) for x in c2([2,1,1])])
tab={F(1,8):"123",F(1,6):"002 003 004",F(1,4):"001 011 111 133 333",F(1,3):"012 013 014 022 023 024 033 034 044",F(1,2):"000 112 113 114 233",F(1):"122 222"}
gv={tuple(map(int,w)):v for v,s in tab.items() for w in s.split()}
print("g",[float(x) for x in c2([1,1,1],lambda b: gv.get(tuple(sorted(b)),0))])
