"""Independent algebra/bin checks; imports no original proof modules."""
from fractions import Fraction as F
from itertools import product, combinations
from math import prod
from pathlib import Path
import json
import sympy as s

root=Path(__file__).resolve().parent
p=[F(1,80)]*4+[F(19,20)]
table={}
for value, labels in [(F(1,8),'123'),(F(1,6),'002 003 004'),(F(1,4),'001 011 111 133 333'),(F(1,3),'012 013 014 022 023 024 033 034 044'),(F(1,2),'000 112 113 114 233'),(F(1),'122 222')]:
    for label in labels.split():table[tuple(map(int,label))]=value
g=lambda b:table.get(tuple(sorted(b)),F(0))
reject=lambda b,w:any(sum(w[i] for i in range(len(b)) if b[i]<k)>=k for k in range(1,5))
for b in product(range(5),repeat=4):
    assert sum(g(b[:i]+b[i+1:]) for i in range(4))>=reject(b,(1,1,1,1))
bins=list(product(range(5),repeat=3))
mean=sum(g(b)*prod(p[x] for x in b) for b in bins)
assert mean==F(12811,1024000)
singles={(i,k):sum(g(b)*prod(p[b[j]] for j in range(3) if j!=i) for b in bins if b[i]==k) for i in range(3) for k in range(5)}
pairs={(i,j,k,l):sum(g(b)*p[b[3-i-j]] for b in bins if b[i]==k and b[j]==l) for i,j in combinations(range(3),2) for k,l in product(range(5),repeat=2)}
vnorm=sum((g(b)-sum(pairs[i,j,b[i],b[j]] for i,j in combinations(range(3),2))+sum(singles[i,b[i]] for i in range(3))-mean)**2*prod(p[x] for x in b) for b in bins)
knorm=max(sum((pairs[i,j,k,l]-singles[i,k]-singles[j,l]+mean)**2*p[k]*p[l] for k,l in product(range(5),repeat=2)) for i,j in combinations(range(3),2))
assert vnorm==F(16784879,1048576000000)
assert knorm==F(222923963,3145728000000)
for weights,target in [((1,1,1,1),F(3,32000)),((2,1,1),F(3,64000))]:
    mean_v=F(0);norm_v=F(0);mass=F(0)
    for b in product(range(5),repeat=len(weights)):
        pair=sum(int(weights[i]<=b[i]<weights[i]+weights[j] and weights[j]<=b[j]<weights[i]+weights[j])-int(b[i]<weights[i] and b[j]<weights[j]) for i,j in combinations(range(len(weights)),2))
        v=int(reject(b,weights))-sum(b[i]<weights[i] for i in range(len(weights)))-pair
        prob=prod(p[x] for x in b)
        mean_v+=v*prob;norm_v+=v*v*prob;mass+=int(reject(b,weights))*prob
    assert mean_v==0 and norm_v==target and mass==F(1,20)

# Verify each sign-averaged determinant type directly, rather than using
# the original recurrence or closed form.
r=s.symbols('r')
determinants={}
for d in (3,4):
    A=r*(s.ones(d)-s.eye(d));counts={}
    for signs in product((-1,1),repeat=d):
        S=s.diag(*signs)
        polynomial=s.Poly((s.eye(d)-A*S*A*S).det(),r)
        key=str(s.factor(polynomial.as_expr()))
        counts[key]=counts.get(key,0)+1
    determinants[d]=counts
expected3=[((1-3*r*r)**2-4*r**6,2),((1+r*r)**2-4*r**6,6)]
for poly,count in expected3:assert determinants[3][str(s.factor(poly))]==count
# The factored forms equal the two stated M3 radicands.
assert s.expand((1-3*r*r)**2-4*r**6)==s.expand(-(r-1)**2*(r+1)**2*(2*r-1)*(2*r+1))
assert s.expand((1+r*r)**2-4*r**6)==s.expand(-(r-1)*(r+1)*(4*r**4+3*r**2+1))
assert sorted(determinants[4].values())==[2,6,8]
expected4=[((1-9*r*r)*(1-r*r)**3,2),((1-r*r)**2*(1+2*r*r+9*r**4),8),((1-r*r)**2*(1+3*r*r)**2,6)]
for poly,count in expected4:assert determinants[4][str(s.factor(poly))]==count

cfg=json.loads((root/'separated_middle_v2_config.json').read_text())
co=list(map(F,cfg['coefficients']))
a=lambda i,j,k:co[25*i+5*j+k]
b=lambda i,j,k:co[125+25*i+5*j+k]
assert len(co)==250
for i,j,k in product(range(5),repeat=3):assert a(i,j,k)==a(j,i,k) and b(i,j,k)==b(i,k,j)
for i,j,k,l in product(range(5),repeat=4):assert a(i,j,k)+a(i,j,l)+b(i,k,l)+b(j,k,l)>=reject((i,j,k,l),(1,1,1,1))
print(json.dumps({'independent_bin_checks_passed':True,'independent_determinant_checks_passed':True,'determinant_types':determinants,'g_mean':str(mean),'g_V_norm_squared':str(vnorm),'g_K_norm_squared':str(knorm)},indent=2))
