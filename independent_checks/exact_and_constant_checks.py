import json,sys
from fractions import Fraction as F
from itertools import product,combinations
from mpmath import mp,mpf,ncdf,npdf,sqrt,exp,quad,inf,erfinv,pi,det,matrix
mp.dps=40
cert=sys.argv[1]
def rej(b):  # Simes indicator with thresholds k/80, bins 0..3 = (k/80,(k+1)/80], bin 4 = >4/80
    return int(any(sum(1 for x in b if x<k)>=k for k in range(1,len(b)+1)))
# 1. symmetric majorant g
tab={F(1,8):"123",F(1,6):"002 003 004",F(1,4):"001 011 111 133 333",F(1,3):"012 013 014 022 023 024 033 034 044",F(1,2):"000 112 113 114 233",F(1):"122 222"}
gv={}
for v,s in tab.items():
    for w in s.split(): gv[tuple(map(int,w))]=v
g=lambda b: gv.get(tuple(sorted(b)),F(0))
assert all(rej(b)<=sum(g([b[i] for i in T]) for T in combinations(range(4),3)) for b in product(range(5),repeat=4))
p=[F(1,80)]*4+[F(76,80)]
mu=sum(g(b)*p[b[0]]*p[b[1]]*p[b[2]] for b in product(range(5),repeat=3))
print("1 mu",mu,mu==F(12811,1024000),"4mu-1/20",4*mu-F(1,20))
print("  low-region margin", F(6,10000)*F(7,25)**2-(4*mu-F(1,20)), "claimed", F(3257,800000000))
# 2. middle arrays
d=json.load(open(cert+'/separated_middle_v2_config.json'));co=list(map(F,d['coefficients']))
A={};B={}
for n,(i,j,k) in enumerate(product(range(5),repeat=3)): A[i,j,k]=co[n];B[i,j,k]=co[125+n]
assert all(A[i,j,k]==A[j,i,k] and B[i,j,k]==B[i,k,j] for i,j,k in product(range(5),repeat=3))
viol=[b for b in product(range(5),repeat=4) if A[b[0],b[1],b[2]]+A[b[0],b[1],b[3]]+B[b[0],b[2],b[3]]+B[b[1],b[2],b[3]]<rej(b)]
print("2 middle bin violations",len(viol),"uA+uB",F(d['targets']['A'])+F(d['targets']['B']),"low/high",d['low'],d['high'], F(d['high'])==1-2*F(57,1000)**2)
print("  dyadic&[0,2]", all(x.denominator&(x.denominator-1)==0 and 0<=x<=2 for x in co))
mA=sum(A[b]*p[b[0]]*p[b[1]]*p[b[2]] for b in A);mB=sum(B[b]*p[b[0]]*p[b[1]]*p[b[2]] for b in B)
print("  indep means A,B",float(mA),float(mB),"targets",267/20000,233/20000)
# 3. constants
q=lambda x: sqrt(2)*erfinv(2*x-1)
c=[None]+[q(1-mpf(k)/160) for k in range(1,5)]
print("3 c_k",[float(x) for x in c[1:]],"gaps",[float(c[k]-c[k+1]) for k in (1,2,3)])
C,Bc=c[4],c[3]
print("  19/10<C<49/25",1.9<C<1.96,"52/25<B<21/10",2.08<Bc<2.1,"phi2>.053",npdf(2)>0.053)
print("  Phi(-1/2)-Phi(-3)",float(ncdf(-.5)-ncdf(-3)),"B-C-B/2048-7/60",float(Bc-C-Bc/2048-mpf(7)/60))
print("  (18/7)e^{-1568/225}",float(mpf(18)/7*exp(-mpf(1568)/225)),"<1/400; 159/1e4-1/400-1/80",159/1e4-1/400-1/80)
# 4. contraction lemma 4D
e=mpf(57)/1000;ss=sqrt(1-e**2)
J=lambda A_,B_,C_:(exp(-A_*B_/C_+A_**2/(2*C_**2))*(1-ncdf(B_-A_/C_))-(1-ncdf(B_)))/A_
gain=4*sum(npdf(c[k+1])*J(c[k+1]*e,(c[k]-c[k+1])/e,ss) for k in (1,2,3))
# direct numeric of gain integral at eta=e (exact form, not bound)
eta=e;s=sqrt(1-eta**2)
gd=4*sum(quad(lambda u:npdf(u)*(1-ncdf((c[k]-s*u)/eta)),[0,c[k+1]-.3,c[k+1]]) for k in (1,2,3))/eta
us=mpf(2283)/1000
loss=4*npdf(us)*(npdf(0)-npdf(.7))*(2*ncdf(.63)-1)**2
print("4 gain coef bound",float(gain),"<0.001658495",gain<0.001658495,"direct(eta=e)",float(gd))
print("  loss coef",float(loss),">0.0021",loss>0.0021,"strip |U|max",float(c[2]+e*.7/ss),"<u*",c[2]+e*.7/ss<us)
print("  both<c1",float(c[2]+2*e*.7),"Zj bound",float(us/2+sqrt(3)/2*sqrt(.49+.63**2)),"<c4",us/2+sqrt(3)/2*sqrt(.49+.63**2)<c[4])
print("  opp-sign 2Phibar(c4/e)/e",float(2*(1-ncdf(c[4]/e))/e))
print("  (17/1e4)(57/1e3) < 1e-4:",F(17,10000)*F(57,1000)<F(1,10000))
# 5. weighted near-pair lemma
us2=mpf(1127)/500;eta=mpf(1)/100;s=sqrt(1-eta**2)
print("5 c2+eta*1.15/s",float(c[2]+eta*1.15/s),"<u*",c[2]+eta*1.15/s<us2,"c_k-c_{k+1} min > 3/25",min(c[k]-c[k+1] for k in (1,2,3))>mpf(3)/25)
wb=mpf(7)/50*us2+sqrt(1-mpf(7/50)**2)*sqrt(mpf(23/20)**2+mpf(59/50)**2)
print("  W bound at q=7/50",float(wb),"<c4",wb<c[4])
l2=4*npdf(us2)*(npdf(0)-npdf(1.15))*(2*ncdf(mpf(59)/50)-1)
print("  loss2",float(l2),"> .0185044297",l2>mpf('0.0185044297'),"vs sqrt2/80",float(sqrt(2)/80))
cr=sqrt(1-mpf(1)/10**4)*mpf(4999)/5000-sqrt(1-(mpf(4999)/5000)**2)/100
print("  corr bound",float(cr),">2047/2048",cr>mpf(2047)/2048,"; sqrt(7e-5)/80",float(sqrt(7e-5)/80))
# two-rep deficit D_u(q) by quadrature, min over q grid
def Dq(u,qq):
    a=mpf(u)/80;b=mpf(4-u)/80;cc=lambda pp:q(1-pp/2)
    f=lambda pp:(1-ncdf((c[4]-qq*cc(pp))/sqrt(1-qq**2)))+(1-ncdf((c[4]+qq*cc(pp))/sqrt(1-qq**2)))
    return quad(lambda pp:f(pp)-f(pp+b),[0,a/1000,a/10,a])
mp.dps=20
grid=[mpf(7)/50+ (mpf(4999)/5000-mpf(7)/50)*i/60 for i in range(61)]+[mpf('0.999'),mpf('0.9995'),mpf(4999)/5000]
mins={u:min((Dq(u,x),float(x)) for x in grid) for u in (1,2)}
print("  min D_u(q) on grid (needs >=1.01e-4):",{u:(float(v[0]),v[1]) for u,v in mins.items()})
# 6. strongest-pair algebra
t=F(57,1000)**2; print("6 t(1-t-t^2)>=0",t*(1-t-t*t)>=0)
# 7. Hermite table arithmetic
for a_,b_,c_,need in [(.00228709748,.00010581747,.00077282390,1e-3),(.00228318202,.00035427220,.00087838859,1e-3),(.00104711157,.00039594959,.00010104507,3e-4)]:
    print("7 hermite margin",a_-b_-c_,">",need,a_-b_-c_>need)
# 8. M3/M4 likelihood formulas vs sign average of det(I-ASAS)^{-1/2}
mp.dps=30
def Mavg(dd,r):
    tot=0
    for sg in product([1,-1],repeat=dd):
        A_=matrix(dd,dd);
        for i in range(dd):
            for j in range(dd):
                if i!=j:A_[i,j]=r*sg[i]*sg[j]*r  # (A S A S)_{ij} handled below
        # compute directly
        Am=matrix([[0 if i==j else r for j in range(dd)] for i in range(dd)])
        S=matrix([[sg[i] if i==j else 0 for j in range(dd)] for i in range(dd)])
        tot+=det(mp.eye(dd)-Am*S*Am*S)**-0.5
    return tot/2**dd
r=mpf('0.2')
M3=1/(4*sqrt((1-3*r**2)**2-4*r**6))+3/(4*sqrt((1+r**2)**2-4*r**6))
M4=1/(8*sqrt((1-9*r**2)*(1-r**2)**3))+1/(2*(1-r**2)*sqrt(1+2*r**2+9*r**4))+3/(8*(1-r**2)*(1+3*r**2))
print("8 M3",float(M3),float(Mavg(3,r)),"M4",float(M4),float(Mavg(4,r)))
# 9. residual norms for h, h211
t=F(1,80)
def norms(w):
    dd=len(w);
    # bins per coordinate: P in multiples of t; use bins of width t up to 4t then rest
    nb=5;pr=[t]*4+[1-4*t]
    lo=[k*t for k in range(5)];hi=[(k+1)*t for k in range(4)]+[F(1)]
    def rejw(b):  # weighted Simes: each coord i has w_i copies of P_i; p in bin b means P in (lo,hi]
        vals=[];
        for i,bi in enumerate(b): vals+= [bi]*w[i]
        return int(any(sum(1 for x in vals if x<k)>=k for k in range(1,5)))
    I=lambda i,b: int(b[i]<w[i])
    K=lambda i,j,b: int(w[i]<=b[i]<w[i]+w[j] and w[j]<=b[j]<w[i]+w[j])-int(b[i]<w[i] and b[j]<w[j])
    EV=0;EV2=0;Kn=0
    for b in product(range(5),repeat=dd):
        pb=1
        for x in b: pb*=pr[x]
        V=rejw(b)-sum(I(i,b) for i in range(dd))-sum(K(i,j,b) for i,j in combinations(range(dd),2))
        EV+=pb*V;EV2+=pb*V*V
    Kn=max(sum(pr[b0]*pr[b1]*K(0,1,(b0,b1)+(0,)*(dd-2)) **2 for b0 in range(5) for b1 in range(5)) for _ in [0])
    return EV,EV2
print("9 h: E V, E V^2",norms([1,1,1,1]),"claimed 3/32000 ; h211:",norms([2,1,1]),"claimed 3/64000")
