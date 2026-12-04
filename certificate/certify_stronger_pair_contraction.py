"""Scalar certificate for a stronger pair-contraction lemma.

For eta<=57/1000 and |Corr(U,Z3)|,|Corr(U,Z4)|<=1/2,
F(original)<=F(contracted)-eta/2500. This does not itself settle m4.
The gain estimate is unconditional and is also usable with a weighted gap.
"""
from fractions import Fraction as F
from math import factorial
from pathlib import Path
import json
from interval_arithmetic import Interval as I,Tables
from weighted_interval_path import CUT


def certificate():
    t=Tables();eta=I.fraction(F(57,1000));s=(1-eta.square()).sqrt()
    gain=I(0);parts=[]
    for k in range(3):
        next_cut=CUT[k+1];A=next_cut*eta;B=(CUT[k]-next_cut)/eta;C=s
        exponent=A*B/C-A.square()/(2*C.square())
        assert exponent.lo>0
        integral=(t.exp_minus(exponent)*(1-t.cdf(B-A/C))-(1-t.cdf(B)))/A
        phi=t.k*t.exp_minus(next_cut.square()/2)
        term=4*phi*integral;gain=gain+term;parts.append(term.report())
    # Opposite-sign split coordinates require eta*|V|>=c4.
    # Mills and exp(x)>=x^20/20! suffice; no tiny library exponential.
    assert (CUT[3].square()/(2*eta.square())).lo>500
    opposite=I.fraction(F(factorial(20),500**20))*2*t.k/CUT[3]
    gain=gain+opposite
    assert F(float(gain.hi))<F(17,10000)
    vmax=I.fraction(F(7,10));h=I.fraction(F(63,100));umax=I.fraction(F(2283,1000))
    assert (CUT[1]+eta*vmax/s).hi<umax.lo
    assert (s*CUT[1]-eta*vmax).lo>0
    assert (s*CUT[1]+2*eta*vmax).hi<CUT[0].lo
    # Uniform residual rectangle, exploiting a^2+b^2+sigma^2=1.
    outside=umax/2+I.fraction(F(3,4)).sqrt()*(vmax.square()+h.square()).sqrt()
    assert outside.hi<CUT[3].lo
    phi_u=t.k*t.exp_minus(umax.square()/2)
    integrated_v=t.k*(1-t.exp_minus(vmax.square()/2))
    central=2*t.cdf(h)-1
    loss=4*phi_u*integrated_v*central.square()
    assert F(float(loss.lo))>F(21,10000)
    assert F(float((loss-gain).lo))>F(1,2500)
    # Largest original edge a<=.9999 controls the contracted maximum.
    top=F(9999,10000);contracted_cap=F(99993,100000)
    assert top*top/((1+top)/2)<contracted_cap**2
    assert F(57,1000)*F(17,10000)<F(1,10000)
    return {'scope':'Analytic pair contraction and unconditional gain only; no full m4 claim',
            'eta_max':'57/1000','pair_correlation_min':str(1-2*F(57,1000)**2),
            'gain_coefficient_upper':'17/10000','gain_coefficient_enclosure':gain.report(),
            'gain_components':parts,'opposite_sign_gain_coefficient':opposite.report(),
            'loss_coefficient_lower':'21/10000','loss_coefficient_enclosure':loss.report(),
            'contraction_deficit_coefficient':'1/2500','contracted_cap_when_a_le_9999_10000':'99993/100000',
            'all_assertions_passed':True}


if __name__=='__main__':
    result=certificate();Path(__file__).with_name('stronger_pair_contraction_certificate.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
