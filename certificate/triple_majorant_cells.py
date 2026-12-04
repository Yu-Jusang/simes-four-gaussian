"""Whole six-correlation cell bounds from exact three-marginal majorants."""
from fractions import Fraction as F
from pathlib import Path
import json,time
import numpy as np
from interval_arithmetic import Interval as I
from triple_majorant_intervals import TripleMajorant,EDGE_MAP
from covariance_path import EDGES


class MajorantCell:
    def __init__(self,model,anchor):
        self.model=model;self.reference=tuple(F(x) for x in anchor)
        self.anchor=[I.fraction(x) for x in self.reference]
        self.gradient=model.gradient(self.anchor)
        assert self.gradient is not None
        self.gradient=[row[0] for row in self.gradient]
        hessian=[[I(0) for j in range(6)] for i in range(6)];available=True
        components=getattr(model,'components',list(zip(model.evaluators,EDGE_MAP)))
        denominator=getattr(model,'gradient_denominator',model.denominator)
        for evaluator,mapping in components:
            local=[self.anchor[e] for e in mapping]
            for j,global_j in enumerate(mapping):
                direction=[I(int(i==j)) for i in range(3)]
                values=evaluator.gradient(direction,0.,0.,True,anchor=local)
                if not np.isfinite(values).all():available=False;break
                for i,global_i in enumerate(mapping):hessian[global_i][global_j]=hessian[global_i][global_j]+I(*values[i,2:4])/denominator
            if not available:break
        self.hessian=None
        if available:
            for i in range(6):
                for j in range(i+1,6):
                    x=hessian[i][j];y=hessian[j][i]
                    common=I(max(float(x.lo),float(y.lo)),min(float(x.hi),float(y.hi)))
                    hessian[i][j]=hessian[j][i]=common
            self.hessian=hessian
    def risk(self,box):
        assert all(F(float(x.lo))<=r<=F(float(x.hi)) for x,r in zip(box,self.reference))
        offsets=[x-a for x,a in zip(box,self.anchor)]
        gradient=self.model.gradient(box);assert gradient is not None
        first=sum((x*row[0] for x,row in zip(offsets,gradient)),I(0));best=float(first.hi);method='first_derivative'
        result={'first_derivative_risk':first.report()}
        if self.hessian is not None:
            directional=self.model.gradient(offsets,0.,1.,True,anchor=self.anchor)
            if directional is not None:
                linear=sum((dx*g for dx,g in zip(offsets,self.gradient)),I(0))
                quadratic=I(0)
                for i in range(6):
                    for j in range(i,6):
                        term=offsets[i].square()/2 if i==j else offsets[i]*offsets[j]
                        quadratic=quadratic+self.hessian[i][j]*term
                third=sum((dx*row[2] for dx,row in zip(offsets,directional)),I(0))
                taylor=linear+quadratic+I(0,max(0.,float(third.hi)))/6
                result.update({'linear':linear.report(),'quadratic':quadratic.report(),
                               'third_derivative':third.report(),'taylor_risk':taylor.report()})
                if taylor.hi<best:best=float(taylor.hi);method='second_order_with_third_remainder'
        return {'risk_upper':best,'method':method,**result}
    def certify(self,box,max_segments=128):
        risk=self.risk(box)
        point=self.model.point(self.reference,desired_risk=F(risk['risk_upper'])+F(1,10**12),max_segments=max_segments)
        upper=I(point['majorant_expectation_enclosure'][1])+I(risk['risk_upper'])
        return {'scope':'Whole box intersected with the PSD correlation cone; not a global cover',
                'box':[x.report() for x in box],'reference':[str(x) for x in self.reference],
                'majorant_sha256':self.model.digest,'probability_upper':float(upper.hi),
                'certified':F(float(upper.hi))<F(1,20),'risk':risk,'reference_bound':point}


if __name__=='__main__':
    root=Path(__file__).parent;source=json.loads((root/'triple_marginal_lp_diagnostics.json').read_text());records=[];started=time.time()
    for row in source['records'][1:6]:
        anchor=[F(str(row['matrix'][i][j])) for i,j in EDGES]
        model=TripleMajorant(row['dual']['coefficients']);cell=MajorantCell(model,anchor)
        for radius in [F(1,20),F(1,40),F(1,100)]:
            box=[I(float(I.fraction(x-radius).lo),float(I.fraction(x+radius).hi)) for x in anchor]
            risk=cell.risk(box)
            if row['dual']['empirical_dual_upper']+risk['risk_upper']>=.05-5e-5:
                out={'scope':'Unresolved; empirical estimate used only to skip an expensive attempt','risk':risk,'certified':False}
            else:out=cell.certify(box)
            record={'name':row['name'],'radius':str(radius),'result':out};records.append(record)
            print(json.dumps({'name':row['name'],'radius':str(radius),'risk':risk['risk_upper'],
                              'probability_upper':out.get('probability_upper'),'certified':out['certified']}),flush=True)
            (root/'triple_majorant_cell_diagnostics.json').write_text(json.dumps(
                {'scope':'Selected whole-cell bounds, not an exhaustive cover','records':records,'elapsed':time.time()-started},indent=2))
