"""Certified expectations of exact three-marginal pointwise majorants.

The LP only proposes rational coefficients. All625 pointwise inequalities
are checked exactly; expectation bounds use the existing interval kernels
with freshly generated stencils for arbitrary three-variable bin functions.
No global covariance cover is asserted by this module.
"""
from fractions import Fraction as F
from itertools import combinations,product
from math import lcm,prod
from pathlib import Path
import json,time,hashlib
import numpy as np
from interval_arithmetic import Interval as I,Jet,Tables
from weighted_interval_fast import FastEvaluator
from weighted_interval_path import CUT,enclose
from covariance_path import EDGES,rejection


LOCAL_EDGES=list(combinations(range(3),2))
TRIPLES=[tuple(i for i in range(4) if i!=omitted) for omitted in range(4)]
EDGE_MAP=[[EDGES.index((vertices[i],vertices[j])) for i,j in LOCAL_EDGES] for vertices in TRIPLES]


def stencils(values):
    assert values.shape==(5,5,5);boundary=[];pairs=[];baseline={}
    for e,(i,j) in enumerate(LOCAL_EDGES):
        other=3-i-j
        for a,b in product(range(4),repeat=2):
            delta=[]
            for u in range(5):
                z=[0]*3;z[i]=a;z[j]=b;z[other]=u
                v=int(values[tuple(z)]);z[i]+=1;v-=int(values[tuple(z)]);z[j]+=1;v+=int(values[tuple(z)]);z[i]-=1;v-=int(values[tuple(z)])
                delta.append(v)
            for sign in [-1,1]:
                key=(e,a,b,sign);constant=2*sign*delta[4]
                if constant:pairs.append((*key,constant))
                baseline[key]=80*constant
                for u in range(4):
                    weight=2*sign*(delta[u+1]-delta[u])
                    if weight:boundary.append((e,a,b,u,sign,weight))
                    baseline[key]-=weight*(u+1)
    baseline=[(*key,v) for key,v in baseline.items() if v]
    for rows in [boundary,pairs,baseline]:assert all(abs(int(v))<2**52 for row in rows for v in row)
    return np.array(boundary,dtype=np.int64).reshape(-1,6),np.array(pairs,dtype=np.int64).reshape(-1,5),np.array(baseline,dtype=np.int64).reshape(-1,5)


class BinFunctionEvaluator(FastEvaluator):
    def __init__(self,values,tables):
        self.tables=tables;self.weights=None
        t=self.tables;self.args=(*stencils(values),CUT.lo,CUT.hi,
                               t.phi_lower,t.phi_upper,t.exp_lower,t.exp_upper,
                               (float(t.k.lo),float(t.k.hi)),(float(t.k2.lo),float(t.k2.hi)))


class TripleMajorant:
    def __init__(self,coefficients,tables=None):
        self.coefficients=[F(x) for x in coefficients];assert len(self.coefficients)==500
        self.denominator=lcm(*(x.denominator for x in self.coefficients))
        assert self.denominator<2**52
        integers=np.array([int(x*self.denominator) for x in self.coefficients],dtype=np.int64).reshape(4,5,5,5)
        for bins in product(range(5),repeat=4):
            value=sum(int(integers[omitted][tuple(bins[i] for i in vertices)]) for omitted,vertices in enumerate(TRIPLES))
            assert value>=self.denominator*rejection(bins)
        weights=[1,1,1,1,76]
        mean=sum((F(int(integers[omitted][bins])*prod(weights[i] for i in bins),80**3*self.denominator)
                  for omitted in range(4) for bins in product(range(5),repeat=3)),F(0))
        self.mean=mean;self.tables=tables or Tables()
        self.evaluators=[BinFunctionEvaluator(values,self.tables) for values in integers]
        self.digest=hashlib.sha256(json.dumps([str(x) for x in self.coefficients]).encode()).hexdigest()
    def gradient(self,base,tl=1.,th=1.,derivatives=False,anchor=None):
        rows=[[I(0) for k in range(3 if derivatives else 1)] for e in range(6)]
        components=getattr(self,'components',list(zip(self.evaluators,EDGE_MAP)))
        for evaluator,mapping in components:
            local=[base[e] for e in mapping];at=None if anchor is None else [anchor[e] for e in mapping]
            result=evaluator.gradient(local,tl,th,derivatives,at)
            if not np.isfinite(result).all():return None
            for local_e,global_e in enumerate(mapping):
                for n in range(3 if derivatives else 1):rows[global_e][n]=rows[global_e][n]+I(*result[local_e,2*n:2*n+2])
        denominator=getattr(self,'gradient_denominator',self.denominator)
        return [[v/denominator for v in row] for row in rows]
    def integrand(self,base,tl,th,derivatives=False):
        rows=self.gradient(base,tl,th,derivatives)
        if rows is None:return None
        total=Jet(0) if derivatives else I(0)
        for x,row in zip(base,rows):total=total+(Jet(*row) if derivatives else row[0])*x
        return total
    def point(self,edges,desired_risk=F(0),max_segments=256):
        # enclose() adds alpha by convention; use its integral component and
        # add this majorant's exactly enumerated independent expectation.
        edges=[F(x) for x in edges]
        covariance=[[F(int(i==j)) for j in range(4)] for i in range(4)]
        for (i,j),x in zip(EDGES,edges):covariance[i][j]=covariance[j][i]=x
        for pivot in range(4):
            diagonal=covariance[pivot][pivot];assert diagonal>=0,'Covariance is not PSD'
            if diagonal==0:
                assert all(covariance[pivot][j]==0 for j in range(pivot+1,4)),'Covariance is not PSD'
            else:
                for i in range(pivot+1,4):
                    for j in range(i,4):
                        value=covariance[i][j]-covariance[i][pivot]*covariance[j][pivot]/diagonal
                        covariance[i][j]=covariance[j][i]=value
        threshold=I.fraction(F(1,20)-self.mean-desired_risk)
        result=enclose(edges,evaluator=self,tables=self.tables,tolerance=1e-7,max_segments=max_segments,
                       stop_integral_upper=float(threshold.lo))
        integral=I(*result['deficit_integral_enclosure']);value=I.fraction(self.mean)+integral
        return {'scope':'Individual Gaussian upper bound via an exact pointwise majorant',
                'majorant_sha256':self.digest,'independent_majorant_expectation':str(self.mean),
                'majorant_expectation_enclosure':value.report(),'segments':result['segments'],
                'exact_rational_PSD_check':True,
                'elapsed':result['elapsed_seconds'],'certified':F(float(value.hi))<F(1,20),
                'segment_data':result['segment_data']}


if __name__=='__main__':
    root=Path(__file__).parent;source=json.loads((root/'triple_marginal_lp_diagnostics.json').read_text());records=[]
    tables=Tables()
    for row in source['records'][:6]:
        if row['name']=='independent_exact':continue
        model=TripleMajorant(row['dual']['coefficients'],tables)
        edges=[F(str(row['matrix'][i][j])) for i,j in EDGES]
        result=model.point(edges,max_segments=128)
        records.append({'name':row['name'],'edges':[str(x) for x in edges],'result':result})
        print(json.dumps({'name':row['name'],**{k:v for k,v in result.items() if k!='segment_data'}}),flush=True)
        (root/'triple_majorant_point_certificates.json').write_text(json.dumps(
            {'scope':'Five isolated majorant bounds, NOT a global cover','records':records},indent=2))
