"""Third-order remainder bound for an entire covariance box."""
import numpy as np
from interval_arithmetic import Interval as I


def third_order_bound(evaluator,intervals,reference,point_upper):
    anchor=[I.fraction(r) for r in reference]
    dx=[x-r for x,r in zip(intervals,anchor)]
    direction=evaluator.gradient(dx,0.,1.,True,anchor=anchor)
    if not np.isfinite(direction).all():return None
    gradient=evaluator.gradient(anchor)
    linear=I(0);third=I(0)
    for delta,g,h in zip(dx,gradient,direction):
        linear=linear+delta*I(*g[:2]);third=third+delta*I(*h[4:6])
    quadratic=I(0);hessian=[]
    for k in range(3):
        basis=[I(int(i==k)) for i in range(3)]
        derivative=evaluator.gradient(basis,0.,0.,True,anchor=anchor)
        if not np.isfinite(derivative).all():return None
        hessian.append(derivative[:,2:4].tolist())
        for i in range(3):
            product=dx[i].square() if i==k else dx[i]*dx[k]
            quadratic=quadratic+product*I(*derivative[i,2:4])
    # A certified Gershgorin test can remove an artificial positive upper
    # bound for a negative-semidefinite quadratic form at the reference.
    negative_semidefinite=True
    for i in range(3):
        row=I(*hessian[i][i])
        for k in range(3):
            if k!=i:row=row+I(*hessian[k][i]).absolute()
        if row.hi>0:negative_semidefinite=False
    if negative_semidefinite:quadratic=quadratic.clip(-np.inf,0.)
    result=I(point_upper)+linear+quadratic/2+I(0,max(0.,float(third.hi)))/6
    return {'upper_bound':float(result.hi),'linear':linear.report(),
            'quadratic':quadratic.report(),'third_derivative':third.report(),
            'point_gradient':gradient[:,:2].tolist(),'point_hessian_columns':hessian}


if __name__=='__main__':
    from fractions import Fraction as F
    from weighted_interval_cover import Cover,box_intervals
    c=Cover();box=((F(11,20),F(13,20)),(F(3,20),F(1,4)),(F(1,20),F(3,20)))
    ref=tuple((l+h)/2 for l,h in box);p=c.point(ref,0)
    print(third_order_bound(c.evaluators[0],box_intervals(box,1),ref,p['enclosure'][1]))
