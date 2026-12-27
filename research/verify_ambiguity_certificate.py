"""Independent low-dimensional checks for the robust-value lower certificate."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize_scalar
from policy_audit import PolicyAudit
from extension_ambiguity_certificate import robust_bracket

ROOT=Path(__file__).resolve().parents[1]
checks={}
# Exact categorical counterexample with all outcomes revealed.
x=np.tile([.4,0.,1.],(100,1)); p=np.stack([1-x,x],axis=2)
labels=np.r_[np.ones(52),np.zeros(48)]; y=np.column_stack([1-labels,labels]); w=np.array([.5,.1,.4])
s=PolicyAudit(p,w,y,np.ones(100,bool),np.ones(100)).source(0)
a=robust_bracket(s)
checks['census_quadratic']=bool(a['lower']<=-.0064<=a['upper']+1e-10 and a['upper']-a['lower']<1e-8)
# One hidden binary outcome: derive its feasible interval directly from the
# moment inequalities, then minimize the exact maximum of its two endpoints.
x=np.array([[.2,.7,.9],[.8,.4,.1],[.5,.9,.2]])
p=np.stack([1-x,x],axis=2); w=np.array([.4,.35,.25])
mask=np.array([True,True,False]); observed=np.array([[1.,0.],[0.,1.],[np.nan,np.nan]]); pi=np.full(3,.5)
s=PolicyAudit(p,w,observed,mask,pi).source(0); m=s.support._build_lp(s.target)
A=m['A_ub'].toarray(); b=m['b_ub']; lo,hi=0.,1.
for row,rhs in zip(A,b):
    slope=row[1]-row[0]; constant=row[0]
    if slope>1e-14:hi=min(hi,(rhs-constant)/slope)
    elif slope< -1e-14:lo=max(lo,(rhs-constant)/slope)
    else:assert constant<=rhs+1e-10
assert 0<=lo<=hi<=1
inc=x@w

def exact(t):
    altered=x[:,1:]@(w[1:]+w[0]*np.array([t,1-t]))
    def contrast(z):
        yp=np.array([0.,1.,z]); second=(altered**2-inc**2)-2*(altered-inc)*yp
        return float(second.mean())
    return max(contrast(lo),contrast(hi))
f=minimize_scalar(exact,bounds=(0,1),method='bounded',options={'xatol':1e-14})
truth=min(exact(0),exact(1),float(f.fun)); a=robust_bracket(s)
checks['one_hidden_binary_exact_minimax']=bool(a['reference_valid'] and a['lower']<=truth+1e-10 and truth<=a['upper']+1e-10 and a['upper']-a['lower']<2e-7)
checks['explicit_simplex_witness']=bool(np.max(np.abs(a['reference'].sum(axis=1)-1))<1e-12 and a['reference'].min()>=0)
checks['strict_audit_feasibility']=bool(a['reference_validation']['minimum_slack']>a['reference_validation']['margin'])
# Hidden payload values never enter the evidence construction.
changed=observed.copy(); changed[~mask]=1e6
other=robust_bracket(PolicyAudit(p,w,changed,mask,pi).source(0))
checks['hidden_payload_invariance']=bool(abs(other['lower']-a['lower'])<1e-10 and abs(other['upper']-a['upper'])<1e-10)
record={'checks':checks,'all_passed':all(checks.values()),'analytic_minimax':truth,'reported_lower':a['lower'],'reported_upper':a['upper'],'hidden_probability_interval':[lo,hi]}
out=ROOT/'results/extensions/ambiguity/verification.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2)); assert all(checks.values())
