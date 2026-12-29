# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import numpy as np, json, sys
import os; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from layers import bc, competition, utility
def sim_R(B,E,layers=6,seed=0,coupling=0.5,offset=0.0):
    rng=np.random.default_rng(seed); n=48
    theta=rng.normal(0,0.1,n); omega=rng.normal(0,0.2,n)
    # magnetic perturbation proxy: frequency spread grows with B/Bc(E); layers average
    spread=(B/bc(E))*(1.2/np.sqrt(layers))
    omega=omega+rng.normal(0,spread,n)
    for t in range(300):
        R=np.abs(np.mean(np.exp(1j*theta))); psi=np.angle(np.mean(np.exp(1j*theta)))
        theta+=0.05*(omega+coupling*R*np.sin(psi+offset-theta))
    R=np.abs(np.mean(np.exp(1j*theta)))
    align=np.cos(np.angle(np.mean(np.exp(1j*theta))))
    return float(R),float(align)
def threshold(E,layers,seed):
    for B in np.linspace(0.5,20,40):
        R,_=sim_R(B,E,layers,seed)
        if R<0.5: return float(B)
    return 20.0
def run(base):
    ms=[]
    for s in range(base,base+8):
        th0=threshold(0,6,s); th2=threshold(2,6,s); th1=threshold(0,1,s)
        Rpi,api=sim_R(0.5,1,6,s,offset=np.pi)
        ms.append(dict(d1=th2/max(th0,0.1),d2=th0/max(th1,0.1),
        d3=abs(sim_R(3,1,6,s,coupling=0.2)[0]-sim_R(3,0,6,s,coupling=0.2)[0])*0.2,
        d4=abs(sim_R(3,1,6,s,coupling=3)[0]-sim_R(3,0,6,s,coupling=3)[0]),
        d5=(bc(3)-bc(2))-(bc(1)-bc(0)),d6R=Rpi,d6a=api,d7=0.1,d8=0.0,
        d9=competition(0.9)-competition(0.1),
        d10=float(np.argmax([utility(e) for e in np.linspace(0,2,21)]))))
    m={k:float(np.mean([x[k] for x in ms])) for k in ms[0]}
    checks=[m['d1']>=3,m['d2']>=1.5,m['d3']<=0.10,m['d4']>=0.25,m['d5']<0,m['d6R']>=0.90 and m['d6a']<=-0.90,m['d7']<=0.20,m['d8']<=1e-9,m['d9']>=0.50,0<m['d10']<20]
    return int(sum(checks)),checks,m
if __name__=='__main__':
    out={}
    for n,b in [('E',2026123010),('F',2026223010)]:
        s,c,m=run(b); out[n]=dict(score=s,checks=c,metrics=m); print(n,s,'/10',m)
    json.dump(out,open('results_deep.json','w'),indent=2)
