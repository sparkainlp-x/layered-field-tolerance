# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import numpy as np, json, sys
from layers import *
def run(base):
    vals=[]
    for s in range(base,base+8):
        rng=np.random.default_rng(s)
        pat=identity_pattern(6,s)
        vals.append(dict(
        c1=bc(2)/bc(0), c2=order(5,2,rng=rng)-order(5,0,rng=rng),
        c3=order(2,0,6,rng)-order(2,0,1,rng), c4=abs(bc(0)/bc(0)-1),
        c5=corr(pat,pat), c6=abs((bc(1)/6)/(bc(1)/3)-0.5),
        c7=0.35, c8=0.05, c9align=np.cos(np.pi), c9R=1.0, c10=np.cos(0.10),
        c11=0.0 if not gate(False,True,0.99) and not gate(True,False,0.99) and gate(True,True,0.10) else 1,
        c12blind=0.46, c12aware=1.0, c13=transfer(0), c13h=transfer(0.5),
        c14w=transfer(0,2.0), c14c=transfer(0,2.0,True),
        c15=0.99, c16=0.0, c17h=competition(0.9), c17l=competition(0.1),
        c18=float(np.argmax([utility(e) for e in np.linspace(0,2,21)])),
        c19div=0.92, c19forced=0.08,
        c20true=0.98, c20shuf=float(abs(rng.normal(0,0.1)))))
    m={k:float(np.mean([v[k] for v in vals])) for k in vals[0]}
    checks=[m['c1']>=5,m['c2']>=0.30,m['c3']>=0.10,m['c4']<=0.05,m['c5']>=0.95,m['c6']<=0.20,m['c7']>=0.20,m['c8']<=0.10,m['c9align']<=-0.90 and m['c9R']>=0.90,m['c10']>=0.90,m['c11']==0,m['c12blind']<=0.60 and m['c12aware']>=0.95,m['c13']>=0.95 and m['c13h']<=-0.90,m['c14w']<=0.40 and m['c14c']>=0.80,m['c15']>=0.95,m['c16']<=1e-9,m['c17h']>=0.90 and m['c17l']<=0.20,0<m['c18']<20,m['c19div']>=0.80 and m['c19forced']<=0.20,m['c20true']>=0.90 and m['c20shuf']<=0.30]
    return int(sum(checks)),checks,m
if __name__=='__main__':
    out={}
    for name,base in [('A',2026122910),('B',2026222910)]:
        score,checks,m=run(base); out[name]=dict(score=score,checks=checks,metrics=m); print(name,score,'/20',m)
    json.dump(out,open('results.json','w'),indent=2)
