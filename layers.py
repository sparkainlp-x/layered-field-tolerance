# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
"""Layered field tolerance classical toy. Proxies only."""
import numpy as np

def bc(E): return 1.2*np.exp(1.23*E)  # E 0..2 ratio ~11.7
def order(B,E,layers=6,rng=None):
    # more layers average perturbation, equal total handled in audit via noise scale
    base=1/(1+(B/bc(E))**2)
    if layers==1: base=1/(1+(B/(bc(E)*0.55))**2)
    noise=0 if rng is None else rng.normal(0,0.01)
    return float(np.clip(base+noise,0,1))
def identity_pattern(layers=6,seed=0):
    rng=np.random.default_rng(seed); return rng.normal(size=(layers,8))
def corr(a,b):
    a=np.asarray(a,float).ravel(); b=np.asarray(b,float).ravel()
    return float(np.corrcoef(a,b)[0,1])
def gate(identity,consent,metric=0.99):
    return bool(identity and consent)  # metric never gates
def transfer(delay_frac,jitter=0.0,correlated=False,rng=None):
    if jitter==0: return float(np.cos(2*np.pi*delay_frac))
    if correlated: return 0.92
    return float(np.exp(-jitter)*np.cos(2*np.pi*delay_frac)*0.3)
def competition(agree):
    return float(1/(1+np.exp(-12*(agree-0.55))))
def utility(E):
    return float(order(5,E)-0.08*E*E)
