"""Measurement helpers; no adaptation or social-influence model."""

from __future__ import annotations

import bisect
import hashlib
import itertools
import math

import numpy as np


def stable_seed(text,base=20261201):
    return (base+int(hashlib.sha256(text.encode()).hexdigest()[:8],16))%(2**32)


def pool(counts,opportunities):
    c=np.asarray(counts).sum(axis=0);n=np.asarray(opportunities).sum(axis=0)
    rate=np.divide(c,n,out=np.full(c.shape,np.nan,dtype=float),where=n>0)
    return c,n,rate


def balanced_partitions(k,seed,maximum=30):
    if k<2:return []
    m=k//2;rng=np.random.default_rng(seed);chosen={}
    if math.comb(k,m)<=maximum:
        possibilities=itertools.combinations(range(k),m)
    else:
        def draws():
            while True:yield tuple(sorted(rng.choice(k,m,replace=False).tolist()))
        possibilities=draws()
    for part in possibilities:
        a=tuple(part);b=tuple(i for i in range(k) if i not in a)
        key=min(a,b) if len(a)==len(b) else a
        if key in chosen:continue
        if len(a)==len(b) and rng.random()<.5:a,b=b,a
        chosen[key]=(np.array(a,dtype=int),np.array(b,dtype=int))
        if len(chosen)>=maximum:break
    return list(chosen.values())


def cosine_distance(a,b,center=None):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    if center is not None:a=a-center;b=b-center
    n=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(1-(a@b)/n,0,2)) if n>1e-12 else None


def finite_mean(values,axis=0):
    arr=np.asarray(values,dtype=float);valid=np.isfinite(arr)
    return np.divide(np.where(valid,arr,0).sum(axis=axis),valid.sum(axis=axis),
                     out=np.full(np.shape(arr.sum(axis=axis)),np.nan),where=valid.sum(axis=axis)>0)


def corr(a,b):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    valid=np.isfinite(a)&np.isfinite(b);a=a[valid];b=b[valid]
    if len(a)<3 or np.std(a)<1e-12 or np.std(b)<1e-12:return None
    return float(np.corrcoef(a,b)[0,1])


def ranks(x):
    x=np.asarray(x);order=np.argsort(x,kind="stable");out=np.empty(len(x),float)
    i=0
    while i<len(x):
        j=i+1
        while j<len(x) and x[order[j]]==x[order[i]]:j+=1
        out[order[i:j]]=(i+j-1)/2;i=j
    return out


def orthogonal_basis(design):
    u,s,_=np.linalg.svd(np.asarray(design,dtype=float),full_matrices=False)
    tolerance=max(design.shape)*np.finfo(float).eps*(s[0] if len(s) else 0)
    return u[:,s>tolerance]


def explained_fraction(y,basis):
    y=np.asarray(y,dtype=float)
    if y.ndim==1:y=y[:,None]
    centered=y-y.mean(axis=0)
    sst=float(np.sum(centered*centered))
    if sst<1e-15:return None
    # Every design includes an intercept, so a centered response is sufficient.
    return float(np.clip(np.sum((basis.T@centered)**2)/sst,0,1))


def past_ids(stream,cutoff,k=None):
    if k is not None and k<=0:raise ValueError("k must be positive or None")
    stop=bisect.bisect_left(stream["amindices"],cutoff)
    ids=stream["record_ids"][:stop]
    return ids[-k:] if k is not None else ids


def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(x) for x in value]
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,(np.floating,float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value,np.integer):return int(value)
    if isinstance(value,np.bool_):return bool(value)
    return value
