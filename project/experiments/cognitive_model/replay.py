"""Predict before updating; same visible-history controls for all mechanisms."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from .beliefs import readout


@dataclass
class Trials:
    row_indices: np.ndarray
    X: np.ndarray                 # trial × coordinate × shared coefficient
    Y: np.ndarray                 # target residual minus personal calibration b
    baselines: np.ndarray
    names: tuple[str,...]
    metadata: list[dict]
    traces: dict[str,np.ndarray]
    generated_residuals: np.ndarray | None = None

    def subset(self,mask):
        mask=np.asarray(mask,dtype=bool)
        indices=np.flatnonzero(mask)
        return Trials(self.row_indices[mask],self.X[mask],self.Y[mask],self.baselines[mask],self.names,
                      [self.metadata[i] for i in indices],{k:v[mask] for k,v in self.traces.items()})


class Person:
    def __init__(self,k,n_partners,config):
        self.W=np.zeros(n_partners)
        self.S=np.zeros((n_partners,k))
        self.reference_W=None;self.reference_S=None
        self.calibration=[];self.b=None
        self.own=deque(maxlen=config.self_history_window)
        self.last_incoming=None
        self.last_outgoing=-1
        self.n_in=0;self.n_out=0
        self.in_by_source=np.zeros(n_partners,int)


def replay(records,residuals,config,model="hierarchical",tau2=1.,simulate_coefficients=None,simulation_noise_sd=1.,seed=None):
    """The same recursion generates simulations and builds real-data design rows.

    Simulation uses original residuals for each person's calibration messages and
    generates later messages; later received/own histories use GENERATED outputs.
    These synthetic trajectories are recovery checks, never human evidence.
    """
    config.validate()
    if len(records)!=len(residuals): raise ValueError("Misaligned data")
    k=residuals.shape[1]
    countries=sorted({r["sender"] for r in records}|{r["recipient"] for r in records})
    country={name:i for i,name in enumerate(countries)}
    names=tuple((["phi"] if config.include_self_history else [])+(["kappa"] if config.include_echo else [])+(["rho"] if model!="baseline" else []))
    rng=np.random.default_rng(seed)
    if simulate_coefficients is not None:
        truth=np.array([simulate_coefficients[name] for name in names])
    people={}
    xs=[];ys=[];bs=[];positions=[];metadata=[]
    trace={"shared_mean":[],"partner_mean":[],"partner_variance":[],"reference_readout":[],"self_mean":[]}
    generated=np.array(residuals,copy=True) if simulate_coefficients is not None else None
    for i,(r,observed) in enumerate(zip(records,residuals,strict=True)):
        gid=r["game_id"]
        for who in (r["sender"],r["recipient"]):
            if (gid,who) not in people:
                people[(gid,who)]=Person(k,len(country),config)
        p=people[(gid,r["sender"])];receiver=people[(gid,r["recipient"])]
        partner=country[r["recipient"]];source=country[r["sender"]]
        valid=bool(np.isfinite(observed).all())
        actual=observed
        if p.b is not None and valid:
            h=np.mean(p.own,axis=0) if p.own else p.b.copy()
            echo=np.zeros(k)
            active=False
            if p.last_incoming is not None:
                last_position,last_source,last_style=p.last_incoming
                active=last_source==partner and last_position>p.last_outgoing and last_style is not None
                if active: echo=last_style-p.b
            columns=[]
            if config.include_self_history: columns.append(h-p.b)
            if config.include_echo: columns.append(echo)
            if model!="baseline":
                current,mg,mj,var=readout(p.W,p.S,p.b,partner,model,tau2,config)
                if config.adaptation_reference=="calibration_posterior":
                    reference=readout(p.reference_W,p.reference_S,p.b,partner,model,tau2,config)[0]
                else: reference=p.b.copy()
                columns.append(current-reference)
            else:
                mg=mj=reference=p.b.copy();var=np.zeros(k)
            x=np.column_stack(columns) if columns else np.zeros((k,0))
            if simulate_coefficients is not None:
                actual=p.b+x@truth+rng.normal(0,simulation_noise_sd,k)
                generated[i]=actual
            xs.append(x);ys.append(actual-p.b);bs.append(p.b.copy());positions.append(i)
            metadata.append({"record_id":r["record_id"],"game_id":gid,"amindex":r["amindex"],
                "sender":r["sender"],"recipient":r["recipient"],"year":r["year"],"season":r["season"],
                "n_prior_incoming":p.n_in,"n_prior_outgoing":p.n_out,
                "n_prior_from_target_partner":int(p.in_by_source[partner]),
                "n_prior_from_others":int(p.n_in-p.in_by_source[partner]),
                "immediate_response_proxy":bool(active)})
            for key,value in (("shared_mean",mg),("partner_mean",mj),("partner_variance",var),
                              ("reference_readout",reference),("self_mean",h)):
                trace[key].append(value.copy())
        # Target is revealed only NOW. All changes below can affect later rows.
        p.last_outgoing=i;p.n_out+=1
        if valid:
            p.own.append(actual.copy())
            if p.b is None:
                p.calibration.append(actual.copy())
                if len(p.calibration)==config.calibration_messages:
                    p.b=np.mean(p.calibration,axis=0)
                    p.reference_W=p.W.copy();p.reference_S=p.S.copy()
        receiver.last_incoming=(i,source,actual.copy() if valid else None)
        receiver.n_in+=1;receiver.in_by_source[source]+=1
        if valid:
            receiver.W[source]+=1/config.input_noise_variance
            receiver.S[source]+=actual/config.input_noise_variance
    n=len(xs)
    return Trials(np.array(positions,int),np.asarray(xs).reshape(n,k,len(names)),np.asarray(ys).reshape(n,k),
                  np.asarray(bs).reshape(n,k),names,metadata,{name:np.asarray(values).reshape(n,k) for name,values in trace.items()},generated)
