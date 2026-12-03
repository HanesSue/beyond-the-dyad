"""Exact Gaussian coefficient posterior and marginal likelihood, conditional on hyperparameters."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr


@dataclass
class CoefficientPosterior:
    names: tuple[str,...]
    mean: np.ndarray
    covariance: np.ndarray
    noise_sd: float
    log_evidence: float
    n_messages: int
    n_coordinates: int

    def table(self):
        sd=np.sqrt(np.maximum(np.diag(self.covariance),0))
        return [{"parameter":name,"mean":float(m),"sd":float(s),"lower_95":float(m-1.95996398454*s),
                 "upper_95":float(m+1.95996398454*s),"probability_positive":float(ndtr(m/s)) if s>0 else None,
                 "scope":"Conditional on selected tau/noise, fitted projection and plug-in context correction"}
                for name,m,s in zip(self.names,self.mean,sd,strict=True)]


def fit_coefficients(trials,noise_sd,config):
    n,k,j=trials.X.shape
    if n==0: raise ValueError("No eligible training targets; reduce calibration or inspect game split")
    x=trials.X.reshape(n*k,j)
    y=trials.Y.reshape(n*k)
    m0,sd=config.coefficient_prior(trials.names)
    m0,sd=np.array(m0),np.array(sd)
    variance=noise_sd**2
    if j:
        prior_precision=np.diag(1/sd**2)
        a=prior_precision+x.T@x/variance
        covariance=np.linalg.inv(a)
        mean=np.linalg.solve(a,prior_precision@m0+x.T@y/variance)
        residual=y-x@m0
        u=x.T@residual/variance
        quad=residual@residual/variance-u@np.linalg.solve(a,u)
        chol_a=np.linalg.cholesky(a)
        logdet_a=2*np.log(np.diag(chol_a)).sum()
        logdet=n*k*np.log(variance)+np.log(sd**2).sum()+logdet_a
    else:
        mean=np.empty(0);covariance=np.zeros((0,0))
        quad=y@y/variance;logdet=n*k*np.log(variance)
    evidence=-.5*(n*k*np.log(2*np.pi)+logdet+quad)
    return CoefficientPosterior(trials.names,mean,covariance,float(noise_sd),float(evidence),n,k)


def predict(trials,posterior):
    n,k,j=trials.X.shape
    mean=trials.baselines+np.einsum("nkj,j->nk",trials.X,posterior.mean)
    error=trials.Y-np.einsum("nkj,j->nk",trials.X,posterior.mean)
    covariance=np.einsum("nki,ij,nlj->nkl",trials.X,posterior.covariance,trials.X)
    covariance+=np.eye(k)[None,:,:]*posterior.noise_sd**2
    chol=np.linalg.cholesky(covariance)
    whitened=np.linalg.solve(chol,error[...,None])[...,0]
    logdet=2*np.log(np.diagonal(chol,axis1=1,axis2=2)).sum(1)
    logscore=-.5*(k*np.log(2*np.pi)+logdet+(whitened**2).sum(1))
    return {"mean_residual":mean,"log_score":logscore,"squared_error":np.mean(error**2,axis=1),
            "predictive_sd":np.sqrt(np.diagonal(covariance,axis1=1,axis2=2))}
