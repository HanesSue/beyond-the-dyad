"""Exact conditional Gaussian posterior moments, coordinate-wise."""

import numpy as np


def moments(weights,sums,b,partner,model,tau2,v0):
    """weights=sum 1/r, sums=sum x/r; inputs contain received messages only."""
    if model=="fully_pooled":
        variance=1/(1/v0+weights.sum())
        mean=variance*(b/v0+sums.sum(0))
        return mean,mean,np.full_like(b,variance)
    if model=="partner_only":
        # Match marginal partner-prior variance of the corresponding hierarchy.
        local_variance=v0+tau2
        variance=1/(1/local_variance+weights[partner])
        mean=variance*(b/local_variance+sums[partner])
        return b.copy(),mean,np.full_like(b,variance)
    if model!="hierarchical": raise ValueError(model)
    lambdas=weights/(1+tau2*weights)
    vg=1/(1/v0+lambdas.sum())
    # lambda_j * xbar_j = S_j/(1+tau² W_j), including W=0 safely.
    mg=vg*(b/v0+(sums/(1+tau2*weights)[:,None]).sum(0))
    denominator=1+tau2*weights[partner]
    mj=(mg+tau2*sums[partner])/denominator
    vj=tau2/denominator+vg/denominator**2
    return mg,mj,np.full_like(b,vj)


def readout(weights,sums,b,partner,model,tau2,config):
    mg,mj,var=moments(weights,sums,b,partner,model,tau2,config.shared_prior_variance)
    if model=="hierarchical":
        a=config.readout_partner_weight
        return (1-a)*mg+a*mj,mg,mj,var
    return mj,mg,mj,var
