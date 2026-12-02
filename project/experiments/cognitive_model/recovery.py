"""Closed-loop simulation using real event schedules, explicitly separate from human evidence."""

import numpy as np
import pandas as pd

from .regression import fit_coefficients
from .replay import replay
from .runner import fit_model,compare


def recovery_check(prepared,config,true_model="hierarchical",true_tau2=1.,true_noise_sd=1.,
                   true_coefficients=None,seed=20261203,compare_models=True):
    truth=true_coefficients or {"phi":.3,"kappa":.15,"rho":.25}
    generated=replay(prepared.dataset.records,prepared.residuals,config,true_model,true_tau2,
        simulate_coefficients=truth,simulation_noise_sd=true_noise_sd,seed=seed)
    train_mask=np.array([m["game_id"] in prepared.train_games for m in generated.metadata])
    conditional=fit_coefficients(generated.subset(train_mask),true_noise_sd,config)
    rows=[]
    for row in conditional.table():
        actual=truth[row["parameter"]]
        rows.append(row|{"true_value":actual,"error":row["mean"]-actual,
                         "true_in_conditional_95":row["lower_95"]<=actual<=row["upper_95"]})
    fitted={}
    if compare_models:
        fitted={m:fit_model(prepared,config,m,verbose=False,residuals=generated.generated_residuals) for m in config.models}
        comparison,per_game=compare(fitted)
    else: comparison=per_game=pd.DataFrame()
    return {"kind":"Synthetic closed-loop recovery using real message order and fixed observed calibration values; NOT human results",
        "truth":{"model":true_model,"tau2":true_tau2,"noise_sd":true_noise_sd,"coefficients":truth,"seed":seed},
        "coefficient_recovery":pd.DataFrame(rows),"model_comparison":comparison,"per_game":per_game,
        "fitted_hyperparameters":{m:{"tau2":r.tau2,"noise_sd":r.posterior.noise_sd} for m,r in fitted.items()},
        "warning":"One simulation does not establish general recoverability; repeat over truth grids, source schedules and seeds"}
