"""Plots and per-target accounting; PC axes are deliberately not named psychological traits."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def parameter_table(result):
    return pd.DataFrame([row|{"model":name,"tau2":model.tau2,"noise_sd":model.posterior.noise_sd}
        for name,model in result.models.items() for row in model.posterior.table()])


def target_accounting(result,model_name="hierarchical",trial_index=None):
    r=result.models[model_name]
    if trial_index is None:trial_index=int(np.flatnonzero(r.test_mask)[0])
    i=trial_index
    row=int(r.trials.row_indices[i])
    data={"coordinate":[f"PC{j+1}" for j in range(r.trials.Y.shape[1])],
        "personal_baseline":r.trials.baselines[i],"environment":result.prepared.environment[row]}
    for j,name in enumerate(r.trials.names):data[name+"_contribution"]=r.trials.X[i,:,j]*r.posterior.mean[j]
    data["predicted"]=r.predictions["mean_residual"][i]+result.prepared.environment[row]
    data["observed"]=result.prepared.transformed[row]
    table=pd.DataFrame(data)
    terms=["personal_baseline","environment"]+[n+"_contribution" for n in r.trials.names]
    assert np.allclose(table[terms].sum(axis=1),table["predicted"])
    return {"metadata":r.trials.metadata[i],"message":result.prepared.dataset.records[row],"table":table,
            "trial_index":i,"shared_mean":r.trials.traces["shared_mean"][i],
            "partner_mean":r.trials.traces["partner_mean"][i],"reference_readout":r.trials.traces["reference_readout"][i]}


def comparison_plot(result):
    table=result.comparison.query("split == 'test'")
    fig,ax=plt.subplots(figsize=(8,3.6))
    ax.bar(table["model"],table["mean_game_delta_vs_baseline"],color=["#a0a7b4" if n=="baseline" else "#347ab7" for n in table["model"]])
    ax.axhline(0,color="black",lw=.7)
    ax.set_ylabel("Mean log-score gain vs baseline")
    ax.set_title(f"Exploratory held-out game(s) {result.prepared.test_games}")
    ax.tick_params(axis="x",rotation=12)
    fig.tight_layout()
    return fig


def trajectory_plot(result,model_name="hierarchical",coordinate=0):
    r=result.models[model_name]
    candidates=[(i,m) for i,m in enumerate(r.trials.metadata) if r.test_mask[i]]
    keys=[(m["game_id"],m["sender"]) for _,m in candidates]
    owner=max(set(keys),key=lambda key:(keys.count(key),key))
    ix=np.array([i for i,m in candidates if (m["game_id"],m["sender"])==owner])
    am=np.array([r.trials.metadata[i]["amindex"] for i in ix])
    rows=r.trials.row_indices[ix]
    predicted=r.predictions["mean_residual"][ix,coordinate]+result.prepared.environment[rows,coordinate]
    observed=result.prepared.transformed[rows,coordinate]
    fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
    axes[0].scatter(am,observed,s=12,alpha=.4,color="#6d7481",label="Human observed")
    axes[0].plot(am,predicted,lw=1.4,color="#1767a6",label="Model mean")
    sd=r.predictions["predictive_sd"][ix,coordinate]
    axes[0].fill_between(am,predicted-1.96*sd,predicted+1.96*sd,color="#1767a6",alpha=.10,label="Conditional 95% predictive interval")
    axes[0].set_title(f"Game {owner[0]}, {owner[1]}: PC{coordinate+1} (not a named style trait)")
    axes[0].legend(fontsize=8,ncol=3)
    for j,name in enumerate(r.trials.names):
        axes[1].plot(am,r.trials.X[ix,coordinate,j]*r.posterior.mean[j],label=name)
    axes[1].axhline(0,color="black",lw=.6)
    axes[1].set_ylabel("Predicted contribution")
    axes[1].set_xlabel("Within-game message order; not elapsed/read time")
    axes[1].legend()
    fig.tight_layout()
    return fig
