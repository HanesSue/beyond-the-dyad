"""Fold-safe model fitting, model comparison, serialization and full LOO entry point."""

from __future__ import annotations

import json
import platform
import uuid
from dataclasses import dataclass
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .data import ROOT,prepare_fold,write_json,sha
from .regression import fit_coefficients,predict
from .replay import replay


@dataclass
class ModelResult:
    model: str
    tau2: float
    posterior: object
    trials: object
    train_mask: np.ndarray
    test_mask: np.ndarray
    predictions: dict
    grid: list[dict]


@dataclass
class FoldResult:
    config: ExperimentConfig
    prepared: object
    models: dict[str,ModelResult]
    comparison: pd.DataFrame
    per_game: pd.DataFrame


def fit_model(prepared,config,model,verbose=True,residuals=None):
    residuals=prepared.residuals if residuals is None else residuals
    tau_grid=(0.,) if model in {"baseline","fully_pooled"} else config.tau2_grid
    grid=[];best=None
    for tau in tau_grid:
        trials=replay(prepared.dataset.records,residuals,config,model,float(tau))
        train_mask=np.array([m["game_id"] in prepared.train_games for m in trials.metadata])
        test_mask=np.array([m["game_id"] in prepared.test_games for m in trials.metadata])
        train=trials.subset(train_mask)
        for noise in config.output_noise_sd_grid:
            posterior=fit_coefficients(train,noise,config)
            grid.append({"model":model,"tau2":float(tau),"local_prior_variance":float(config.shared_prior_variance+tau) if model=="partner_only" else None,
                "noise_sd":noise,"train_log_evidence":posterior.log_evidence,
                "coefficients":{name:float(m) for name,m in zip(posterior.names,posterior.mean)}})
            if best is None or posterior.log_evidence>best[0]:
                best=(posterior.log_evidence,tau,posterior,trials,train_mask,test_mask)
    _,tau,posterior,trials,train_mask,test_mask=best
    if not test_mask.any(): raise ValueError("No test targets after calibration")
    predictions=predict(trials,posterior)
    if verbose:
        print(f"{model}: tau2={tau:g}, noise_sd={posterior.noise_sd:g}, train={train_mask.sum()}, test={test_mask.sum()}",flush=True)
    return ModelResult(model,float(tau),posterior,trials,train_mask,test_mask,predictions,grid)


def compare(results):
    rows=[]
    reference=results.get("baseline")
    for name,res in results.items():
        if reference is not None:
            assert res.trials.row_indices.tolist()==reference.trials.row_indices.tolist()
            delta=res.predictions["log_score"]-reference.predictions["log_score"]
        else: delta=np.full(len(res.trials.Y),np.nan)
        groups=sorted({m["game_id"] for m in res.trials.metadata})
        for g in groups:
            mask=np.array([m["game_id"]==g for m in res.trials.metadata])
            split="test" if np.any(res.test_mask&mask) else "train"
            if not np.any((res.train_mask|res.test_mask)&mask):continue
            scores=res.predictions["log_score"][mask]
            errors=res.predictions["squared_error"][mask]
            third=mask & np.array([m["n_prior_from_others"]>0 for m in res.trials.metadata])
            rows.append({"model":name,"split":split,"game_id":g,"n_targets":int(mask.sum()),
                "mean_log_score":float(scores.mean()),"mean_log_score_per_coordinate":float(scores.mean()/res.trials.Y.shape[1]),
                "rmse":float(np.sqrt(errors.mean())),"delta_log_score_vs_baseline":float(np.mean(delta[mask])) if reference else None,
                "targets_with_other_partner_history":int(third.sum()),
                "delta_with_other_partner_history":float(delta[third].mean()) if reference and third.any() else None})
    per_game=pd.DataFrame(rows)
    summary=per_game.groupby(["model","split"],as_index=False).agg(
        games=("game_id","nunique"),n_targets=("n_targets","sum"),
        mean_game_log_score=("mean_log_score","mean"),mean_game_log_score_per_coordinate=("mean_log_score_per_coordinate","mean"),
        mean_game_rmse=("rmse","mean"),mean_game_delta_vs_baseline=("delta_log_score_vs_baseline","mean"))
    return summary,per_game


def run_fold(dataset,config=None,test_games=(12,),train_games=None,verbose=True):
    config=(config or ExperimentConfig()).validate()
    train_games=tuple(g for g in dataset.games if g not in test_games) if train_games is None else tuple(train_games)
    prepared=prepare_fold(dataset,train_games,tuple(test_games),config)
    if verbose:print(f"Train games {prepared.train_games}; test games {prepared.test_games}; projection and context fitted on TRAIN only",flush=True)
    models={m:fit_model(prepared,config,m,verbose) for m in config.models}
    table,per_game=compare(models)
    return FoldResult(config,prepared,models,table,per_game)


def save_fold(result,output_dir=None,figures=None):
    if output_dir is None:
        stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_dir=ROOT/"project/results/cognitive_model"/f"{stamp}-{result.config.representation}-{uuid.uuid4().hex[:6]}"
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=False)
    p=result.prepared
    write_json(out/"config.json",result.config.to_dict())
    write_json(out/"comparison.json",json.loads(result.comparison.to_json(orient="records")))
    write_json(out/"per_game.json",json.loads(result.per_game.to_json(orient="records")))
    np.savez_compressed(out/"transforms.npz",pca_mean=p.projection.mean_,pca_components=p.projection.components_,
        projection_scale=p.projection_scale,explained_variance_ratio=p.projection.explained_variance_ratio_,
        context_mean=p.context_mean,context_scale=p.context_scale,context_coefficients=p.context_coefficients,
        context_covariance=p.context_covariance)
    parameters={}
    for name,res in result.models.items():
        parameters[name]={"tau2":res.tau2,"noise_sd":res.posterior.noise_sd,"coefficients":res.posterior.table(),
            "covariance":res.posterior.covariance.tolist(),"train_log_evidence":res.posterior.log_evidence,
            "hyperparameter_selection":"Maximum training marginal likelihood on declared finite grid; intervals conditional on selection"}
        write_json(out/f"{name}-search.json",res.grid)
        np.savez_compressed(out/f"{name}-predictions.npz",row_indices=res.trials.row_indices,
            predicted_projected=res.predictions["mean_residual"]+p.environment[res.trials.row_indices],
            actual_projected=p.transformed[res.trials.row_indices],log_score=res.predictions["log_score"],
            squared_error=res.predictions["squared_error"],predictive_sd=res.predictions["predictive_sd"],
            design=res.trials.X,coefficient_names=np.array(res.trials.names),
            personal_baseline=res.trials.baselines,**res.trials.traces)
        with (out/f"{name}-targets.jsonl").open("w") as f:
            for i,m in enumerate(res.trials.metadata):
                f.write(json.dumps(m|{"split":"test" if res.test_mask[i] else "train" if res.train_mask[i] else "not_used"},ensure_ascii=False)+"\n")
    write_json(out/"parameters.json",parameters)
    for name,figure in (figures or {}).items():
        figure.savefig(out/f"{name}.png",dpi=160,bbox_inches="tight")
    import importlib.metadata
    outputs=[p for p in out.iterdir() if p.is_file()]
    source=Path(__file__).parent
    write_json(out/"manifest.json",{"study_date":"2026-12-02","executed_at_utc":datetime.now(timezone.utc).isoformat(),
        "kind":"Exploratory real-human conditional prediction; not a confirmatory causal test",
        "train_games":list(p.train_games),"test_games":list(p.test_games),"data":p.dataset.provenance,
        "python":platform.python_version(),"versions":{n:importlib.metadata.version(n) for n in ("numpy","scipy","scikit-learn","pandas")},
        "code_sha256":{str(path.relative_to(ROOT)):sha(path) for path in source.glob("*.py")},
        "output_sha256":{path.name:sha(path) for path in outputs},
        "likelihood":"Posterior-mean belief readout; isotropic Gaussian observation noise, coefficient posterior integrated per prediction; no forced posterior-sampling of partner belief",
        "limitations":["Context is public year/season only, not a full situation/content model","Hyperparameters selected by training empirical Bayes, not jointly sampled",
            "Projection/context plug-in uncertainty not propagated","Shared coefficients and independent coordinate/message residual likelihood are initial assumptions",
            "Proxy immediate response is not verified reply/read timing","All corpus games have prior exploratory exposure"]})
    return out


def run_leave_one_game_out(dataset,config,output_root=None,verbose=True):
    tables=[];paths=[]
    for g in dataset.games:
        result=run_fold(dataset,config,test_games=(g,),verbose=verbose)
        path=save_fold(result,Path(output_root)/f"heldout-{g}" if output_root is not None else None)
        paths.append(str(path));tables.append(result.per_game.query("split == 'test'"))
    per_game=pd.concat(tables,ignore_index=True)
    macro=per_game.groupby("model",as_index=False).agg(games=("game_id","nunique"),
        mean_game_log_score=("mean_log_score","mean"),mean_game_delta_vs_baseline=("delta_log_score_vs_baseline","mean"),
        mean_game_rmse=("rmse","mean"))
    return {"macro":macro,"per_game":per_game,"run_paths":paths}
