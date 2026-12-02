"""Read frozen observations and fit all transforms on training games only."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

ROOT=Path(__file__).resolve().parents[3]
OBS=ROOT/"project/data/style-observations/v1"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


@dataclass
class ObservationDataset:
    records: list[dict]
    vectors: np.ndarray
    valid: np.ndarray
    provenance: dict

    @property
    def games(self): return sorted({r["game_id"] for r in self.records})

    @classmethod
    def load(cls,config):
        config.validate()
        release=json.loads((OBS/"release_manifest.json").read_text())
        path=OBS/"messages.jsonl"
        if config.verify_data_hashes:
            assert sha(path)==release["artifact_sha256"]["messages.jsonl"]
        records=[json.loads(l) for l in path.read_text().splitlines()]
        entry=release["cached_assets"][config.representation]
        cache=ROOT/entry["path"]
        published=OBS/"assets"/Path(entry["path"]).name
        asset=cache if cache.exists() else published
        if not asset.exists(): raise FileNotFoundError("Restore assets with python3 project/experiments/style_observations/transfer.py --restore")
        if config.verify_data_hashes: assert sha(asset)==entry["sha256"]
        archive=np.load(asset)
        assert archive["ids"].tolist()==[r["record_id"] for r in records]
        vectors=archive["vectors"].astype(np.float64)
        index_path=OBS/"embedding_index.jsonl"
        if config.verify_data_hashes: assert sha(index_path)==release["artifact_sha256"]["embedding_index.jsonl"]
        status={r["record_id"]:r for r in (json.loads(l) for l in index_path.read_text().splitlines()) if r["model"]==config.representation}
        valid=np.array([status[r["record_id"]]["valid"] and not status[r["record_id"]]["truncated"] for r in records])
        valid &= np.isfinite(vectors).all(1)
        assert vectors.shape==(len(records),768)
        assert [(r["game_id"],r["amindex"]) for r in records]==sorted((r["game_id"],r["amindex"]) for r in records)
        return cls(records,vectors,valid,{"release_sha256":sha(OBS/"release_manifest.json"),
            "messages_sha256":sha(path),"vector_sha256":entry["sha256"],"revision":entry["revision"],
            "representation":config.representation,"total_messages":len(records),"valid_messages":int(valid.sum())})


def public_context(records,config):
    result=[]
    for r in records:
        year=float(r["year"])-config.calendar_origin_year
        values={"year":year,"year_squared":year**2,"fall":float(r["season"]=="Fall"),"winter":float(r["season"]=="Winter")}
        result.append([values[k] for k in config.environment_features])
    return np.asarray(result,dtype=float).reshape(len(records),len(config.environment_features))


@dataclass
class PreparedFold:
    dataset: ObservationDataset
    train_games: tuple[int,...]
    test_games: tuple[int,...]
    transformed: np.ndarray
    residuals: np.ndarray
    environment: np.ndarray
    projection: PCA
    projection_scale: np.ndarray
    context_mean: np.ndarray
    context_scale: np.ndarray
    context_coefficients: np.ndarray
    context_covariance: np.ndarray


def prepare_fold(dataset,train_games,test_games,config):
    train_games,test_games=tuple(sorted(train_games)),tuple(sorted(test_games))
    if not train_games or not test_games or set(train_games)&set(test_games): raise ValueError("Require nonempty disjoint train/test games")
    if (set(train_games)|set(test_games))-set(dataset.games): raise ValueError("Unknown game")
    train=np.array([r["game_id"] in train_games for r in dataset.records]) & dataset.valid
    if train.sum()<=config.n_components: raise ValueError("Too few valid training messages for PCA")
    pca=PCA(n_components=config.n_components,svd_solver="randomized",random_state=config.random_seed)
    train_z=pca.fit_transform(dataset.vectors[train])
    scale=train_z.std(0,ddof=0)
    if np.any(scale<1e-10): raise ValueError("Degenerate projection; reduce n_components")
    z=np.full((len(dataset.records),config.n_components),np.nan)
    z[dataset.valid]=pca.transform(dataset.vectors[dataset.valid])/scale
    context=public_context(dataset.records,config)
    mean=context[train].mean(0)
    cscale=context[train].std(0)
    cscale=np.where(cscale>1e-10,cscale,1.)
    q=np.column_stack([np.ones(len(context)),(context-mean)/cscale])
    if config.include_environment:
        precision=np.eye(q.shape[1])/config.environment_prior_sd**2
        a=precision+q[train].T@q[train]/config.environment_noise_sd**2
        covariance=np.linalg.inv(a)
        coefficients=np.linalg.solve(a,q[train].T@z[train]/config.environment_noise_sd**2)
        environment=q@coefficients
    else:
        covariance=np.eye(q.shape[1])*config.environment_prior_sd**2
        coefficients=np.zeros((q.shape[1],config.n_components))
        environment=np.zeros_like(z)
    return PreparedFold(dataset,train_games,test_games,z,z-environment,environment,pca,scale,mean,cscale,coefficients,covariance)
