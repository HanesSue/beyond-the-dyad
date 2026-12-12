"""Source-specific ablation for frozen forms20 models. No optimization.

prepare reads metadata/IDs only. run is manual and refuses an active fit.
The observational reference, recipient schedule and incoming masks stay fixed.
See project/docs/cognitive-evaluation.md, section 25.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, redirect_stdout, redirect_stderr
import csv
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import traceback
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "outputs"
BATCH = OUT / "models1-8-full-v1"
BUNDLE = OUT / "cognitive-evaluation-v1/forms20"
HUMAN = OUT / "form-profile-full-v1"
DEST = OUT / "source-ablation-v1"
MODELS = ("model1", "model9", "model10", "model11", "model12", "model13")
REFERENCE = ("model1", "model3", "model4", "model5", *MODELS[1:])
SCHEMES = ("leave_game_out", "leave_future_out")
BINARY = ("exclamation_message", "emphatic_punctuation_message", "ellipsis_message",
          "terminal_period_message", "question_message", "laughter_message", "emoticon_message")
EPS = 1e-12


def require(test, message):
    if not test:
        raise ValueError(message)


def read(p):
    return p.read_text(encoding="utf-8")


def load(p):
    return json.loads(read(p))


def save(p, obj):
    temp = p.with_suffix(p.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(p)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_table(p):
    open_file = gzip.open if p.suffix == ".gz" else open
    with open_file(p, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_table(p, rows):
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def case(key, scheme):
    root = BATCH / key if int(key[5:]) < 9 else OUT / (key + "-full-v1")
    return root / "forms20" / scheme


def source_map(events, people):
    # Check the existing W assignment from event IDs, never from future style.
    incoming = defaultdict(list)
    for row in events:
        incoming[int(row["game_id"]), row["recipient"]].append(row)
    result = []
    for person in people:
        game, owner = person["game"], person["owner"]
        start = events[person["reference"][0]]
        require(start["owner"] == owner and int(start["game_id"]) == game, "R start mismatch")
        counts = Counter(x["owner"] for x in incoming[game, owner]
                         if int(x["amindex"]) < int(start["amindex"]))
        a = min(counts, key=lambda k: (-counts[k], k))
        require(a == person["source"] and sum(counts.values()) == person["warmup_received"]
                and counts[a] >= 5 and sum(v >= 5 for v in counts.values()) >= 2, "W mismatch")
        result.append(dict(game_id=game, owner=owner, source=a,
                           first_reference_amindex=start["amindex"], received_W=sum(counts.values()),
                           received_from_A_W=counts[a], tied_leaders=sum(v == counts[a] for v in counts.values())))
    return result


def prepare():
    """Freeze a lightweight index. Do not import the runner or load style arrays."""
    mf = load(BUNDLE / "manifest.json")
    require(mf["representation"] == "forms20" and len(mf["axes"]) == 20, "Wrong schema")
    require([a for a, t in zip(mf["axes"], mf["axis_types"]) if t == "binary_message"]
            == list(BINARY), "Binary axis mismatch")
    require(ROOT / mf["human_source"] == HUMAN, "Human source mismatch")
    paths = [Path(__file__).resolve(), BUNDLE / "manifest.json", ROOT / "pyproject.toml", ROOT / "uv.lock"]
    paths.extend(HERE / n for n in ("fit_model.py", "evaluate_model.py", "model.py", "full_style.py",
                                    "profile_style.py", "prepare_data.py", "evaluate_style.py"))
    for base, bindings in ((BUNDLE, mf["prepared_files"]), (ROOT, mf["raw_hashes"]),
                           (HUMAN, mf["source_bindings"]), (ROOT, {mf["observation_path"]: mf["observation_sha256"]})):
        for name, sha in bindings.items():
            require(digest(base / name) == sha, f"Changed input: {name}")
            paths.append(base / name)
    events = read_table(BUNDLE / "events.csv.gz")
    targets = read_table(BUNDLE / "targets.csv.gz")
    people = load(HUMAN / "people.json")
    sources = source_map(events, people)
    lookup = {(z["game_id"], z["owner"]): z["source"] for z in sources}
    require(len(lookup) == len(people) == 67 and len(events) == 17289, "Unexpected cohort")
    require({int(t["row"]) for t in targets} == {i for p in people for i in p["future"]}, "T mismatch")
    folds = load(BUNDLE / "folds.json")
    schedule, evidence, archives = [], [], {}
    for scheme in SCHEMES:
        ff = [f for f in folds if f["scheme"] == scheme]
        ids = {mid: f["fold_id"] for f in ff for mid in f["test_ids"]}
        require(len(ff) == (12 if scheme == SCHEMES[0] else 1)
                and len(ids) == sum(len(f["test_ids"]) for f in ff), "Fold coverage mismatch")
        for f in ff:
            require(not set(f["refit_ids"]).intersection(f["test_ids"]), "Train-test overlap")
        planned = []
        for t in targets:
            if t["message_id"] not in ids:
                continue
            require(t["message_id"] == events[int(t["row"])]["message_id"], "Target row mismatch")
            a = lookup[int(t["game_id"]), t["owner"]]
            planned.append(dict(scheme=scheme, fold_id=ids[t["message_id"]], **t, source=a,
                                scope="to_source" if a == t["recipient"] else "to_others"))
        require(len(planned) == len(ids), "Missing test ID")
        schedule.extend(planned)
        for key in REFERENCE:
            base = case(key, scheme)
            report = base / "evaluation/report.json"
            pheno = base / "evaluation/phenotypes.json"
            paths.extend([report, pheno])
            rep = load(report)
            require(rep["status"] == "scored" and rep["scheme"] == scheme and rep["model_id"] == key
                    and rep["bundle_id"] == mf["bundle_id"] and rep["conditioning"] == "history_only",
                    f"Unscored or incompatible case {base}")
            for row in load(pheno)["statistics"]:
                evidence.append(dict(model=key, scheme=scheme, prior_sCRPS=rep["summary"]["standardized_crps"],
                                     **{k: row.get(k) for k in ("statistic", "observed", "conditional_mean_diagnostic",
                                        "simulated_mean", "simulated_interval95", "simulation_draws")}))
            if key not in MODELS:
                continue
            pred = base / "predictions" / key
            meta, check = pred / "metadata.json", pred / "export-check.json"
            paths.extend([meta, check])
            meta_obj = load(meta)
            require(meta_obj["diagnostics"]["all_refits_converged"] and load(check)["status"] == "valid"
                    and digest(meta) == rep["metadata_sha256"], f"Invalid export {pred}")
            for name, sha in meta_obj["code_hashes"].items():
                require(digest(HERE / name) == sha, f"Code mismatch {name}")
            fits = {o["fold_id"]: o for o in meta_obj["fit_records"]}
            for f in ff:
                fp = base / "fits" / key / (f["fold_id"] + ".json")
                paths.append(fp)
                record = load(fp)
                require(record["model_id"] == key and record["status"] == record["refit"]["status"] == "success"
                        and record["allowed_fit_ids_sha256"] == f["refit_ids_sha256"]
                        and record["refit"]["best"]["parameters"] == fits[f["fold_id"]]["parameters"],
                        f"Refit mismatch: {fp}")
            npz = pred / "predictions.npz"
            with zipfile.ZipFile(npz) as z:
                require({"target_ids.npy", "mean.npy", "max_seen_amindex.npy"} <= set(z.namelist()), "Bad archive")
            require(rep["prediction_sha256"] == load(check)["predictions_sha256"], "Export reference mismatch")
            archives[str(npz.relative_to(ROOT))] = rep["prediction_sha256"]
    primary = Counter((t["scheme"], t["scope"]) for t in schedule if t["primary"] == "True")
    require(primary[SCHEMES[0], "to_source"] == 3616 and primary[SCHEMES[0], "to_others"] == 9904
            and sum(primary.values()) == 13520 + 3212, "Main counts changed")
    DEST.mkdir(exist_ok=True)
    pack = DEST / "inputs"
    require(not pack.exists(), "Prepared inputs already exist. Use run. Do not overwrite the freeze.")
    staging = DEST / ("inputs.tmp-" + str(os.getpid()))
    staging.mkdir()
    write_table(staging / "sources.csv", sources)
    write_table(staging / "schedule.csv", schedule)
    write_table(staging / "existing-behavior.csv", evidence)
    plan = dict(bundle_id=mf["bundle_id"], models=list(MODELS), schemes=list(SCHEMES),
                binary=list(BINARY), source="most frequent sender in W, alphabetical tie-break",
                primary="leave_game_out / to_others / M11 and M13 / equal-game mean of 7 Brier differences",
                controls="M1/M9/M10 invariant, M12 invariant to_others. No refit or new draws.",
                counts={f"{s}/{g}": n for (s, g), n in primary.items()},
                checksums={str(p.relative_to(ROOT)): digest(p) for p in paths},
                indexes={p.name: digest(p) for p in sorted(staging.glob("*.csv"))},
                archive_hashes_to_check_at_run=archives)
    save(staging / "manifest.json", plan)
    staging.rename(pack)
    print(f"Prepared {len(sources)} sources, {len(archives)} prediction archives. No model executed.")
    print(plan["counts"])


def unbounded_mean(actor, recipient, phase):
    """Read before clipping so interpolation remains exact even near 0 or 1."""
    if actor.model_id not in model.TRANSFER:
        return actor.mean(recipient, phase)
    weight, total = actor._route_state(recipient)
    s = actor.p["s"]
    initial = (1 - s) * actor.baseline + s * actor.c["prior_mean"]
    return weight * initial + total


class Pair:
    """Three legal streams: factual, A=0, A=1. Only A→this owner is perturbed.

    M11–13 are coordinate-wise affine in incoming observations. For a fixed
    coordinate j, interpolating the two pre-clip states with weight mu[j]
    exactly replaces every eligible A observation by its fold training mean.
    This never passes fractional pseudo-observations to a binary validator.
    M1/9/10 ignore incoming values entirely and are genuine negative controls.
    """
    def __init__(self, key, context, params, source):
        self.source = source
        self.actors = [model.Learner(key, context, params) for _ in range(3)]
        self.mu = context["prior_mean"]
        self.ends = (np.zeros_like(self.mu), np.ones_like(self.mu))
        self.receipts = 0

    def reveal(self, kind, partner, values, mask, index):
        replace = kind == "in" and partner == self.source
        self.receipts += int(replace)
        for j, actor in enumerate(self.actors):
            x = self.ends[j - 1] if replace and j else values
            actor.observe(kind, partner, x, mask, index)

    def predict(self, recipient, phase, index):
        factual, low, high = self.actors
        require(factual.last_seen == low.last_seen == high.last_seen < index, "Future or clock mismatch")
        real = factual.mean(recipient, phase)
        lo, hi = (unbounded_mean(a, recipient, phase) for a in (low, high))
        neutral = model.finish_mean(lo + self.mu * (hi - lo), factual.c)
        return real, neutral, factual.last_seen, self.receipts


def mechanism_checks():
    """Run only on manual launch, before loading any human vectors."""
    c = model.context(dict(axes=["event", "rate", "missing"],
                           axis_types=["binary_message", "rate", "rate"], prior_mean=[.2, .4, .6]))
    x = np.array([1., .9, .1])
    mask = np.array([True, True, False])
    for key, cross in (("model11", 1.), ("model12", 0.), ("model13", .5)):
        for alpha in (0., .4, 1.):
            pair = Pair(key, c, {"s": .45, "alpha": alpha}, "A")
            pair.reveal("in", "A", x, mask, 1)
            for who, r in (("B", cross), ("A", 1.)):
                fact, neutral, _, _ = pair.predict(who, 0, 2)
                np.testing.assert_allclose(neutral, c["prior_mean"], atol=EPS, rtol=0)
                # At alpha=1 a binary 1 is clipped to 1-EPS by the saved model.
                expected = model.finish_mean(c["prior_mean"] + alpha * r * np.array([.8, .5, 0.]), c)
                np.testing.assert_allclose(fact, expected, atol=EPS, rtol=0)
            pair.reveal("in", "B", x, mask, 2)
            fact, neutral, _, n = pair.predict("B", 0, 3)
            require(n == 1, "B counted as A")
            np.testing.assert_allclose(fact - neutral, (1 - alpha) * alpha * cross * np.array([.8, .5, 0.]),
                                       atol=EPS, rtol=0)
    for key in MODELS[:3]:
        pair = Pair(key, c, {}, "A")
        pair.reveal("in", "A", x, mask, 1)
        fact, neutral, _, _ = pair.predict("B", 0, 2)
        np.testing.assert_array_equal(fact, neutral)


def replay(design, targets, folds, key, scheme, sources, checks):
    base = case(key, scheme)
    pred_dir = base / "predictions" / key
    ids = targets.message_id.astype(str).tolist()
    pos = {mid: i for i, mid in enumerate(ids)}
    real = np.full((len(ids), design.d), np.nan)
    neutral = real.copy()
    seen = np.full(len(ids), -1, dtype=int)
    count = np.zeros(len(ids), int)
    for fold in folds:
        record = load(base / "fits" / key / (fold["fold_id"] + ".json"))
        refit = runner.validate_fit_record(record, fold, key)
        c, params = runner.split_parameters(key, refit["context"], refit["best"]["parameters"])
        prior, _ = design.prior_context(fold["refit_ids"])
        np.testing.assert_allclose(c["prior_mean"], prior["prior_mean"], atol=EPS, rtol=0)
        wanted = set(fold["test_ids"])
        selection = targets.loc[targets.fold_id == fold["fold_id"]]
        require(set(selection.message_id) == wanted, "Test IDs changed")
        for game, own in selection.groupby("game_id", sort=True):
            actors = {p: Pair(key, c, params, sources[int(game), p]) for p in own.owner.unique()}
            stop = int(own.amindex.max())
            for row, mid, sender, receiver, idx, phase in design.records[int(game)]:
                if idx > stop:
                    break
                if mid in wanted:
                    j = pos[mid]
                    real[j], neutral[j], seen[j], count[j] = actors[sender].predict(receiver, phase, idx)
                # Sender's true outgoing history never receives a substituted event.
                x, mask = design.values[row], design.valid[row]
                if sender in actors:
                    actors[sender].reveal("out", receiver, x, mask, idx)
                if receiver in actors:
                    actors[receiver].reveal("in", sender, x, mask, idx)
    require(np.isfinite(real).all() and np.isfinite(neutral).all() and (count >= 5).all(),
            "Uncovered message or missing source")
    with np.load(pred_dir / "predictions.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["target_ids"].astype(str), np.asarray(ids))
        np.testing.assert_array_equal(saved["max_seen_amindex"], seen)
        np.testing.assert_array_equal(targets.last_visible_amindex.to_numpy(int), seen)
        original = saved["mean"]
        np.testing.assert_allclose(real, original, atol=1e-9, rtol=0)
    control = np.ones(len(ids), bool) if key in MODELS[:3] else (
        targets.scope.eq("to_others").to_numpy() if key == "model12" else np.zeros(len(ids), bool))
    discrepancy = float(np.max(np.abs(real - original)))
    invariant = float(np.max(np.abs(real[control] - neutral[control]))) if control.any() else None
    require(invariant is None or invariant <= EPS, "Negative control failed")
    checks.append(dict(model=key, scheme=scheme, n=len(ids), folds=len(folds),
                       max_reproduction_error=discrepancy, max_negative_control_error=invariant,
                       n_control_messages=int(control.sum()), min_prior_A_messages=int(count.min())))
    return real, neutral, count


def behavior(design, targets, key, scheme, real, neutral):
    """Score output trajectories against the *same* real A direction in both arms."""
    previous = load(case(key, scheme) / "evaluation/phenotypes.json")
    rr = targets.row.to_numpy(int)
    arms = []
    for prediction in (real, neutral):
        buffer = design.values.copy()
        buffer[rr] = prediction
        stats, coverage = ev.behavior_statistics(design.bundle, buffer, rr)
        require(coverage == previous["coverage"], "Changed trajectory coverage")
        arms.append(stats)
    rows = []
    for old in previous["statistics"]:
        name = old["statistic"]
        if old.get("conditional_mean_diagnostic") is None:
            continue
        human = old["observed"]
        a, b = (arm[name] for arm in arms)
        require(abs(a - old["conditional_mean_diagnostic"]) < 1e-8, f"Historical metric mismatch {name}")
        rows.append(dict(model=key, scheme=scheme, statistic=name, human=human,
                         previous_replay_mean=old.get("simulated_mean"),
                         previous_replay_interval=old.get("simulated_interval95"),
                         real_input_mean_stat=a, neutral_A_mean_stat=b, movement=a-b,
                         error_real=abs(a-human), error_neutral_A=abs(b-human),
                         behavior_gain=abs(b-human)-abs(a-human)))
    return rows


def forecast_scores(design, t, key, scheme, real, neutral):
    """Summarize each paired score by game before taking the mean over games."""
    bundle = design.bundle
    rows = t.row.to_numpy(int)
    valid, y = design.valid[rows], design.values[rows]
    pri = t.primary.to_numpy(bool)
    scorable = pri & valid.any(1)
    axes = design.axes
    bi = [axes.index(a) for a in BINARY]
    no_period = [j for j in bi if axes[j] != "terminal_period_message"]
    # The current seven events share one observable-message mask.
    require(np.array_equal(pri & valid[:, bi].all(1), scorable), "Binary support changed")
    with np.load(BUNDLE / "training-scales.npz", allow_pickle=False) as z:
        scales = dict(zip(z["fold_ids"], z["scales"]))
    sd = np.array([scales[k] for k in t.fold_id])
    require(np.isfinite(sd).all() and np.min(sd) > 0, "Invalid training scales")
    clip = bundle["protocol"]["metrics"]["log_probability_clip"]

    def losses(q):
        pred = np.clip(q[:, bi], clip, 1-clip)
        brier = (q - y)**2
        logloss = -(y[:, bi]*np.log(pred) + (1-y[:, bi])*np.log1p(-pred))
        metrics = {"brier7": brier[:, bi].mean(1), "brier6_no_period": brier[:, no_period].mean(1),
                   "logloss7": logloss.mean(1), "sMAE20": ev.row_average(np.abs(q-y)/sd, valid)}
        for j, axis in enumerate(axes):
            is_event = j in bi
            value = brier[:, j] if is_event else np.abs(q[:, j]-y[:, j])
            metrics[("brier:" if is_event else "mae:") + axis] = np.where(valid[:, j], value, np.nan)
        return metrics

    original, replaced = losses(real), losses(neutral)
    report = load(case(key, scheme) / "evaluation/report.json")["summary"]
    game_ids = t.game_id.to_numpy()
    reproduced = np.mean([original["sMAE20"][scorable & (game_ids == g)].mean()
                          for g in np.unique(game_ids[scorable])])
    require(int(scorable.sum()) == report["scorable_messages"]
            and abs(reproduced - report["standardized_mae"]) < 1e-9, "sMAE reproduction failed")
    prior_axes = read_table(case(key, scheme) / "evaluation/scores-by-axis.csv")
    for r in prior_axes:
        if r["axis"] in BINARY:
            require(abs(original["brier:"+r["axis"]][scorable].mean() - float(r["brier"])) < 1e-9,
                    "Original Brier mismatch")
    if scheme == SCHEMES[0]:
        require(Counter(t.scope.loc[scorable]) == {"to_source": 3568, "to_others": 9770}, "Support changed")
    records = []
    for scope in ("to_source", "to_others"):
        eligible = scorable & t.scope.eq(scope).to_numpy()
        for g in sorted(np.unique(game_ids[eligible])):
            mask = eligible & (game_ids == g)
            for metric, loss in original.items():
                good = mask & np.isfinite(loss)
                if not good.any():
                    continue
                a, b = loss[good], replaced[metric][good]
                require(np.isfinite(b).all(), "Missing paired loss")
                records.append(dict(model=key, scheme=scheme, scope=scope, game_id=int(g),
                                    metric=metric, n=int(good.sum()), real=float(a.mean()),
                                    neutral_A=float(b.mean()), gain=float((b-a).mean())))
    return records


def summarize(by_game):
    result = []
    fields = ["model", "scheme", "scope", "metric"]
    for labels, part in by_game.groupby(fields, sort=False):
        d = part.gain.to_numpy()
        omit = (d.sum()-d)/(len(d)-1) if len(d)>1 else np.array([np.nan])
        result.append(dict(**dict(zip(fields, labels)), messages=int(part.n.sum()), games=len(d),
                           real=part.real.mean(), neutral_A=part.neutral_A.mean(), gain=d.mean(),
                           better_games=int((d>EPS).sum()), worse_games=int((d < -EPS).sum()),
                           tied_games=int((np.abs(d)<=EPS).sum()), omit_one_min=omit.min(), omit_one_max=omit.max()))
    return pd.DataFrame(result)


def render(folder, summary, games, behavior_table):
    # One figure on behavioral reproduction, one on held-out losses.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    main = summary.loc[summary.scheme == SCHEMES[0]]
    report = ["# 只替换主要来信者 A 的风格", "",
              "先看真人及模型重现，再查看移除 A 后发生什么。以下为整局留出。行为表固定原始参照与来信方向，比较预测均值轨迹。原有 32 次条件模拟单列。", "",
              "|跨对象指标|模型|真人|原条件模拟均值|真实输入预测轨迹|替换 A 后轨迹|贴近真人的增益|",
              "|---|---|---:|---:|---:|---:|---:|"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    y = np.arange(len(MODELS))
    for ax, axis in zip(axs, ["laughter_message", "terminal_period_message"]):
        b = behavior_table.loc[(behavior_table.scheme == SCHEMES[0]) &
                               (behavior_table.statistic == "absorption:to_others:" + axis)]
        b = b.set_index("model").loc[list(MODELS)]
        ax.axvline(b.human.iloc[0], color="#222222", ls="--", label="Observed human slope")
        ax.hlines(y, b.real_input_mean_stat, b.neutral_A_mean_stat, color="#9aabb1", lw=2)
        ax.scatter(b.neutral_A_mean_stat, y, marker="o", facecolors="none", edgecolors="#c25423",
                   s=85, label="A replaced")
        ax.scatter(b.real_input_mean_stat, y, marker="x", color="#006d77", label="Original input")
        ax.set(yticks=y, yticklabels=MODELS, xlabel="Cross-partner slope", title=axis.replace("_"," "))
        ax.invert_yaxis()
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.15))
        for name, row in b.iterrows():
            report.append(f"|{axis}|{name}|{row.human:.5f}|{row.previous_replay_mean:.5f}|"
                          f"{row.real_input_mean_stat:.5f}|{row.neutral_A_mean_stat:.5f}|{row.behavior_gain:+.7f}|")
    fig.savefig(folder / "behavior.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    report += ["", "贴近真人的增益为两种轨迹相对真人统计量的绝对偏差之差。正值表示保留 A 后更近。"
               "笑声和句点是事后选定的说明例。完整轴和暴露增长见 behavior.csv。", "",
               "## 真实留出发言的逐条预测", "",
               "七个二元事件先在各局内平均，再对游戏等权。增益为替换 A 后的损失减去原损失。"
               "主要比较 M11 与 M13 给其他伙伴时的结果。", "",
               "|收件分组|模型|有效消息|原损失|替换后损失|Brier 增益|去掉句点后|正向局数|逐次去掉一局的范围|",
               "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, constrained_layout=True)
    for scope, ax in zip(("to_others", "to_source"), axs):
        for j, key in enumerate(MODELS):
            block = main.loc[(main.scope == scope) & (main.model == key)].set_index("metric")
            item = block.loc["brier7"]
            filtered = block.loc["brier6_no_period", "gain"]
            raw = games.loc[(games.model == key) & (games.scheme == SCHEMES[0]) &
                            (games.scope == scope) & (games.metric == "brier7")]
            ax.scatter(raw.gain*1e4, j+np.linspace(-.14,.14,len(raw)), color="#7895ad", s=15,
                       label="Game" if j == 0 else None)
            ax.scatter(item.gain*1e4, j, color="#006d77", marker="D", label="7 events" if j==0 else None)
            ax.scatter(filtered*1e4, j, color="#c25423", marker="x", label="Without period" if j==0 else None)
            report.append(f"|{scope}|{key}|{int(item.messages)}|{item.real:.7f}|{item.neutral_A:.7f}|"
                          f"{item.gain:+.8f}|{filtered:+.8f}|{int(item.better_games)}/{int(item.games)}|"
                          f"[{item.omit_one_min:+.8f}, {item.omit_one_max:+.8f}]|")
        ax.axvline(0, color="#414141", lw=.8, ls="--")
        ax.set(yticks=y, yticklabels=MODELS, xlabel="Brier gain × 10,000 (positive favors real input)",
               title="P to other partners" if scope=="to_others" else "P to source A")
        ax.invert_yaxis()
        ax.legend(loc="upper center", bbox_to_anchor=(.5,-.15), ncol=3, fontsize=8)
    fig.savefig(folder / "predictive-gain.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    report += ["", "两种留出、20 维标准化 MAE、对数损失和逐维结果见 summary.csv。"
               "逐次去掉一局只检查均值稳定性，没有重新拟合。M12 对其他伙伴为零由结构保证。"
               "必须对照 M1、M9、M10 的绝对误差和行为偏差。若仍无法重现人类模式，"
               "正向增益仅说明在该模型内有预测信息。模型并未干预玩家，不能推断人类因果效应。"]
    (folder/"report.zh.md").write_text("\n".join(report)+"\n", encoding="utf-8")


def execute(folder, pack, plan):
    global np, pd, model, runner, ev
    print("Checking frozen input and prediction archive hashes", flush=True)
    for group in ("checksums", "indexes", "archive_hashes_to_check_at_run"):
        for filename, sha in plan[group].items():
            path = (pack if group=="indexes" else ROOT) / filename
            require(digest(path) == sha, f"Frozen input has changed: {path}")
    import numpy as np
    import pandas as pd
    import model
    import fit_model as runner
    import evaluate_model as ev
    mechanism_checks()
    print("Known-signal, zero and routing checks passed", flush=True)
    design = runner.Design(ev.load_bundle(BUNDLE))
    source = {(int(r["game_id"]), r["owner"]): r["source"] for r in read_table(pack / "sources.csv")}
    schedule = pd.read_csv(pack / "schedule.csv")
    checks, behaviors, scores = [], [], []
    for scheme in SCHEMES:
        targets, folds = ev.expected_targets(design.bundle, scheme)
        idx = schedule.loc[schedule.scheme == scheme].reset_index(drop=True)
        for field in ("message_id", "row", "primary", "fold_id", "owner", "recipient", "game_id"):
            require(targets[field].equals(idx[field]), f"Schedule mismatch {field}")
        targets["source"] = idx.source
        targets["scope"] = idx.scope
        counts = None
        for key in MODELS:
            print(f"{scheme} / {key} — replaying frozen parameters", flush=True)
            real, neutral, n = replay(design, targets, folds, key, scheme, source, checks)
            if counts is not None:
                np.testing.assert_array_equal(n, counts)
            counts = n
            behaviors.extend(behavior(design, targets, key, scheme, real, neutral))
            scores.extend(forecast_scores(design, targets, key, scheme, real, neutral))
            np.savez_compressed(folder / f"{scheme}-{key}.npz",
                                target_ids=np.asarray(targets.message_id.tolist(), dtype=str),
                                axes=np.asarray(design.axes, dtype=str), mean_real=real, mean_neutral_A=neutral,
                                prior_A_messages=n, valid=design.valid[targets.row.to_numpy(int)])
            save(folder / "checks.json", checks)
            print("Reproduced archived scores and behavior. Paired forecasts saved.", flush=True)
    games, bh = pd.DataFrame(scores), pd.DataFrame(behaviors)
    summary = summarize(games)
    for name, frame in (("by-game", games), ("summary", summary), ("behavior", bh)):
        frame.to_csv(folder / (name + ".csv"), index=False)
    render(folder, summary, games, bh)
    save(folder / "environment.json", runner.versions())


class Tee:
    def __init__(self, log):
        self.log = log

    def write(self, s):
        sys.__stdout__.write(s)
        self.log.write(s)
        self.flush()
        return len(s)

    def flush(self):
        self.log.flush()
        sys.__stdout__.flush()


def run():
    pack = DEST / "inputs"
    require((pack / "manifest.json").is_file(), "Missing prepared inputs")
    with ExitStack() as stack:
        # No polling or process control. Lock before any numeric import.
        paths = [BATCH / "run.lock", *BATCH.glob("model*/*/case.lock"),
                 BATCH / "stop-after-model5/guard.lock", OUT / "model2-forms20-full-v2/run.lock"]
        for path in paths + [DEST / "run.lock"]:
            if not path.exists() and path.parent != DEST:
                continue
            stream = stack.enter_context(path.open("a+" if path.parent == DEST else "r"))
            kind = fcntl.LOCK_EX if path.parent == DEST else fcntl.LOCK_SH
            try:
                fcntl.flock(stream, kind | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"拟合、收尾或同一实验仍在运行，未启动，也未排队。稍后重试。占用锁 {path}")
        folder = DEST / datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S%fZ")
        folder.mkdir()
        for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[var] = "1"
        os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache/source-ablation-mpl")
        plan = load(pack / "manifest.json")
        shutil.copy2(pack / "manifest.json", folder / "inputs.json")
        shutil.copy2(Path(__file__), folder / "source_ablation.py")
        log = Tee(stack.enter_context((folder / "run.log").open("w", encoding="utf-8")))
        stack.enter_context(redirect_stdout(log))
        stack.enter_context(redirect_stderr(log))

        def status(state, reason=None):
            info = dict(status=state, run=folder.name, reason=reason, utc=datetime.now(timezone.utc).isoformat())
            save(folder / "status.json", info)
            save(DEST / "latest.json", info)

        status("running")
        print("Output:", folder)
        try:
            execute(folder, pack, plan)
        except BaseException as error:
            status("failed", f"{type(error).__name__}: {error}")
            traceback.print_exc()
            raise SystemExit(1)
        status("complete")
        print("Completed:", folder / "report.zh.md")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["prepare", "run"])
    args = cli.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        run()
