"""风格向量的维数、降维、主成分的语言学对应，以及内容遮盖的影响。

对每个编码器的原文版和遮盖版向量：

1. 在全部消息上做精确 PCA，报告谱、参与率维数和平行分析保留的
   成分数；
2. 前 K 个标准化主成分的方差中，说话人、阶段、长度和内容各解释
   多少（η²），与 18 项特征和弯撇号对照 C01（遮盖后计算）、长度
   和内容计数的 Spearman 相关；
3. 用前 ``--probe-components`` 个主成分做线性探针，整局留出预测
   18 项特征、C01、长度和内容指标（R²）；
4. 遮盖前后同一消息向量的余弦、主成分子空间的重合度，以及 18 项
   特征本身在遮盖前后的变化。

结果写到 ``outputs/embedding_analysis/``，图写到
``docs/assets/figures/embedding-*.{pdf,png}``。
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import _plotting as plot
from _output import output_dir, write_csv, write_json
from beyond_the_dyad import descriptives, embeddings, features, masking
from beyond_the_dyad.diplomacy import Processor
from beyond_the_dyad.embeddings import analysis

CONTENT = ("LOC", "POW", "ORDER", "GAME")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    names = list(embeddings.ENCODERS)
    parser.add_argument(
        "--encoders", nargs="+", default=names, choices=names, metavar="NAME"
    )
    parser.add_argument(
        "--components", type=int, default=8, help="解读的主成分数 K"
    )
    parser.add_argument(
        "--probe-components",
        type=int,
        default=100,
        help="线性探针使用的主成分数（默认 100）",
    )
    parser.add_argument(
        "--permutations", type=int, default=3, help="平行分析的置乱次数"
    )
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--name", default="embedding_analysis")
    parser.add_argument("--no-figure", action="store_true")
    return parser.parse_args()


def message_table(messages):
    """每条消息的长度、内容计数、遮盖后文本、18 项特征和 C01 的比率。"""
    masked, counts = masking.mask_many(messages["messages"])
    ids = (*features.FEATURE_IDS, features.CONTROL)
    raw_c, raw_n = features.extract_many(messages["messages"], ids)
    mask_c, mask_n = features.extract_many(masked, ids)
    lengths = descriptives.token_lengths(masked)
    style = pd.DataFrame(
        analysis.rates(mask_c[:, :18], mask_n[:, :18]),
        columns=list(features.FEATURE_IDS),
    )
    control = pd.DataFrame(
        {
            features.CONTROL: analysis.rates(mask_c[:, 18:], mask_n[:, 18:])[
                :, 0
            ]
        }
    )
    content = pd.DataFrame({f"n_{c}": counts[c].to_numpy() for c in CONTENT})
    groups = pd.DataFrame(
        {
            "speaker": messages["game_id"].astype(str)
            + "-"
            + messages["speakers"],
            "game": messages["game_id"],
            "phase": messages["years"].clip(upper=1908).astype(str)
            + messages["seasons"],
            "length": pd.qcut(np.log1p(lengths), 10, duplicates="drop"),
            "content": (counts[list(CONTENT)].to_numpy().sum(1) > 0),
        }
    )
    return {
        "masked": masked,
        "lengths": lengths,
        "style": style,
        "control": control,
        "content": content,
        "groups": groups,
        "raw_features": (raw_c, raw_n),
        "masked_features": (mask_c, mask_n),
        "ids": ids,
    }


def probe_targets(table) -> pd.DataFrame:
    targets = pd.concat([table["style"], table["control"]], axis=1)
    targets["log_length"] = np.log1p(table["lengths"])
    for c in CONTENT:
        targets[f"has_{c}"] = (table["content"][f"n_{c}"] > 0).astype(float)
    return targets


def analyse(result, table, messages, args) -> dict:
    vectors = result.vectors.astype(np.float64)
    full = embeddings.fit_pca(vectors)
    k = args.components
    reduction = full.truncate(k)
    scores = reduction.transform(vectors)
    parallel = embeddings.parallel_analysis(
        vectors, n_permutations=args.permutations, seed=args.seed
    )
    covariates = pd.concat(
        [
            table["style"],
            table["control"],
            pd.DataFrame({"log_length": np.log1p(table["lengths"])}),
            table["content"],
        ],
        axis=1,
    )
    correlations = analysis.spearman(scores, covariates)
    eta2 = analysis.explained_share(scores, table["groups"])
    inputs = full.truncate(args.probe_components).transform(
        vectors, standardize=False
    )
    probes = analysis.probe(
        inputs, probe_targets(table), messages["game_id"].to_numpy()
    )
    return {
        "reduction": reduction,
        "spectrum": embeddings.spectrum(full),
        "cumulative": np.cumsum(full.explained_variance_ratio),
        "parallel": parallel,
        "correlations": correlations,
        "eta2": eta2,
        "probes": probes,
    }


def canonical_agreement(a: np.ndarray, b: np.ndarray) -> list[float]:
    """两组得分之间的典型相关（降序）。"""
    qa, _ = np.linalg.qr(a - a.mean(0))
    qb, _ = np.linalg.qr(b - b.mean(0))
    return np.linalg.svd(qa.T @ qb, compute_uv=False).tolist()


def main() -> None:
    args = parse_args()
    out = output_dir(args.name)
    messages = Processor().load()
    table = message_table(messages)
    sets, results = {}, {}
    for name in args.encoders:
        for variant in embeddings.TEXT_VARIANTS:
            result = embeddings.load(messages, name, variant)
            sets[(name, variant)] = result
            results[(name, variant)] = analyse(result, table, messages, args)
            r = results[(name, variant)]
            print(
                f"{result.label}: 参与率维数 "
                f"{r['spectrum']['participation_ratio']:.1f}，平行分析保留 "
                f"{r['parallel']['retained']}"
            )

    summary, probes, eta2, correlations = {}, [], [], []
    for (name, variant), r in results.items():
        key = f"{name}/{variant}"
        summary[key] = {
            "spectrum": r["spectrum"],
            "parallel_analysis_retained": r["parallel"]["retained"],
            "variance_first_k": float(r["cumulative"][args.components - 1]),
        }
        probes.append(r["probes"].assign(encoder=name, variant=variant))
        eta2.append(
            r["eta2"]
            .reset_index(names="grouping")
            .assign(encoder=name, variant=variant)
        )
        correlations.append(
            r["correlations"]
            .reset_index(names="covariate")
            .assign(encoder=name, variant=variant)
        )

    changed = np.array(
        [
            a != b
            for a, b in zip(messages["messages"], table["masked"], strict=True)
        ]
    )
    masking_effect = {}
    for name in args.encoders:
        raw, masked = sets[(name, "raw")], sets[(name, "masked")]
        cosine = analysis.cosine_shift(raw.vectors, masked.vectors)
        a = results[(name, "raw")]["reduction"].components
        b = results[(name, "masked")]["reduction"].components
        masking_effect[name] = {
            "cosine_changed": {
                "n": int(changed.sum()),
                "mean": float(cosine[changed].mean()),
                "p10": float(np.percentile(cosine[changed], 10)),
                "median": float(np.median(cosine[changed])),
            },
            "subspace_overlap_k": analysis.subspace_overlap(a, b),
        }
    agreement = {}
    names = list(args.encoders)
    for i, x in enumerate(names):
        for y in names[i + 1 :]:
            sx = results[(x, "masked")]["reduction"].transform(
                sets[(x, "masked")].vectors
            )
            sy = results[(y, "masked")]["reduction"].transform(
                sets[(y, "masked")].vectors
            )
            agreement[f"{x}~{y}"] = canonical_agreement(sx, sy)
    feature_effect = descriptives.feature_masking_effect(
        table["raw_features"],
        table["masked_features"],
        messages["game_id"].astype(str) + "-" + messages["speakers"],
        table["ids"],
    )

    write_json(
        out / "summary.json",
        {
            "encoders": {
                n: {
                    "repo_id": embeddings.ENCODERS[n].repo_id,
                    "revision": embeddings.ENCODERS[n].revision,
                    "kind": embeddings.ENCODERS[n].kind,
                    "dimension": embeddings.ENCODERS[n].dimension,
                }
                for n in args.encoders
            },
            "representations": summary,
            "masking": masking_effect,
            "canonical_agreement_masked": agreement,
            "arguments": vars(args),
        },
    )
    write_csv(out / "probes.csv", pd.concat(probes))
    write_csv(out / "eta2.csv", pd.concat(eta2))
    write_csv(out / "correlations.csv", pd.concat(correlations))
    write_csv(out / "feature_masking.csv", feature_effect)
    spectra = pd.DataFrame(
        {f"{n}/{v}": r["cumulative"][:200] for (n, v), r in results.items()}
    )
    write_csv(out / "cumulative_variance.csv", spectra)
    if not args.no_figure:
        figures(results, args, masking_effect)
    print(f"结果在 {out}")


def figures(results, args, masking_effect) -> None:
    plot.setup()
    names = list(args.encoders)
    # 三个风格编码器用分类色，语义对照 MPNet 用中性灰
    palette = {
        "cisr": plot.BLUE,
        "styledistance": plot.ORANGE,
        "luar": plot.AQUA,
        "mpnet": plot.NEUTRAL,
    }
    colors = {n: palette[n] for n in names}
    labels = {
        "cisr": "CISR",
        "styledistance": "StyleDistance",
        "luar": "LUAR",
        "mpnet": "MPNet (semantic)",
    }
    ticks = {
        "cisr": "CISR",
        "styledistance": "Style-\nDistance",
        "luar": "LUAR",
        "mpnet": "MPNet",
    }

    # 图 1：谱与成分构成（遮盖版）
    fig, axes = plot.plt.subplots(
        1,
        3,
        figsize=(plot.FULL, 2.3),
        gridspec_kw={"width_ratios": (1.2, 1.15, 1.45)},
    )
    ax = axes[0]
    for name in names:
        cumulative = results[(name, "masked")]["cumulative"]
        x = np.arange(1, len(cumulative) + 1)
        ax.plot(x, cumulative, color=colors[name], label=labels[name])
        retained = results[(name, "masked")]["parallel"]["retained"]
        ax.plot(
            retained,
            cumulative[retained - 1],
            "o",
            color=colors[name],
            markeredgecolor="white",
            markeredgewidth=0.8,
            zorder=3,
        )
    ax.plot(
        [],
        [],
        "o",
        color=plot.INK_SECONDARY,
        label="parallel analysis",
    )
    ax.set_xscale("log")
    ax.set_xlim(1, 768)
    ax.set_ylim(0, 1)
    ax.set_xticks([1, 10, 100, 768])
    ax.xaxis.set_major_formatter(plot.plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Principal components")
    ax.set_ylabel("Cumulative variance")
    ax.set_title("a  Spectrum (masked text)")
    ax.legend(
        loc="lower right",
        handlelength=1.0,
        fontsize=5.8,
        labelspacing=0.25,
        borderaxespad=0.2,
    )

    ax = axes[1]
    k = args.components
    groups = ("speaker", "phase", "length", "content")
    group_labels = ("speaker", "phase", "length", "content")
    eta = results[("cisr", "masked")]["eta2"]
    bottom = np.zeros(k)
    shades = (plot.BLUE, "#84b9f3", plot.ORANGE, "#f9b48c")
    x = np.arange(1, k + 1)
    for group, shade, text in zip(groups, shades, group_labels, strict=True):
        values = eta.loc[group].to_numpy()
        ax.bar(x, values, bottom=bottom, color=shade, width=0.7, label=text)
        bottom += values
    ax.set_xticks(x, [f"{i}" for i in x])
    ax.set_xlabel("CISR component (masked)")
    ax.set_ylabel("Share of variance (η²)")
    ax.grid(axis="x", visible=False)
    ax.legend(
        loc="upper right",
        ncols=2,
        handlelength=0.8,
        columnspacing=0.8,
        fontsize=6,
    )
    ax.set_ylim(0, 0.66)
    ax.set_yticks(np.arange(0, 0.51, 0.1))
    ax.set_title("b  Variance by source")

    ax = axes[2]
    corr = results[("cisr", "masked")]["correlations"]
    rows = [*features.FEATURE_IDS, "C01", "log_length", "n_POW", "n_LOC"]
    matrix = corr.loc[rows].to_numpy().T
    names_short = [*features.FEATURE_IDS, "C01", "length", "POW", "LOC"]
    image = ax.imshow(
        matrix, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto"
    )
    ax.set_xticks(range(len(rows)), names_short, rotation=90, fontsize=5.5)
    ax.set_yticks(range(k), [f"PC{i + 1}" for i in range(k)], fontsize=6)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, extend="both")
    bar.ax.tick_params(labelsize=5.5)
    bar.outline.set_visible(False)
    bar.set_label("Spearman ρ", fontsize=6)
    ax.set_title("c  CISR PCs vs. features")
    fig.tight_layout(w_pad=1.2)
    print(f"图：{plot.save(fig, 'embedding-structure')}")

    # 图 2：遮盖的影响
    fig, axes = plot.plt.subplots(
        1,
        3,
        figsize=(plot.FULL, 2.1),
        gridspec_kw={"wspace": 0.42, "width_ratios": (1, 1, 1.1)},
    )
    content_targets = [f"has_{c}" for c in CONTENT]
    width = 0.38
    positions = np.arange(len(names))
    for ax, subset, title in (
        (axes[0], content_targets, "a  Content present"),
        (axes[1], list(features.FEATURE_IDS), "b  The 18 features"),
    ):
        for offset, variant, shade in (
            (-width / 2, "raw", plot.NEUTRAL),
            (width / 2, "masked", plot.BLUE),
        ):
            values = [
                results[(n, variant)]["probes"]
                .set_index("target")
                .loc[subset, "r2"]
                .mean()
                for n in names
            ]
            ax.bar(
                positions + offset,
                values,
                width=width,
                color=shade,
                label=f"{variant} text",
            )
        ax.set_xticks(positions, [ticks[n] for n in names])
        ax.tick_params(axis="x", length=0, labelsize=6)
        ax.set_ylabel("Held-out R² (mean)")
        ax.set_ylim(0, 0.85)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
    axes[0].legend(loc="upper left", handlelength=0.8)

    ax = axes[2]
    for i, name in enumerate(names):
        cos = masking_effect[name]["cosine_changed"]
        ax.plot(
            [i - 0.12, i - 0.12],
            [cos["p10"], cos["median"]],
            color=colors[name],
            lw=1.2,
        )
        ax.plot([i - 0.12], [cos["median"]], "o", color=colors[name], ms=4)
        ax.plot(
            [i + 0.12],
            [masking_effect[name]["subspace_overlap_k"]],
            "s",
            color=colors[name],
            ms=4,
            markerfacecolor="white",
            markeredgewidth=1.2,
        )
    ax.plot([], [], "o", color=plot.INK_SECONDARY, label="cosine, median")
    ax.plot(
        [],
        [],
        "s",
        color=plot.INK_SECONDARY,
        markerfacecolor="white",
        label=f"overlap of first {args.components} PCs",
    )
    ax.set_xticks(positions, [ticks[n] for n in names])
    ax.tick_params(axis="x", length=0, labelsize=6)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Similarity, raw vs. masked")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", handlelength=1.0, fontsize=6)
    ax.set_title("c  Raw vs. masked vectors")
    print(f"图：{plot.save(fig, 'embedding-masking')}")


if __name__ == "__main__":
    main()
