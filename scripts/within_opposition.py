"""Diplomacy 上趋同斜率的玩家内与玩家间分解（分析 C）和主要来源与
总体均值方向相反时的预测比较（分析 D）。

只读 ``mechanism_comparison.py --representation forms20`` 与
``history_social.py`` 的结果目录和 Diplomacy 原始语料，不重新拟合模型。
audit 核对共同样本、人类斜率、实验 B 的逐条预测与 λ，以及旧结果的
校验表 ``--checks`` 和它所摘自的结果表 ``--results``，写
``audit.json``；结果目录里已有 ``audit.json`` 时拒绝写入，需要换
``--name``。run 只运行核对状态为 verified 的分析，写 ``within.csv``、
``opposition.csv``、``by_game.csv`` 和图 ``diagnostic``（与论文附录图
S3 相同，只运行 C 时只有左图），并把运行记录加入 ``audit.json``。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import paper_figures as pf
from _output import OUTPUTS, output_dir, read_csv, write_csv, write_json
from beyond_the_dyad.cognitive import history_social as hs
from beyond_the_dyad.cognitive import within_opposition as wo
from beyond_the_dyad.diplomacy import DATA_DIR

ROOT = Path(__file__).resolve().parents[1]
# 分析说明给出的旧结果表的 SHA256
RESULTS_SHA256 = (
    "8931a8aba291b90b113991505692b0d4def069be52c47aec06aee7643aba36d7"
)
ANALYSES = ("C", "D")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="within_opposition")
    parser.add_argument(
        "--forms20", type=Path, default=OUTPUTS / "mechanisms_forms20"
    )
    parser.add_argument(
        "--history-social", type=Path, default=OUTPUTS / "history_social"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("--checks", type=Path, required=True)
    audit.add_argument("--results", type=Path, required=True)
    run = sub.add_parser("run")
    run.add_argument("--analyses", nargs="*", default=list(ANALYSES))
    run.add_argument("--seed", type=int, default=wo.SEED)
    run.add_argument("--draws", type=int, default=wo.DRAWS)
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shown(path: Path) -> str:
    """仓库内的文件写相对路径，仓库外的只写文件名。"""
    path = path.resolve()
    return (
        path.relative_to(ROOT).as_posix()
        if path.is_relative_to(ROOT)
        else path.name
    )


def inputs(args) -> dict[str, Path]:
    return {
        "human": args.forms20 / "human.csv",
        "design": args.forms20 / "design.json",
        "m9": args.forms20 / "predictions" / f"{wo.SCHEME}__M9.npz",
        "predictions": args.history_social / "predictions_B.csv.gz",
        "lambdas": args.history_social / "lambdas_B.csv",
        "contrasts": args.history_social / "contrasts_B.csv",
        "history_social_manifest": args.history_social / "manifest.json",
    }


def manifest(args, files: dict[str, Path]) -> dict:
    def git(*a):
        return subprocess.run(
            ["git", *a],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout.strip()

    corpus = sorted(DATA_DIR.glob("*.jsonl"))
    return {
        "command": " ".join(
            ["uv run python scripts/within_opposition.py", *sys.argv[1:]]
        ),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "code": {
            "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")),
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "torch": torch.__version__,
        },
        "inputs": {
            name: {"path": shown(p), "sha256": sha256(p)}
            for name, p in {
                **{shown(p): p for p in corpus},
                **files,
            }.items()
        },
    }


FIELDS = {
    "事件": "diplomacy.Processor().load()；唯一键 (game_id, "
    "absolute_message_index)，局内序号只表示顺序",
    "玩家": "windows.windows().players：(game_id, owner)，A 为 source",
    "风格": "forms.matrix(forms.extract(messages))：values、value_valid、"
    "opportunities；七个标记按名称取列，无效为 NaN",
    "C 的块": "evaluation.behavior 与 block_styles：X = 块首之前 A→P "
    "的累计率 − R 偶数位一半，Y = 块内写给其他伙伴的率 − R 奇数位一半；"
    "块号与 history.timeline 相同",
    "D 的预测": "history_social 的 predictions_B.csv.gz：scheme、fold、"
    "game_id、message_id、axis、version（B0 = p0、B1 = pA、Bmu = pμ）、"
    "prediction、truth、valid、source_evidence；键 (fold, game_id, "
    "message_id, axis, version)",
    "λ": "lambdas_B.csv 按折编号取 B1_cross 与 Bmu_cross",
}
RULES = {
    "W": "P 即将发送时首次满足已发 ≥ 20、已收 ≥ 20、至少两个来源各 ≥ 5 "
    "条；此前来信最多者为 A，并列取国家名字典序最前者",
    "R": "从触发的那次发送起 P 的 20 次发送；第 1、3、…、19 条为奇数位"
    "（Y 的参照），第 2、4、…、20 条为偶数位（X 的参照）",
    "T": "此后每 10 条本人发送一个整块，尾段不足 10 条不计；先成块，"
    "再取块内写给非 A 的消息",
    "C": "单位为玩家 × 块 × 标记；X 截止于块的第一条本人发送之前；A 的"
    "累计、R 两半和块内写给其他伙伴的消息各需至少 2 条有效消息",
    "D": "单位为消息 × 标记；每条预测只读该条之前的真实历史；冲突为 d_A、"
    "d_μ 异号且绝对值均 > 1e-12，只由预测决定",
    "方向": "D 的主比较为 L(Bμ) − L(B1)，正值表示加入 A 更好；"
    "其余对比为左减右，正值表示右侧更好",
}


def read_reference(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def read_results(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path, encoding="utf-8-sig", dtype=str, keep_default_na=False
    )


def audit(args, out: Path) -> None:
    path = out / "audit.json"
    if path.exists():
        sys.exit(f"{path} 已存在：换一个 --name")
    files = inputs(args)
    s = hs.load()
    result = wo.audit(
        s,
        read_csv(files["human"]),
        read_csv(files["contrasts"]),
        read_csv(files["lambdas"]),
        read_csv(files["predictions"]),
        np.load(files["m9"])["mean"].astype(float),
        read_reference(args.checks),
        read_results(args.results),
    )
    reference = {
        "checks": {"path": shown(args.checks), "sha256": sha256(args.checks)},
        "results": {
            "path": shown(args.results),
            "sha256": sha256(args.results),
            "matches_stated_sha256": sha256(args.results) == RESULTS_SHA256,
        },
    }
    write_json(
        path,
        {
            "audit": manifest(args, files),
            "reference_files": reference,
            "fields": FIELDS,
            "rules": RULES,
            "parameters": {
                "seed": wo.SEED,
                "draws": wo.DRAWS,
                "move_tolerance": wo.MOVE,
                "flat_tolerance": wo.FLAT,
                "tolerances": {
                    "slope": wo.SLOPE_TOL,
                    "brier": wo.BRIER_TOL,
                    "identity": wo.IDENTITY_TOL,
                },
                "original_bootstrap_seed": "history.SEED + 2",
            },
            **result,
        },
    )
    failed = sum(not c["passed"] and c["gating"] for c in result["checks"])
    print(
        f"核对 {len(result['checks'])} 项，未通过 {failed} 项；状态 "
        + json.dumps(
            {k: v["status"] for k, v in result["status"].items()},
            ensure_ascii=False,
        )
    )


def c_tables(s: hs.Data, seed: int, n: int):
    beh, y = wo.styles(s, s.values)
    frame = wo.blocks(s, beh, y)
    rows, games = [], []
    for marker, part in frame.groupby("marker", sort=False):
        rows.append({"marker": marker, **wo.within(part, seed, n)})
        games.append(
            wo.sums(part).reset_index().assign(analysis="C", marker=marker)
        )
    return pd.DataFrame(rows), pd.concat(games, ignore_index=True)


def d_tables(s: hs.Data, table: pd.DataFrame, seed: int, n: int):
    f = wo.stored(table, s)
    rows, games = wo.opposition(f, seed, n)
    for role, left, right in (*wo.COMPARISONS, wo.EQUAL_STEP):
        games[f"d_{role}"] = games[left] - games[right]
    conflict = games[games["subset"] != "all"]
    checks = {
        "main_equals_difference_of_baselines": float(
            np.abs(
                games["d_main"]
                - (games["d_personal_vs_source"] - games["d_personal_vs_mean"])
            ).max()
        ),
        "equal_step_equals_closed_form": float(
            np.abs(conflict["d_equal_step"] - conflict["closed"]).max()
        ),
    }
    return rows, games.assign(analysis="D"), wo.coverage(f), checks


def run(args, out: Path) -> None:
    record = json.loads((out / "audit.json").read_text(encoding="utf-8"))
    status = {a: record["status"][a]["status"] for a in args.analyses}
    chosen = [a for a, v in status.items() if v == "verified"]
    s = hs.load()
    files = inputs(args)
    section = {
        "run": manifest(args, files),
        "requested": args.analyses,
        "ran": chosen,
        "skipped": {a: v for a, v in status.items() if v != "verified"},
        "seed": args.seed,
        "draws": args.draws,
    }
    opposition, games = None, []
    if "C" in chosen:
        within, c_games = c_tables(s, args.seed, args.draws)
        write_csv(out / "within.csv", within)
        games.append(c_games)
    if "D" in chosen:
        table = read_csv(files["predictions"])
        opposition, d_games, cover, checks = d_tables(
            s, table, args.seed, args.draws
        )
        write_csv(out / "opposition.csv", opposition)
        games.append(d_games)
        section["D_coverage"] = cover
        section["D_identities"] = checks
    games = pd.concat(games, ignore_index=True)
    first = ["analysis", "marker", "subset", "game_id"]
    games = games[
        [c for c in first if c in games] + [c for c in games if c not in first]
    ]
    write_csv(out / "by_game.csv", games)
    if "C" in chosen:
        pf.style()
        fig = pf.opposed(within, opposition, games, pf.EN)
        fig.savefig(out / "diagnostic.pdf")
        fig.savefig(out / "diagnostic.png")
        plt.close(fig)
    record["run"] = section
    write_json(out / "audit.json", record)
    print(f"结果写入 {out}")


def main() -> None:
    args = parse_args()
    torch.set_num_threads(6)
    out = output_dir(args.name)
    if args.command == "audit":
        audit(args, out)
    else:
        run(args, out)


if __name__ == "__main__":
    main()
