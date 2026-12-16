"""Diplomacy 上的个人历史截断（实验 A）与社会输入的增量预测（实验 B）。

只用 forms20。audit 核对输入并把逐条 M1 与机制比较存档的预测对照；
smoke 只在整局留出的第一折上跑通两项实验；run-a、run-b 在整局留出
和留未来两种方案上完成实验 A、B。子命令写入同一结果目录，
checks.json 与 manifest.json 按子命令分节，run.log 追加每一步的记录。
报告与图由 ``history_social_figures.py`` 生成。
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

import numpy as np
import pandas as pd
import torch

from _output import OUTPUTS, output_dir, read_csv, write_csv, write_json
from beyond_the_dyad.cognitive import history, social, windows
from beyond_the_dyad.cognitive import history_social as hs
from beyond_the_dyad.cognitive.mechanisms import EPS, KAPPA0
from beyond_the_dyad.diplomacy import DATA_DIR


def stored_m1(reference: Path, scheme: str) -> np.ndarray:
    """机制比较存档的逐条 M1 预测，行与 ``windows`` 的目标一致。"""
    path = reference / "predictions" / f"{scheme}__M1.npz"
    return np.load(path)["mean"].astype(float)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "command", choices=("audit", "smoke", "run-a", "run-b")
    )
    parser.add_argument("--name", default="history_social")
    parser.add_argument("--seed", type=int, default=history.SEED)
    parser.add_argument("--schemes", nargs="*", default=list(windows.SCHEMES))
    parser.add_argument(
        "--reference",
        type=Path,
        default=OUTPUTS / "mechanisms_forms20",
        help="机制比较（forms20）的结果目录，用于核对逐条 M1",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def update(path: Path, section: str, value) -> None:
    data = (
        json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    )
    data[section] = value
    write_json(path, data)


def manifest(s: hs.Data, args) -> dict:
    root = Path(__file__).resolve().parents[1]

    def git(*a):
        return subprocess.run(
            ["git", *a],
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout.strip()

    return {
        "command": " ".join(
            ["uv run python scripts/history_social.py", *sys.argv[1:]]
        ),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "code": {
            "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": args.device,
            "gpu": torch.cuda.get_device_name()
            if args.device == "cuda"
            else None,
        },
        "inputs": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(DATA_DIR.glob("*.jsonl"))
        },
        "forms20_values_sha256": hashlib.sha256(
            np.nan_to_num(s.values, nan=-1.0).tobytes()
        ).hexdigest(),
        "objects": {
            "事件表": "diplomacy.Processor().load()："
            "game_id、absolute_message_index（局内序号，与 game_id "
            "组成唯一键）、speakers、receivers、years、seasons",
            "风格表": "forms.matrix(forms.extract(messages))：values = c/n、"
            "value_valid、opportunities；二元项按名称取 "
            + "、".join(hs.BINARY),
            "个人时间线": "history.timeline：玩家为 (game_id, 国家)，"
            "发送按局内序号",
            "目标索引": "windows.windows().targets："
            "row、player、block、primary、to_source",
            "折": "windows.folds：leave_game_out 12 折、"
            "leave_future_out 1 折；"
            "μ 与尺度取自拟合或重拟合一侧的全部消息",
        },
        "config": {
            "seed": args.seed,
            "seeds": {
                "matching": args.seed + 1,
                "bootstrap": args.seed + 2,
                "replay": f"{args.seed} + 3 + d",
                "signal": f"{args.seed} + 1000 × (λ* 序号 + 1) + 折序号",
            },
            "schemes": args.schemes,
            "warmup": [
                windows.WARMUP_SENDS,
                windows.WARMUP_RECEIPTS,
                windows.SOURCE_RECEIPTS,
            ],
            "reference": windows.REFERENCE,
            "block": windows.BLOCK,
            "kappa_own": KAPPA0,
            "kappa_source": social.KAPPA_SOURCE,
            "clip": EPS,
            "window": history.WINDOW,
            "gaps": history.GAPS,
            "replay_draws": history.REPLAY_DRAWS,
            "lambda_grid": social.LAMBDAS,
            "tie_tol": social.TIE,
            "min_C": social.MIN_SOURCE,
            "nearest_C": social.NEAREST,
            "matching_draws": social.MATCH_DRAWS,
            "bootstrap_draws": history.BOOTSTRAP_DRAWS,
            "signal_lambdas": social.SIGNAL,
            "signal_reps": social.SIGNAL_REPS,
            "composition_slack": history.SLACK,
        },
    }


def write_a(out: Path, results) -> None:
    write_csv(
        out / "contrasts_A.csv", [r for x in results for r in x["contrasts"]]
    )
    write_csv(
        out / "scores_by_game_A.csv",
        pd.concat([g for x in results for g in x["games"]], ignore_index=True),
    )
    write_csv(
        out / "behavior_A.csv", [r for x in results for r in x["behavior"]]
    )
    write_csv(
        out / "blocks_A.csv",
        pd.concat(
            [x["blocks"].assign(scheme=x["scheme"]) for x in results],
            ignore_index=True,
        ),
    )
    write_csv(out / "replay_A.csv", [r for x in results for r in x["replay"]])
    write_csv(
        out / "predictions_A.csv.gz",
        pd.concat(
            [p for x in results for p in x["predictions"]], ignore_index=True
        ),
    )


def write_b(out: Path, results) -> None:
    write_csv(
        out / "contrasts_B.csv", [r for x in results for r in x["contrasts"]]
    )
    write_csv(
        out / "scores_by_game_B.csv",
        pd.concat([g for x in results for g in x["games"]], ignore_index=True),
    )
    write_csv(
        out / "behavior_B.csv", [r for x in results for r in x["behavior"]]
    )
    write_csv(
        out / "fit_B.csv",
        pd.concat([f for x in results for f in x["fits"]], ignore_index=True),
    )
    write_csv(
        out / "lambdas_B.csv", [r for x in results for r in x["lambdas"]]
    )
    write_csv(
        out / "matching_B.csv.gz",
        pd.concat([x["matching"] for x in results], ignore_index=True),
    )
    write_csv(
        out / "matching_groups_B.csv",
        pd.concat([x["matching_groups"] for x in results], ignore_index=True),
    )
    write_csv(
        out / "matching_coverage_B.csv", [x["coverage"] for x in results]
    )
    write_csv(
        out / "relation_B.csv", [r for x in results for r in x["relation"]]
    )
    write_csv(
        out / "signal_B.csv",
        pd.concat(
            [f for x in results for f in x["signal"]], ignore_index=True
        ),
    )
    write_csv(
        out / "predictions_B.csv.gz",
        pd.concat(
            [p for x in results for p in x["predictions"]], ignore_index=True
        ),
    )


def run(s: hs.Data, args, out: Path, which: str, schemes, limit, log) -> None:
    results, checks = [], {}
    for scheme in schemes:
        folds = windows.folds(s.messages, s.win, scheme)[:limit]
        start = time.time()
        if which == "A":
            r = hs.experiment_a(s, scheme, folds, args.seed, args.device, log)
        else:
            r = hs.experiment_b(s, scheme, folds, args.seed, args.device, log)
            stored = stored_m1(args.reference, scheme)[:, s.binary]
            r["checks"]["b0_equals_stored_m1"] = float(
                np.abs(r["b0"] - stored)[r["tested"]].max()
            )
        r["scheme"] = scheme
        checks[scheme] = r["checks"]
        results.append(r)
        log(f"{scheme} {which}: {time.time() - start:.0f} s")
    (write_a if which == "A" else write_b)(out, results)
    update(out / "checks.json", which, checks)


def main() -> None:
    args = parse_args()
    out = output_dir(args.name)
    torch.set_num_threads(6)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5)

    def log(text):
        line = f"{time.strftime('%H:%M:%S')} {text}"
        print(line, flush=True)
        with open(out / "run.log", "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")

    log(f"开始 {args.command}")
    s = hs.load()
    update(out / "manifest.json", args.command, manifest(s, args))
    if args.command == "audit":
        stored = {k: stored_m1(args.reference, k) for k in windows.SCHEMES}
        scores = read_csv(args.reference / "scores.csv")
        result = hs.audit(s, stored, scores)
        update(out / "checks.json", "audit", result)
        log(f"核对完成：{json.dumps(result['m1'], ensure_ascii=False)}")
    elif args.command == "smoke":
        smoke = output_dir(f"{args.name}/smoke")
        for which in ("A", "B"):
            run(s, args, smoke, which, ["leave_game_out"], 1, log)
    else:
        which = "A" if args.command == "run-a" else "B"
        run(s, args, out, which, args.schemes, None, log)
    log(f"结束 {args.command}，结果写入 {out}")


if __name__ == "__main__":
    main()
