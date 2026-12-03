"""汇总多次 ``model_comparison.py --all-folds`` 的结果。

第一个名称是参照（通常是 main）。对其余每次运行，按局比较同一
模型相对基线的增益：增益之差为正，表示这次运行的设置让该模型比
参照多改善了多少。各运行的基线必须相同，例如真实输入与安慰剂
输入；表示或维数不同时，只看各自的增益，不看增益之差。只比较两
次运行都拟合了的模型。

    uv run python scripts/compare_runs.py main placebo_unseen
    uv run python scripts/compare_runs.py \\
        placebo_unseen exposure_and_unseen

结果在 ``outputs/model_comparison/``：``runs.csv`` 汇总每次运行的
按局配对比较，``versus_<参照>.csv`` 是增益之差。
"""

from __future__ import annotations

import argparse

import pandas as pd

from _output import output_dir, write_csv
from beyond_the_dyad.cognitive.fitting import paired_by_game

NAME = "model_comparison"
ADAPTIVE = ("partner_only", "fully_pooled", "hierarchical")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="+", help="结果目录名，第一个是参照")
    args = parser.parse_args()

    out = output_dir(NAME)
    runs, tables = [], {}
    for name in args.names:
        folder = out / name
        contrasts = pd.read_csv(folder / "contrasts.csv")
        runs.append(contrasts.assign(run=name))
        tables[name] = pd.read_csv(folder / "leave_one_game_out.csv")
    write_csv(out / "runs.csv", pd.concat(runs, ignore_index=True))

    reference, *others = args.names
    rows = []
    for name in others:
        pair = pd.concat(
            [
                tables[reference].assign(run="reference"),
                tables[name].assign(run="run"),
            ]
        )
        fitted = set(tables[reference]["model"]) & set(tables[name]["model"])
        for model in (m for m in ADAPTIVE if m in fitted):
            result = paired_by_game(
                pair.query("model == @model").assign(model=lambda t: t["run"]),
                "run",
                "reference",
                column="delta_log_score_vs_baseline",
            )
            rows.append({"run": name} | result | {"model": model})
    if rows:
        versus = pd.DataFrame(rows).drop(columns=["reference"])
        write_csv(out / f"versus_{reference}.csv", versus)
        columns = ["run", "model", "mean", "lower_95", "upper_95"]
        columns += ["games_positive", "p_sign_flip"]
        print(f"相对 {reference} 的增益之差：")
        print(versus[columns].to_string(index=False))
    print(f"结果在 {out}")


if __name__ == "__main__":
    main()
