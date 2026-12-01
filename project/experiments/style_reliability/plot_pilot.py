"""Plot descriptive measurement diagnostics with the existing workspace matplotlib."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".cache/style-probe/reliability-001/mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    source=ROOT/"project/results/style_reliability_001"
    summary=json.loads((source/"reliability_summary.json").read_text())
    nuisance=json.loads((source/"nuisance_summary.json").read_text())
    matched=summary["matched_cohorts"]["cells_ge_20"]
    out=ROOT/"project/docs/assets/style-reliability/pilot-001";out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,2,figsize=(12.5,8.5))
    colors={"cisr":"#2563a6","styledistance":"#c36b2d"}
    ax=axes[0,0]
    for fid,label,color in [("F07","F07 request candidates","#b94b55"),("F12","F12 contraction opportunities","#287e77"),("F17","F17 first-person I opportunities","#7662ab")]:
        values=[]
        for k in (1,5,10,20):
            row=next(r for r in matched[str(k)]["baseline"] if r["feature_id"]==fid)
            values.append(100*row["valid_blocks"]/74)
        ax.plot([1,5,10,20],values,marker="o",label=label,color=color)
    ax.set(title="A  Opportunity coverage in the same 74 cells",xlabel="Messages in each block",ylabel="Blocks with an opportunity (%)",xticks=[1,5,10,20],ylim=(0,105))
    ax.legend(fontsize=8,loc="lower right");ax.grid(alpha=.18)
    ax=axes[0,1]
    for method,color in colors.items():
        y=[matched[str(k)]["embeddings"][method]["equal_game_mean_of_medians"]["split_distance_centered"] for k in (5,10,20)]
        ax.plot([5,10,20],y,marker="o",color=color,label=method)
    ax.set(title="B  Split discrepancy decreases with more messages",xlabel="Messages in each block",ylabel="Centered centroid cosine distance",xticks=[5,10,20],ylim=(0,.75))
    ax.legend();ax.grid(alpha=.18)
    ax=axes[1,0];x=np.arange(2);width=.33
    own=[];other=[]
    for method in colors:
        m=matched['20']["embeddings"][method]["paired_reference_equal_game_macro"]
        own.append(m["split_distance_centered"]);other.append(m["reference_distance_centered"])
    ax.bar(x-width/2,own,width,label="Same-cell halves",color="#32918a")
    ax.bar(x+width/2,other,width,label="Different-sender reference",color="#d7aa55")
    ax.set(title="C  Same-phase/length-matched reference (69 cells)",ylabel="Centered centroid cosine distance",xticks=x,xticklabels=list(colors),ylim=(0,1.1))
    ax.legend(fontsize=9);ax.grid(axis="y",alpha=.18)
    ax=axes[1,1];labels=["Length","Phase","Task-word proxies"];x=np.arange(3);width=.34
    for i,(method,color) in enumerate(colors.items()):
        m=nuisance["embeddings"][method]
        y=[100*m[k] for k in ("incremental_length_R2","incremental_phase_R2","incremental_content_proxy_R2")]
        ax.bar(x+(i-.5)*width,y,width,label=method,color=color)
    ax.set(title="D  Observed covariates retain incremental association",ylabel="Incremental in-sample variance (%)",xticks=x,xticklabels=labels)
    ax.legend();ax.grid(axis="y",alpha=.18)
    fig.suptitle("Real-message measurement pilot: games 1 and 2, 5,920 messages",fontsize=15,y=.98)
    fig.text(.5,.012,"Descriptive diagnostics only. Distances are interpreted within each representation; centering is a sensitivity check.\nNested blocks and random partitions are dependent; no influence or causal effect is estimated.",ha="center",fontsize=9,color="#444444")
    fig.tight_layout(rect=(0,.065,1,.95))
    fig.savefig(out/"overview.png",dpi=170)
    fig.savefig(out/"overview.svg")
    print(out/"overview.png")


if __name__=="__main__":main()
