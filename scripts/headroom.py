"""Stage 1: cosine top-k evidence recall vs k, per category (where is there room to win?)."""
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from memmax.config import Config
from memmax.data.locomo import CATEGORY_NAMES
from memmax.pipeline import prepare
from memmax.weights import query_weights

KS = [1, 2, 3, 5, 10, 15, 20, 30, 50]


def main():
    logging.basicConfig(level=logging.INFO)
    cfg = Config.load("configs/primary.yaml")
    prep = prepare(cfg)
    rows = []
    for conv, E, Qe in zip(prep.convs, prep.E, prep.Qe):
        order = np.argsort(-query_weights(Qe, E, 1.0, "none"), axis=1)
        for qi, q in enumerate(conv.questions):
            gold = np.asarray(q["evidence"])
            for k in KS:
                hit = np.isin(gold, order[qi, :k])
                rows.append({"category": CATEGORY_NAMES[q["category"]], "k": k,
                             "recall": hit.mean(), "full_hit": float(hit.all())})
    df = pd.DataFrame(rows)
    t = pd.concat([df, df.assign(category="all")]).groupby(["k", "category"]).recall.mean().unstack()
    out = Path(cfg.results_dir) / "headroom"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "topk_recall.csv")
    print(t.round(3))

    fig, ax = plt.subplots(figsize=(6, 4))
    for c in t.columns:
        ax.plot(t.index, t[c], marker="o", label=c, lw=2.5 if c == "all" else 1.5)
    ax.axhspan(0.3, 0.8, color="0.9", zorder=0, label="headroom band")
    ax.set(xscale="log", xlabel="k", ylabel="evidence recall", title="Cosine top-k recall on LoCoMo")
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "topk_recall.png", dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
