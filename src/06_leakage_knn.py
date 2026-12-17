"""Step 6: Leakage experiment. The same KNN model is evaluated twice on the
2005–2019 period (the test period is not used):

  random split : 75% / 25% of the rows drawn at random (the WRONG way)
  time split   : train 2005–2015, evaluate 2016–2019 (the right way)

With a random split, a row from week t+1 of an aftershock sequence can be in the
training set while the almost identical row from week t is in the evaluation set,
so the model is partly evaluated on what it has already seen. The score gap
shows how much a random split inflates the apparent skill.

Both splits are run for a range of k. PR-AUC is also reported divided by the event
rate, because the two evaluation sets have different event rates.

Result on this data: for small k (models that memorise individual rows) the random
split inflates PR-AUC by up to ~50%; for large k the gap disappears, and BSS and
ROC-AUC barely differ at any k. The effect is modest because features use only the
past and the target windows of neighbouring weeks do not overlap. Note that the two
evaluation sets also cover different years, so part of any gap is period drift.

Outputs:
  results/leakage_knn.csv
  results/figures/07_leakage_knn.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR, SEED
from evaluation import (FEATURES, evaluate, fit_climatology, predict_climatology,
                        time_split)
from models import knn, predict

K_GRID = [1, 3, 5, 10, 25, 50, 100, 200]


def score(train, held_out, k):
    model = knn(k).fit(train[FEATURES], train.y)
    p_clim = predict_climatology(fit_climatology(train), held_out)
    s = evaluate(held_out.y, predict(model, held_out), p_clim)
    # PR-AUC of a random forecast equals the event rate, which differs between the two
    # evaluation sets; the ratio makes them comparable.
    s["pr_auc_lift"] = s["pr_auc"] / s["event_rate"]
    return s


def main():
    table = pd.read_parquet(PROCESSED_DIR / "table.parquet")
    train, valid, _ = time_split(table)
    pool = pd.concat([train, valid])
    is_eval = np.random.default_rng(SEED).random(len(pool)) < 0.25

    rows = []
    for k in K_GRID:
        for split, (tr, ev) in {"random": (pool[~is_eval], pool[is_eval]),
                                "time": (train, valid)}.items():
            rows.append({"k": k, "split": split, **score(tr, ev, k)})
            print(rows[-1]["k"], split, f"BSS={rows[-1]['bss']:.4f} ROC={rows[-1]['roc_auc']:.3f} "
                  f"PR lift={rows[-1]['pr_auc_lift']:.2f}", flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "leakage_knn.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    style = {"random": ("#c0392b", "Random split"), "time": ("#1f5fa8", "Time split")}
    for ax, (metric, label) in zip(axes, [("bss", "Brier skill score"), ("roc_auc", "ROC-AUC"),
                                          ("pr_auc_lift", "PR-AUC / event rate")]):
        for split, (color, name) in style.items():
            r = results[results.split == split]
            ax.plot(r.k, r[metric], "o-", color=color, label=name)
        ax.set_xscale("log")
        ax.set_xlabel("k (number of neighbours)")
        ax.set_title(label)
        ax.grid(alpha=0.3)
    axes[0].set_ylim(-0.3, 0.05)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].legend()
    fig.suptitle("KNN: random split vs time split (2005–2019)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_leakage_knn.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
