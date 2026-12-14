"""
Confusion matrices for the domain experiment.

Reads the predictions saved by run_domain_experiment.py:
    <exp_dir>/<source>/fold_XX/val_predictions.csv    (internal evaluation)
    <exp_dir>/<source>/cross_eval/<target>.csv        (cross evaluation)

Outputs:
    <exp_dir>/confusion/<source>_on_<target>.png
    <exp_dir>/confusion/confusion_summary.csv
"""
import os
import argparse

import numpy as np
import pandas as pd
import sklearn.metrics as sk_metrics
import matplotlib.pyplot as plt
import seaborn as sns

# TODO: confirm that labels 0/1 map to these names in BOTH datasets
CLASS_NAMES = ["Cargo", "Support"]
SUB_EXPERIMENTS = ["iara", "iemanja"]
N_FOLDS = 10


def load_predictions(exp_dir, source, target):
    """Return a list of (targets, predictions), one per fold."""
    source_dir = os.path.join(exp_dir, source)

    if source == target:
        pairs = []
        for fold in range(N_FOLDS):
            df = pd.read_csv(os.path.join(source_dir, f"fold_{fold:02d}",
                                          "val_predictions.csv"))
            pairs.append((df["target"].to_numpy(), df["predict"].to_numpy()))
        return pairs

    df = pd.read_csv(os.path.join(source_dir, "cross_eval", f"{target}.csv"))
    targets = df["target"].to_numpy()
    return [(targets, df[f"fold_{fold:02d}_pred"].to_numpy())
            for fold in range(N_FOLDS)]


def save_heatmap(mean_cm, std_cm, filename):
    annot = np.empty_like(mean_cm, dtype=object)
    for idx, m in np.ndenumerate(mean_cm):
        annot[idx] = f"{m * 100:.1f}%\n± {std_cm[idx] * 100:.1f}%"

    f = 0.65
    fig, ax = plt.subplots(figsize=(7 * f, 6 * f))
    sns.heatmap(
        mean_cm, annot=annot, fmt="", ax=ax, square=True, linewidths=0.5,
        cmap="Blues", vmin=0.0, vmax=1.0,
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        annot_kws={"fontsize": 12, "linespacing": 1.15},
        cbar_kws={"format": lambda x, _: f"{x * 100:.0f}%", "shrink": 0.75},
    )
    ax.set_xlabel("Predicted", fontsize=16, labelpad=10)
    ax.set_ylabel("True", fontsize=16, labelpad=10)
    ax.tick_params(axis="both", labelsize=13, rotation=0)

    fig.tight_layout()
    fig.savefig(filename, dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Domain experiment confusion matrices.")
    parser.add_argument("--exp-dir", default="./results/domain_experiment")
    args = parser.parse_args()

    out_dir = os.path.join(args.exp_dir, "confusion")
    os.makedirs(out_dir, exist_ok=True)

    labels = list(range(len(CLASS_NAMES)))
    rows = []

    for source in SUB_EXPERIMENTS:
        for target in SUB_EXPERIMENTS:

            pairs = load_predictions(args.exp_dir, source, target)

            # Row-normalized: each row = recall of that true class
            cms = np.stack([
                sk_metrics.confusion_matrix(t, p, labels=labels, normalize="true")
                for t, p in pairs
            ])
            counts = sum(sk_metrics.confusion_matrix(t, p, labels=labels)
                         for t, p in pairs)

            mean_cm = cms.mean(axis=0)
            std_cm = cms.std(axis=0, ddof=1)   # same as pandas .std() in the paper

            save_heatmap(mean_cm, std_cm,
                         os.path.join(out_dir, f"{source}_on_{target}.png"))

            for i, true_name in enumerate(CLASS_NAMES):
                for j, pred_name in enumerate(CLASS_NAMES):
                    rows.append({
                        "trained_on": source,
                        "evaluated_on": target,
                        "true": true_name,
                        "predicted": pred_name,
                        "rate_mean": round(mean_cm[i, j], 4),
                        "rate_std": round(std_cm[i, j], 4),
                        "count_sum_over_folds": int(counts[i, j]),
                    })

            print(f"\n{source} -> {target}")
            print(pd.DataFrame(mean_cm, index=CLASS_NAMES, columns=CLASS_NAMES)
                  .map(lambda x: f"{x * 100:.1f}%"))

    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "confusion_summary.csv"), index=False)


if __name__ == "__main__":
    main()
