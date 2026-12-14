"""
Cross-domain diagnostics: IEMANJA-trained classifiers evaluated on IARA subsets.

Requires run_domain_experiment.py to have been executed first
(IEMANJA models are loaded, not retrained).

Outputs:
    <exp_dir>/iemanja/cross_eval/<target>.csv        (predictions per fold)
    <exp_dir>/iara_subset_analysis.csv / .tex         (summary table)
"""
import os
import argparse

import numpy as np
import pandas as pd
import torch
import sklearn.metrics as sk_metrics

import lps_ml.utils.general as ml_utils
import lps_ml.datasets as ml_db
import lps_ml.datasets.iara as ml_iara

import acoustic_simulator.default as as_default
import acoustic_simulator.domain_experiment as as_exp
import acoustic_simulator.trainer as as_trn
import acoustic_simulator.evaluator as as_eval

DC = ml_iara.DataCollection
CSC = ml_iara.CargoShipClassifier

CARGO_LABEL = 1

TARGETS = {
    "iara_OS":    ("IARA-OS", DC.OS, CSC.SIMILAR),
    "iara_A":  ("IARA-A",  DC.A, CSC.SIMILAR),
    "iara_B":  ("IARA-B", DC.B, CSC.SIMILAR),
    "iara_C":  ("IARA-C",   DC.C, CSC.SIMILAR),
    "iara_D":  ("IARA-D",  DC.D, CSC.SIMILAR),
    "iara_cpa-in":  ("IARA-cpa-in",   DC.OS_CPA_IN, CSC.SIMILAR),
    "iara_cpa-out":  ("IARA-cpa-out",  DC.OS_CPA_OUT, CSC.SIMILAR),
}


def build_iara(file_processor, cv, collection, ship_selector):
    return ml_db.IARA(
        file_processor=file_processor,
        data_collection=collection,
        cv=cv,
        selection=ship_selector.as_selector(),
    )


def _n_recordings(dm):
    try:
        return len(dm.to_df())
    except Exception:  # pylint: disable=broad-except
        return np.nan


def summarize(cross_eval_dir, name, label, n_recordings, n_folds):

    df = pd.read_csv(os.path.join(cross_eval_dir, f"{name}.csv"))
    targets = df["target"].to_numpy()

    acc, f1, rec = [], [], []
    for fold in range(n_folds):
        pred = df[f"fold_{fold:02d}_pred"].to_numpy()
        acc.append(sk_metrics.accuracy_score(targets, pred))
        f1.append(sk_metrics.f1_score(targets, pred, average="macro", zero_division=0))
        rec.append(sk_metrics.recall_score(targets, pred, average="macro", zero_division=0))

    cargo_share = float(np.mean(targets == CARGO_LABEL))

    def fmt(values):
        return f"{np.mean(values) * 100:.1f} ± {np.std(values, ddof=1) * 100:.1f}"

    return {
        "Subset": label,
        "Recordings": n_recordings,
        "Windows": len(targets),
        "Cargo (%)": f"{cargo_share * 100:.1f}",
        "Majority (%)": f"{max(cargo_share, 1 - cargo_share) * 100:.1f}",
        "Accuracy (%)": fmt(acc),
        "F1 (%)": fmt(f1),
        "Recall (%)": fmt(rec),
    }


def _main():
    parser = argparse.ArgumentParser(description="IEMANJA -> IARA subset analysis.")
    as_trn.Trainer.add_args(parser, default_output_dir="./results/domain_experiment")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("medium")
    ml_utils.set_seed()

    exp = as_exp.DomainExperiment()
    file_processor = as_default.get_file_processor()
    cv = as_default.get_cv()

    source_name = "iemanja"
    trainer = as_trn.Trainer(args, os.path.join(args.output_dir, source_name))
    checkpoints = trainer.train(exp.build_iemanja())
    evaluator = as_eval.Evaluator(trainer=trainer, checkpoints=checkpoints)

    cross_eval_dir = os.path.join(trainer.base_dir, "cross_eval")
    rows = []

    for name, (label, collection, ship_selector) in TARGETS.items():

        print(ml_utils.format_header(60, f"{source_name} -> {label}"))

        dm = build_iara(file_processor, cv, collection, ship_selector)

        evaluator.cross_evaluate_target(target_dm=dm, target_name=name)

        rows.append(summarize(cross_eval_dir, name, label,
                              n_recordings=_n_recordings(dm),
                              n_folds=len(checkpoints)))

    table = pd.DataFrame(rows)
    print()
    print(table.to_string(index=False))

    output_dir = os.path.join(args.output_dir,"subset_analysis")
    os.makedirs(output_dir, exist_ok=True)
    out_csv = os.path.join(output_dir, "subset_analysis.csv")
    table.to_csv(out_csv, index=False)
    table.to_latex(os.path.join(output_dir, "subset_analysis.tex"),
                   index=False, escape=True)
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    _main()
