#!/usr/bin/env python3
"""Plot validation-set calibration for five frozen pneumonia classifiers.

Reads saved validation_predictions.csv files; does NOT load, train, or modify models.
Does NOT access the held-out test set.

Run from anywhere:
  python Capstone/scripts/plot_pneumonia_calibration.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

DEFAULT_ROOT = Path("/nfs/turbo/si-acastel/mimic-project")
SOURCES = {
    "EHR-only XGBoost": ("xgboost_pneumonia", "predicted_probability"),
    "Image-only ResNet-18": ("resnet_pneumonia", "predicted_probability"),
    "Simple late fusion": ("late_fusion_pneumonia", "p_fused"),
    "Early fusion": ("early_fusion_pneumonia", "predicted_probability"),
    "Tri-branch neural fusion": ("tri_branch_pneumonia", "predicted_probability"),
}
EXPECTED_STUDIES = 1504


def read_predictions(root):
    combined = None
    for index, (name, (folder, prob_col)) in enumerate(SOURCES.items()):
        path = root / "Capstone/results" / folder / "validation_predictions.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing predictions: {path}")
        df = pd.read_csv(path)
        required = {"study_id", "subject_id", "pneumonia_label", prob_col}
        if "split" in df.columns:
            if not df["split"].eq("val").all():
                raise ValueError(f"{path} contains non-validation rows")
        if not required.issubset(df.columns):
            raise ValueError(f"{path}: missing columns {sorted(required - set(df.columns))}")
        if df["study_id"].isna().any() or df["study_id"].duplicated().any():
            raise ValueError(f"{path}: null or duplicate study_id")
        if len(df) != EXPECTED_STUDIES:
            raise ValueError(f"{path}: expected {EXPECTED_STUDIES} rows, found {len(df)}")
        if not df["pneumonia_label"].isin([0, 1]).all():
            raise ValueError(f"{path}: labels must be 0 or 1")
        p = pd.to_numeric(df[prob_col], errors="raise")
        if not np.isfinite(p).all() or not p.between(0, 1).all():
            raise ValueError(f"{path}: invalid predicted probabilities")
        subset = df[["study_id", "subject_id", "pneumonia_label"]].copy()
        subset[name] = p.to_numpy(dtype=float)
        if combined is None:
            combined = subset
        else:
            combined = combined.merge(
                subset, on="study_id", how="inner", validate="one_to_one",
                suffixes=("", "_other"))
            if len(combined) != EXPECTED_STUDIES:
                raise ValueError(f"Study cohort differs for {name}")
            for field in ["subject_id", "pneumonia_label"]:
                if not combined[field].equals(combined[field + "_other"]):
                    raise ValueError(f"Patient/label mismatch for {name}: {field}")
                combined = combined.drop(columns=field + "_other")
        print(f"Loaded {name}: {len(df)} validation predictions from {path}", flush=True)
    return combined


def calibration_table(y, p, n_bins):
    # Fixed-width bins; last bin includes probability exactly 1.
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.minimum(np.searchsorted(edges, p, side="right") - 1, n_bins - 1)
    rows = []
    for k in range(n_bins):
        mask = bin_ids == k
        count = int(mask.sum())
        rows.append({
            "bin": k + 1, "bin_lower": float(edges[k]),
            "bin_upper": float(edges[k + 1]), "count": count,
            "mean_predicted_probability": float(p[mask].mean()) if count else np.nan,
            "observed_positive_fraction": float(y[mask].mean()) if count else np.nan,
        })
    table = pd.DataFrame(rows)
    occupied = table.loc[table["count"] > 0]
    ece = float(np.sum(
        (occupied["count"].to_numpy() / len(y))
        * np.abs(occupied["observed_positive_fraction"].to_numpy()
                 - occupied["mean_predicted_probability"].to_numpy())
    ))
    return table, ece


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args()
    if not 2 <= args.bins <= 30:
        parser.error("--bins must be between 2 and 30")
    root = args.root
    out = root / "Capstone/results/pneumonia_calibration"
    out.mkdir(parents=True, exist_ok=True)
    frame = read_predictions(root)
    y = frame["pneumonia_label"].to_numpy(dtype=int)

    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    ax.plot([0, 1], [0, 1], "--", color="black", alpha=0.65,
            linewidth=1.5, label="Perfect calibration")
    records = []
    for name in SOURCES:
        p = frame[name].to_numpy(dtype=float)
        table, ece = calibration_table(y, p, args.bins)
        table.insert(0, "model", name)
        records.append(table)
        visible = table.loc[table["count"] > 0]
        ax.plot(visible["mean_predicted_probability"],
                visible["observed_positive_fraction"],
                marker="o", markersize=5, linewidth=1.8,
                label=f"{name} (Brier={brier_score_loss(y, p):.3f})")
        print(f"{name}: Brier={brier_score_loss(y,p):.5f}; "
              f"ECE={ece:.5f}; nonempty bins={len(visible)}/{args.bins}",
              flush=True)

    ax.set(xlim=(0, 1), ylim=(0, 1),
           xlabel="Mean predicted probability of pneumonia",
           ylabel="Observed fraction labeled pneumonia",
           title="Pneumonia diagnosis: validation-set calibration")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.95)
    fig.text(0.5, 0.015,
             f"Same {len(frame):,} validation studies for all five models. "
             f"{args.bins} equal-width probability bins; empty bins omitted.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    for extension in ("png", "pdf"):
        fig.savefig(out / f"validation_calibration_five_models.{extension}",
                    dpi=220, bbox_inches="tight")
    plt.close(fig)

    pd.concat(records, ignore_index=True).to_csv(
        out / "validation_calibration_bins.csv", index=False)
    summary = []
    for name in SOURCES:
        p = frame[name].to_numpy(dtype=float)
        _, ece = calibration_table(y, p, args.bins)
        summary.append({"model": name, "n_studies": len(y),
                        "prevalence": float(y.mean()),
                        "brier_score": float(brier_score_loss(y, p)),
                        "ece_equal_width": ece})
    pd.DataFrame(summary).to_csv(out / "validation_calibration_metrics.csv",
                                 index=False)
    print(f"Saved calibration figure and tables to {out}", flush=True)
    print("No model training or test-set access occurred.", flush=True)


if __name__ == "__main__":
    main()
