#!/usr/bin/env python3
"""Fixed-weight late fusion of ResNet50 and XGBoost study-level OOF predictions.

No models are trained here. This script combines existing out-of-fold (OOF)
predictions using a pre-specified weight. The official test set is not used.
Expanded EHR is used by default. Match --feature-set and --config to the
XGBoost run. --ehr-dir is the EHR training output root.

Examples:
  python late_fusion.py --outcome pneumonia \
    --image-dir outputs/resnet50_pneumonia \
    --ehr-dir outputs/xgboost_pneumonia \
    --config tuned --output-dir outputs/late_fusion_pneumonia

  python late_fusion.py --outcome pneumothorax \
    --image-dir outputs/resnet50_pneumothorax \
    --ehr-dir outputs/xgboost_pneumothorax \
    --config baseline --image-weight 0.5 \
    --output-dir outputs/late_fusion_pneumothorax


Mortality example (note no hyperparameter tuning has been done for mortality yet, so the baseline config is used):
    python late_fusion.py \
        --outcome mortality_48h \
        --image-dir outputs/image_only/mortality_48h \
        --ehr-dir outputs/xgboost_mortality_48h \
        --config baseline \
        --image-weight 0.5 \
        --output-dir outputs/late_fusion_mortality_48h
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

KEYS = ["subject_id", "study_id"]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcome", choices=["pneumonia", "pneumothorax", "mortality_48h"], required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--ehr-dir", type=Path, required=True,
                        help="EHR output root passed to train_ehr_only.py")
    parser.add_argument("--feature-set", choices=["original", "missingness", "expanded"], default="expanded")
    parser.add_argument("--config", choices=["baseline", "tuned", "regularized"])
    parser.add_argument("--image-weight", type=float, default=0.5,
                        help="Pre-specified weight for image probabilities, between 0 and 1")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args()
    args.config = args.config or ("baseline" if args.outcome == "mortality_48h" else "tuned")
    if args.outcome == "mortality_48h" and args.config == "tuned":
        parser.error("Mortality supports baseline or regularized parameters")
    return args


def load_predictions(path: Path, modality: str, outcome: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    required = set(KEYS + ["fold", "y_true", "y_prob"]) if modality == "image" else set(KEYS + ["cv_fold", "y_true", "y_prob"])
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError(f"{path}: null or duplicated study identifiers")
    if not frame["y_true"].isin([0, 1]).all():
        raise ValueError(f"{path}: labels must be binary")
    probs = pd.to_numeric(frame["y_prob"], errors="coerce")
    if probs.isna().any() or not np.isfinite(probs).all() or not probs.between(0, 1).all():
        raise ValueError(f"{path}: probabilities must be finite and within [0, 1]")
    fold_col = "fold" if modality == "image" else "cv_fold"
    if frame[fold_col].isna().any() or not (frame[fold_col] == frame[fold_col].astype(int)).all():
        raise ValueError(f"{path}: fold values must be integers")
    if "split" in frame.columns and frame["split"].eq("test").any():
        raise ValueError(f"{path}: test rows are not permitted in OOF fusion")
    if "outcome" in frame.columns and not frame["outcome"].eq(outcome).all():
        raise ValueError(f"{path}: unexpected outcome values")
    result = frame[KEYS + [fold_col, "y_true", "y_prob"]].copy()
    result = result.rename(columns={fold_col: "fold", "y_true": f"y_true_{modality}",
                                    "y_prob": f"{modality}_prob"})
    result["fold"] = result["fold"].astype(int)
    return result


def score(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    return {
        "n_studies": int(len(y)),
        "prevalence": float(y.mean()),
        "auroc": float(roc_auc_score(y, p)) if np.unique(y).size == 2 else None,
        "auprc": float(average_precision_score(y, p)) if np.unique(y).size == 2 else None,
        "logloss": float(log_loss(y, p, labels=[0, 1])),
    }


def main():
    args = arguments()
    if not 0 <= args.image_weight <= 1:
        raise ValueError("--image-weight must be between 0 and 1")
    if args.n_folds < 2:
        raise ValueError("--n-folds must be at least 2")

    image_path = args.image_dir / "oof_study_predictions.csv"
    ehr_dir = args.ehr_dir if args.feature_set == "original" else args.ehr_dir / args.feature_set
    ehr_path = ehr_dir / args.config / "oof_study_predictions.csv"
    image = load_predictions(image_path, "image", args.outcome)
    ehr = load_predictions(ehr_path, "ehr", args.outcome)

    joined = image.merge(ehr, on=KEYS, how="outer", validate="one_to_one",
                         suffixes=("_image", "_ehr"), indicator=True)
    unmatched = joined["_merge"].ne("both")
    if unmatched.any():
        counts = joined.loc[unmatched, "_merge"].value_counts().to_dict()
        raise ValueError(f"OOF study cohorts differ; cannot compare on unequal cohorts: {counts}")
    if not joined["y_true_image"].eq(joined["y_true_ehr"]).all():
        raise ValueError("Image and EHR labels disagree for one or more studies")
    if not joined["fold_image"].eq(joined["fold_ehr"]).all():
        raise ValueError("Image and EHR fold assignments disagree")
    joined = joined.drop(columns="_merge")
    joined = joined.rename(columns={"y_true_image": "y_true", "fold_image": "fold"})
    joined = joined.drop(columns=["y_true_ehr", "fold_ehr"])
    expected = set(range(args.n_folds))
    actual = set(joined["fold"].unique())
    if actual != expected:
        raise ValueError(f"Expected folds {sorted(expected)}, got {sorted(actual)}")
    if (joined.groupby("subject_id")["fold"].nunique() > 1).any():
        raise ValueError("Patient leakage: a patient appears in multiple folds")

    alpha = args.image_weight
    joined["fused_prob"] = alpha * joined["image_prob"] + (1 - alpha) * joined["ehr_prob"]
    joined = joined.sort_values(KEYS).reset_index(drop=True)
    joined["outcome"] = args.outcome
    joined["ehr_config"] = args.config
    joined["image_weight"] = alpha

    fold_rows = []
    for fold, part in joined.groupby("fold", sort=True):
        row = {"fold": int(fold)}
        for name, col in [("image", "image_prob"), ("ehr", "ehr_prob"), ("late_fusion", "fused_prob")]:
            row.update({f"{name}_{k}": v for k, v in score(part["y_true"], part[col]).items()})
        fold_rows.append(row)
    summary = {
        "outcome": args.outcome,
        "ehr_config": args.config,
        "ehr_feature_set": args.feature_set,
        "image_weight": alpha,
        "ehr_weight": 1 - alpha,
        "fusion_method": "fixed_weight_probability_average",
        "weight_selection": "pre_specified_not_fitted",
        "test_evaluated": False,
        "image_predictions": str(image_path),
        "ehr_predictions": str(ehr_path),
        "n_folds": args.n_folds,
        "pooled_oof_metrics": {
            name: score(joined["y_true"], joined[col])
            for name, col in [("image", "image_prob"), ("ehr", "ehr_prob"), ("late_fusion", "fused_prob")]
        },
        "caution": "OOF comparisons are developmental; tuning weights on these OOF labels requires separate evaluation.",
    }
    output = args.output_dir if args.feature_set == "original" else args.output_dir / args.feature_set
    output /= args.config
    output.mkdir(parents=True, exist_ok=True)
    joined.to_csv(output / "oof_study_predictions.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(output / "fold_metrics.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output), "pooled_oof_metrics": summary["pooled_oof_metrics"]}, indent=2))


if __name__ == "__main__":
    main()
