#!/usr/bin/env python3
"""Train XGBoost on original or expanded EHR with patient-disjoint CV.

Input: multimodal_{outcome}_studies.parquet from the diagnostic or mortality cohort builder. The official test split is never used here.

Examples:
    python train_ehr_only.py --data-dir derived/multimodal --outcome pneumonia \
        --output-dir outputs/xgboost_pneumonia
    python train_ehr_only.py --data-dir derived/multimodal --outcome pneumothorax \
        --output-dir outputs/xgboost_pneumothorax

Expanded EHR is used by default and writes to <output-dir>/expanded/<config>.
Pass --feature-set original for the 32-feature baseline. --config regularized
is available for an explicitly regularized run.

For Mortality (note no hyperparmeter tuning has been done for mortality yet, so the baseline config is used):
    python train_ehr_only.py \
        --data-dir derived/mortality \
        --outcome mortality_48h \
        --config baseline \
        --output-dir outputs/xgboost_mortality_48h
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from build_ehr_features import BASELINE_FEATURES, EHR_FEATURES, expanded_ehr_features

OUTCOMES = ("pneumonia", "pneumothorax", "mortality_48h")
ID_COLS = ("subject_id", "study_id")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()



def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("derived/multimodal"))
    parser.add_argument("--outcome", choices=OUTCOMES, required=True)
    parser.add_argument("--feature-set", choices=("original", "missingness", "expanded"), default="expanded")
    parser.add_argument("--config", choices=("baseline", "tuned", "regularized"),
                        help="Defaults to baseline for mortality and tuned for diagnoses")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    args.config = args.config or ("baseline" if args.outcome == "mortality_48h" else "tuned")
    if args.outcome == "mortality_48h" and args.config == "tuned":
        parser.error("Mortality supports baseline or regularized parameters")
    return args


def load_cohort(path: Path, outcome: str, n_folds: int):
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_parquet(path)
    required = set(ID_COLS) | {"split", "cv_fold", outcome, "anchor_age", "gender"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if frame.duplicated(list(ID_COLS)).any():
        raise ValueError("Expected one EHR record per (subject_id, study_id)")
    if frame[list(ID_COLS)].isna().any().any():
        raise ValueError("Null patient or study identifiers")
    if frame[outcome].isna().any() or not frame[outcome].isin([0, 1]).all():
        raise ValueError(f"{outcome} must contain definite binary labels (0 or 1)")
    if frame["split"].isna().any() or frame["cv_fold"].isna().any():
        raise ValueError("Missing split or fold assignments")
    if not frame["split"].isin(["train", "validate", "test"]).all():
        raise ValueError("Unexpected split names")
    test = frame["split"].eq("test")
    if not (frame.loc[test, "cv_fold"] == -1).all():
        raise ValueError("Official test rows must have cv_fold=-1")
    expected = set(range(n_folds))
    non_test = frame.loc[~test].copy()
    if set(non_test["cv_fold"].astype(int)) != expected or not non_test["cv_fold"].isin(expected).all():
        raise ValueError(f"Non-test rows must use exactly folds {sorted(expected)}")
    if (frame.groupby("subject_id")["cv_fold"].nunique() > 1).any():
        raise ValueError("Patient crosses fold assignments (including test)")
    if (frame.groupby("subject_id")["split"].apply(lambda s: (s == "test").any() and (s != "test").any())).any():
        raise ValueError("Patient appears in both official test and non-test data")
    return non_test.reset_index(drop=True), int(test.sum())


def get_feature_cols(frame, feature_set="expanded"):
    features = {
        "original": BASELINE_FEATURES,
        "missingness": EHR_FEATURES,
    }.get(feature_set)
    if feature_set == "expanded":
        features = expanded_ehr_features(frame)
    if missing := sorted(set(features) - set(frame.columns)):
        raise ValueError(f"Missing expected EHR features: {missing}")
    frame[features] = frame[features].apply(pd.to_numeric, errors="raise").replace([np.inf, -np.inf], np.nan)
    return list(features)


XGB_CONFIGS = {
    "regularized": {
        "n_estimators": 500, "max_depth": 3, "learning_rate": 0.03,
        "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5,
        "min_child_weight": 10, "reg_alpha": 0.1,
    },
    "baseline": {
        "n_estimators": 400, "max_depth": 4, "learning_rate": 0.05,
        "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_lambda": 1.0, "min_child_weight": 1,
    },
    "pneumonia": {
        "n_estimators": 1200, "max_depth": 8, "learning_rate": 0.01,
        "subsample": 0.7, "colsample_bytree": 0.8,
        "reg_lambda": 2.0, "min_child_weight": 1,
    },
    "pneumothorax": {
        "n_estimators": 1000, "max_depth": 8, "learning_rate": 0.05,
        "subsample": 0.6, "colsample_bytree": 0.8,
        "reg_lambda": 0.5, "min_child_weight": 1,
    },
}


def get_xgb_params(outcome, config):
    key = outcome if config == "tuned" else config
    return dict(XGB_CONFIGS[key])


def build_pipeline(outcome, config, seed, n_jobs):
    # Use identical preprocessing for both configurations, as in Milestone II tuning.
    return Pipeline([
        ("prep", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ])),
        ("clf", XGBClassifier(
            **get_xgb_params(outcome, config),
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=seed,
            n_jobs=n_jobs,
        )),
    ])


def metrics(y_true, y_prob):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    return {
        "n": int(len(y_true)),
        "prevalence": float(np.mean(y_true)),
        "auroc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None,
        "auprc": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None,
        "logloss": float(log_loss(y_true, y_prob, labels=[0, 1])),
    }


def main():
    args = parse_args()
    if args.n_folds < 2:
        raise ValueError("--n-folds must be >= 2")
    input_path = args.data_dir / f"multimodal_{args.outcome}_studies.parquet"
    frame, n_test_excluded = load_cohort(input_path, args.outcome, args.n_folds)
    features = get_feature_cols(frame, args.feature_set)
    # Separate baseline and tuned artifacts to prevent accidental overwrites.
    run_dir = args.output_dir
    if args.feature_set != "original":
        run_dir /= args.feature_set
    run_dir /= args.config
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Outcome: {args.outcome}; config: {args.config}; non-test studies: {len(frame)}; "
          f"test studies excluded: {n_test_excluded}; features: {len(features)}", flush=True)
    fold_rows = []
    prediction_parts = []
    for fold in range(args.n_folds):
        is_val = frame["cv_fold"].eq(fold)
        train, val = frame.loc[~is_val], frame.loc[is_val]
        if train.empty or val.empty:
            raise ValueError(f"Fold {fold} has an empty training or validation partition")
        if set(train.subject_id) & set(val.subject_id):
            raise AssertionError(f"Patient leakage in fold {fold}")
        y_train = train[args.outcome].astype(int)
        y_val = val[args.outcome].astype(int)
        if y_train.nunique() != 2:
            raise ValueError(f"Fold {fold} training partition lacks both classes")
        if y_val.nunique() != 2:
            raise ValueError(f"Fold {fold} validation partition lacks both classes; AUROC undefined")
        # Keep the original schema fixed. Expanded runs can have sparse measurements
        # and record the observed subset in each saved fold pipeline.
        all_missing = train[features].columns[train[features].isna().all()].tolist()
        if args.feature_set == "original" and all_missing:
            raise ValueError(f"Fold {fold} has all-missing training features: {all_missing}")
        active = [feature for feature in features if feature not in all_missing]
        if not active:
            raise ValueError(f"Fold {fold} has no observed EHR predictors")

        pipe = build_pipeline(args.outcome, args.config, args.seed, args.n_jobs)
        pipe.fit(train[active], y_train)
        p_train = pipe.predict_proba(train[active])[:, 1]
        p_val = pipe.predict_proba(val[active])[:, 1]
        result = metrics(y_val, p_val)
        result.update({
            "fold": fold,
            "n_features": len(active),
            "n_train": int(len(train)),
            "n_val": int(len(val)),
            "n_train_patients": int(train.subject_id.nunique()),
            "n_val_patients": int(val.subject_id.nunique()),
            "train_logloss": float(log_loss(y_train, p_train, labels=[0, 1])),
        })
        fold_rows.append(result)
        joblib.dump(pipe, run_dir / f"fold_{fold}_model.joblib")

        identifiers = ["subject_id", "study_id", "split", "cv_fold"]
        if "hadm_id" in val.columns:
            identifiers.insert(2, "hadm_id")
        pred = val[identifiers].copy()
        pred["outcome"] = args.outcome
        pred["y_true"] = y_val.to_numpy()
        pred["y_prob"] = p_val
        prediction_parts.append(pred)
        print(f"Fold {fold}: n_train={len(train)}, n_val={len(val)}, "
              f"AUROC={result['auroc']:.4f}, AUPRC={result['auprc']:.4f}", flush=True)

    oof = pd.concat(prediction_parts, ignore_index=True).sort_values(["subject_id", "study_id"])
    if len(oof) != len(frame) or oof.duplicated(list(ID_COLS)).any():
        raise AssertionError("OOF predictions must cover every non-test study exactly once")
    fold_df = pd.DataFrame(fold_rows).sort_values("fold")
    oof.to_csv(run_dir / "oof_study_predictions.csv", index=False)
    fold_df.to_csv(run_dir / "fold_metrics.csv", index=False)
    (run_dir / "feature_names.json").write_text(json.dumps(features, indent=2) + "\n")
    manifest_path = args.data_dir / "shared_patient_folds.csv"
    provenance = {
        "dataset_path": str(input_path.resolve()),
        "dataset_sha256": sha256_file(input_path),
        "patient_fold_manifest_path": str(manifest_path.resolve()) if manifest_path.is_file() else None,
        "patient_fold_manifest_sha256": sha256_file(manifest_path) if manifest_path.is_file() else None,
        "official_test_excluded": True,
        "feature_names": features,
    }
    summary = {
        "outcome": args.outcome,
        "provenance": provenance,
        "model": "xgboost_milestone_ii_configuration",
        "config": args.config,
        "feature_set": args.feature_set,
        "selected_hyperparameters": get_xgb_params(args.outcome, args.config),
        "input_file": str(input_path),
        "n_folds": args.n_folds,
        "seed": args.seed,
        "n_features": len(features),
        "n_test_excluded": n_test_excluded,
        "test_evaluated": False,
        "oof_metrics": metrics(oof["y_true"], oof["y_prob"]),
        "fold_metric_mean": {k: float(fold_df[k].mean()) for k in ("auroc", "auprc", "logloss")},
        "fold_metric_std": {k: float(fold_df[k].std()) for k in ("auroc", "auprc", "logloss")},
        "xgboost_params": build_pipeline(args.outcome, args.config, args.seed, args.n_jobs).named_steps["clf"].get_params(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps({"oof_metrics": summary["oof_metrics"], "output_dir": str(run_dir)}, indent=2))


if __name__ == "__main__":
    main()
