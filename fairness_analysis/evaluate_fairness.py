#!/usr/bin/env python3
"""Retrospective study-level subgroup evaluation of existing OOF predictions.

Dependencies: numpy, pandas, scikit-learn.
Run locally with authorized MIMIC data. Only aggregate outputs are written.

Example Usage Pneumonia All 5 Models:
python evaluate_fairness.py --outcome pneumonia --race-dir race_mappings --prediction-root pneumonia --out-dir fairness/pneumonia
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

KEYS = ["subject_id", "study_id"]
MODELS = ["image_only", "ehr_only", "early_fusion", "late_fusion", "tri_branch"]
GROUPS = ["White", "Black", "Asian", "Hispanic/Latino"]
METRICS = ["auroc", "auprc", "sensitivity", "specificity", "precision",
           "recall", "accuracy", "f1", "fpr", "positive_prediction_rate"]
GAPS = ["auroc_difference", "auprc_difference", "equal_opportunity_difference",
        "fpr_difference", "equalized_odds_difference"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integers(df, cols):
    for c in cols:
        x = pd.to_numeric(df[c], errors="raise")
        require(np.isfinite(x).all() and x.mod(1).eq(0).all(), f"Invalid integer column {c}")
        df[c] = x.astype("int64")
    return df


def load_manifest(path, n_folds):
    d = pd.read_csv(path)
    cols = KEYS + ["split", "cv_fold", "y_true", "race_group", "race_inconsistent"]
    require(set(cols).issubset(d), f"{path}: missing {set(cols)-set(d)}")
    d = integers(d[cols].copy(), KEYS + ["cv_fold", "y_true"])
    require(not d.duplicated(KEYS).any(), "Duplicate manifest study IDs")
    require(d.y_true.isin([0, 1]).all(), "Invalid manifest labels")
    require(d.split.isin(["train", "validate", "test"]).all(), "Invalid split")
    test = d.split.eq("test")
    require(d.loc[test, "cv_fold"].eq(-1).all() and
            d.loc[~test, "cv_fold"].isin(range(n_folds)).all(), "Invalid split/fold assignment")
    require(d.groupby("subject_id").cv_fold.nunique().le(1).all(), "Patient leakage in manifest")
    require(d.race_group.notna().all(), "Missing consolidated race")
    d = d.loc[~test].copy()
    require(not d.empty, "No development studies")
    require(set(d.cv_fold) == set(range(n_folds)), "Development folds incomplete")
    return d.sort_values(KEYS).reset_index(drop=True)


def load_predictions(path, manifest, model):
    p = pd.read_csv(path)
    prob = "fused_prob" if model == "late_fusion" and "fused_prob" in p else "y_prob"
    fold = "fold" if "fold" in p else "cv_fold"
    cols = KEYS + [fold, "y_true", prob]
    require(set(cols).issubset(p), f"{path}: missing {set(cols)-set(p)}")
    if {"fold", "cv_fold"}.issubset(p):
        require(pd.to_numeric(p.fold).eq(pd.to_numeric(p.cv_fold)).all(), f"{path}: conflicting folds")
    p = integers(p[cols].copy(), KEYS + [fold, "y_true"])
    p = p.rename(columns={fold: "pred_fold", "y_true": "pred_label", prob: "y_prob"})
    p.y_prob = pd.to_numeric(p.y_prob, errors="raise")
    require(np.isfinite(p.y_prob).all() and p.y_prob.between(0, 1).all(), f"{path}: invalid probabilities")
    require(not p.duplicated(KEYS).any(), f"{path}: duplicate predictions")
    d = manifest.merge(p, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    count = d["_merge"].value_counts().to_dict()
    require(d["_merge"].eq("both").all(), f"{path}: prediction coverage mismatch: {count}")
    require(d.cv_fold.eq(d.pred_fold).all(), f"{path}: fold mismatch")
    require(d.y_true.eq(d.pred_label).all(), f"{path}: label mismatch")
    return d.drop(columns=["_merge", "pred_fold", "pred_label"])


def ratio(a, b):
    return a / b if b else np.nan


def scores(y, p, pred, w=None):
    if w is None:
        w = np.ones(len(y), dtype=int)
    tp = w[(y == 1) & pred].sum()
    fp = w[(y == 0) & pred].sum()
    tn = w[(y == 0) & ~pred].sum()
    fn = w[(y == 1) & ~pred].sum()
    both = tp + fn > 0 and tn + fp > 0
    tpr = ratio(tp, tp + fn)
    return dict(auroc=roc_auc_score(y, p, sample_weight=w) if both else np.nan,
                auprc=average_precision_score(y, p, sample_weight=w) if both else np.nan,
                sensitivity=tpr, specificity=ratio(tn, tn + fp),
                precision=ratio(tp, tp + fp), recall=tpr,
                accuracy=ratio(tp + tn, tp + tn + fp + fn),
                f1=ratio(2*tp, 2*tp + fp + fn), fpr=ratio(fp, fp + tn),
                positive_prediction_rate=ratio(tp + fp, tp + fp + tn + fn))


def gaps(group, ref):
    diff = {name: group[key] - ref[key] for name, key in [
        ("auroc_difference", "auroc"), ("auprc_difference", "auprc"),
        ("equal_opportunity_difference", "sensitivity"), ("fpr_difference", "fpr")]}
    diff["equalized_odds_difference"] = max(abs(diff["equal_opportunity_difference"]),
        abs(diff["fpr_difference"])) if np.isfinite([diff["equal_opportunity_difference"],
        diff["fpr_difference"]]).all() else np.nan
    return diff


def interval(values, n_boot):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    # Avoid misleading intervals when too many bootstrap replicates are undefined.
    if n_boot == 0 or len(x) < max(2, int(np.ceil(.9*n_boot))):
        return np.nan, np.nan, len(x)
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi), len(x)


def evaluate(d, args, model, thresholds):
    d = d.sort_values(KEYS).reset_index(drop=True)
    y = d.y_true.to_numpy()
    p = d.y_prob.to_numpy()
    pred = p >= d.cv_fold.map(thresholds).to_numpy()
    # Shared patient draws across race groups, including patients whose race
    # differs across admissions; stratify draws by original CV fold.
    subjects, inverse = np.unique(d.subject_id.to_numpy(), return_inverse=True)
    patient_folds = d.drop_duplicates("subject_id").set_index("subject_id").loc[subjects, "cv_fold"].to_numpy()
    strata = [np.flatnonzero(patient_folds == f) for f in sorted(set(patient_folds))]
    groups = list(dict.fromkeys(args.groups + sorted(set(d.race_group))))
    rows, point, masks = [], {}, {}
    for group in groups:
        ix = np.flatnonzero(d.race_group.to_numpy() == group)
        sub = d.iloc[ix]
        n = sub.subject_id.nunique()
        pos = sub.loc[sub.y_true.eq(1), "subject_id"].nunique()
        neg = sub.loc[sub.y_true.eq(0), "subject_id"].nunique()
        eligible = group in args.groups and n >= args.min_patients and pos >= args.min_positive and neg >= args.min_negative
        rows.append(dict(outcome=args.outcome, model=model, cohort="oof", race_group=group,
                         primary=group in args.groups, eligible=eligible,
                         status="eligible" if eligible else ("insufficient_support" if group in args.groups else "nonprimary"),
                         n_studies=len(sub), n_patients=n, positive_patients=pos, negative_patients=neg,
                         positive_studies=int(sub.y_true.sum()), negative_studies=int(len(sub)-sub.y_true.sum()),
                         prevalence=sub.y_true.mean(),
                         inconsistent_race_patients=sub.loc[sub.race_inconsistent.astype(str).str.lower().isin(["true","1"]), "subject_id"].nunique()))
        if eligible:
            masks[group] = ix
            point[group] = scores(y[ix], p[ix], pred[ix])
    draws = {g: {m: [] for m in METRICS} for g in masks}
    gap_draws = {g: {m: [] for m in GAPS} for g in masks if g != args.reference and args.reference in masks}
    rng = np.random.default_rng(args.seed)
    for _ in range(args.n_bootstrap):
        sampled = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
        weights = np.bincount(sampled, minlength=len(subjects))[inverse]
        current = {}
        for g, ix in masks.items():
            keep = ix[weights[ix] > 0]
            current[g] = scores(y[keep], p[keep], pred[keep], weights[keep])
            for m, value in current[g].items():
                draws[g][m].append(value)
        for g in gap_draws:
            for m, value in gaps(current[g], current[args.reference]).items():
                gap_draws[g][m].append(value)
    metrics, differences = [], []
    for row in rows:
        g = row["race_group"]
        for m in METRICS:
            lo, hi, valid = interval(draws[g][m], args.n_bootstrap) if g in point else (np.nan,np.nan,0)
            metrics.append({**row, "metric": m, "estimate": point.get(g, {}).get(m, np.nan),
                            "ci_lower": lo, "ci_upper": hi, "valid_bootstraps": valid})
    for g in args.groups:
        if g == args.reference:
            continue
        eligible = g in point and args.reference in point
        estimates = gaps(point[g], point[args.reference]) if eligible else {}
        for m in GAPS:
            lo, hi, valid = interval(gap_draws[g][m], args.n_bootstrap) if eligible else (np.nan,np.nan,0)
            differences.append(dict(outcome=args.outcome, model=model, cohort="oof", race_group=g,
                reference_group=args.reference, eligible=eligible, metric=m,
                estimate=estimates.get(m, np.nan), ci_lower=lo, ci_upper=hi, valid_bootstraps=valid))
    return rows, metrics, differences


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--outcome", required=True, choices=["pneumonia","pneumothorax","mortality_48h"])
    ap.add_argument("--race-dir", type=Path, default=Path("race_mappings"))
    ap.add_argument("--prediction-root", type=Path, required=True, help="Outcome directory containing model output directories")
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    ap.add_argument("--prediction", action="append", default=[], metavar="MODEL=PATH", help="Override an individual prediction CSV path")
    ap.add_argument("--config", choices=["baseline","tuned"], default="tuned")
    ap.add_argument("--groups", nargs="+", default=GROUPS)
    ap.add_argument("--reference", default="White")
    ap.add_argument("--min-patients", type=int, default=50)
    ap.add_argument("--min-positive", type=int, default=20)
    ap.add_argument("--min-negative", type=int, default=20)
    ap.add_argument("--threshold", type=float, default=.5, help="Fixed cutoff, not optimized on OOF labels")
    ap.add_argument("--fold-thresholds", type=Path, help="Optional CSV: model,fold,threshold; must be independently determined without evaluated fold")
    ap.add_argument("--confirm-independent-thresholds", action="store_true")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    args.models = list(dict.fromkeys(args.models))
    args.groups = list(dict.fromkeys(args.groups))
    require(args.reference in args.groups and len(args.groups)>=2, "Reference must be in at least two primary groups")
    require(min(args.min_patients,args.min_positive,args.min_negative)>=1, "Minimum counts must be positive")
    require(0 <= args.threshold <= 1 and args.n_bootstrap>=0 and args.n_folds>=2, "Invalid threshold, bootstrap or fold count")
    require(args.seed>=0, "Seed must be nonnegative")
    overrides = {}
    for item in args.prediction:
        model, sep, path = item.partition("=")
        require(sep and model in args.models and path and model not in overrides, f"Invalid override {item}")
        overrides[model] = Path(path)
    names = ["subgroup_coverage.csv","subgroup_metrics.csv","fairness_disparities.csv","fairness_metadata.json"]
    require(args.overwrite or not any((args.out_dir / n).exists() for n in names), "Outputs exist: use --overwrite")
    manifest = load_manifest(args.race_dir / f"{args.outcome}_race_mapping.csv", args.n_folds)
    thresholds = {m: {f: args.threshold for f in range(args.n_folds)} for m in args.models}
    if args.fold_thresholds:
        require(args.confirm_independent_thresholds, "Confirm thresholds were selected without each evaluated fold")
        t = pd.read_csv(args.fold_thresholds)
        t = integers(t, ["fold"])
        t.threshold = pd.to_numeric(t.threshold, errors="raise")
        require(not t.duplicated(["model","fold"]).any() and t.threshold.between(0,1).all(), "Invalid thresholds")
        for m in args.models:
            sub = t[t.model.eq(m)]
            require(set(sub.fold)==set(range(args.n_folds)), f"Missing/extra threshold folds for {m}")
            thresholds[m] = dict(zip(sub.fold.astype(int), sub.threshold.astype(float)))
    paths = {}
    for m in args.models:
        folder = args.prediction_root / m
        if m in ["ehr_only","late_fusion"]:
            folder /= args.config
        paths[m] = overrides.get(m, folder / "oof_study_predictions.csv")
    coverage, metrics, disparities = [], [], []
    # Validate every prediction file before running the bootstrap.
    frames = {m: load_predictions(path, manifest, m) for m,path in paths.items()}
    for m, frame in frames.items():
        print(f"Evaluating {m}: {len(frame):,} OOF studies", flush=True)
        c, s, g = evaluate(frame, args, m, thresholds[m])
        coverage.extend(c); metrics.extend(s); disparities.extend(g)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(coverage).to_csv(args.out_dir / names[0], index=False)
    pd.DataFrame(metrics).to_csv(args.out_dir / names[1], index=False)
    pd.DataFrame(disparities).to_csv(args.out_dir / names[2], index=False)
    meta = dict(outcome=args.outcome, cohort="pooled_oof", unit="study",
                reference=args.reference, primary_groups=args.groups,
                models=args.models, prediction_files={m:str(p) for m,p in paths.items()},
                race_mapping=str(args.race_dir / f"{args.outcome}_race_mapping.csv"),
                min_patients=args.min_patients, min_positive=args.min_positive, min_negative=args.min_negative,
                threshold_source=str(args.fold_thresholds) if args.fold_thresholds else "fixed_not_optimized",
                thresholds=thresholds, n_bootstrap=args.n_bootstrap, seed=args.seed,
                bootstrap="Percentile 95% CIs, patient-clustered and stratified by existing CV fold; common draws across models and groups.",
                limitations=["Developmental OOF results, not independent external validation; model selection may use validation fold labels.",
                             "Intervals condition on fitted models and omit retraining uncertainty.",
                             "No formal hypothesis tests or multiple-comparison adjustment.",
                             "Signed gaps are subgroup minus reference; equalized odds difference is maximum absolute TPR/FPR gap.",
                             "AUPRC and precision depend on prevalence; AUPRC is average precision.",
                             "Patient counts can overlap across outcome classes and race groups.",
                             "Nonprimary and insufficient groups retain coverage but metrics are suppressed.",
                             "Fixed threshold is an exploratory operating point, not a clinical decision rule."])
    (args.out_dir / names[3]).write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    print(f"Saved aggregate fairness outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
