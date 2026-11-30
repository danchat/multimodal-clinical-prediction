#!/usr/bin/env python3
"""Train an EHR-only XGBoost pneumonia baseline on fixed patient-disjoint splits.

Uses only pre-CXR labs and demographics. Validation is used for early stopping;
the held-out test split is not used for fitting, tuning, or reporting here.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, precision_recall_curve
from xgboost import XGBClassifier

ROOT = Path('/nfs/turbo/si-acastel/mimic-project')
LAB_IDS = [50983, 50971, 50902, 50912, 51006, 50882, 50868, 50931, 51221, 50960]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--features', type=Path, default=None)
    p.add_argument('--out', type=Path, default=None)
    p.add_argument('--n-estimators', type=int, default=600)
    p.add_argument('--max-depth', type=int, default=4)
    p.add_argument('--learning-rate', type=float, default=0.05)
    p.add_argument('--early-stopping-rounds', type=int, default=30)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--n-jobs', type=int, default=4)
    args = p.parse_args()

    feature_path = args.features or args.root/'Capstone/data/ehr_pneumonia_top10labs_pre_cxr_24h.parquet'
    out = args.out or args.root/'Capstone/results/xgboost_pneumonia'
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(feature_path)
    required = {'study_id', 'subject_id', 'hadm_id', 'split', 'pneumonia_label', 'gender', 'anchor_age'}
    if missing := required - set(df.columns):
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if df.study_id.duplicated().any():
        raise ValueError('Duplicate study IDs in feature table')
    if df.groupby('subject_id').split.nunique().max() != 1:
        raise ValueError('Patient leakage across splits')
    if not df.pneumonia_label.isin([0, 1]).all():
        raise ValueError('Labels must be binary (0/1)')
    if not set(df.split.unique()).issubset({'train', 'val', 'test'}):
        raise ValueError('Unexpected split values')

    lab_cols = [f'lab_{item}_{stat}' for item in LAB_IDS for stat in ('mean', 'min', 'max')]
    missing_cols = [f'lab_{item}_missing' for item in LAB_IDS]
    features = ['anchor_age', 'gender'] + lab_cols + missing_cols + ['any_lab_available']
    if missing := set(features) - set(df.columns):
        raise ValueError(f'Missing expected EHR features: {sorted(missing)}')

    # Explicit allowlist prevents labels, identifiers, time columns, and image data leakage.
    for col in features:
        df[col] = pd.to_numeric(df[col], errors='raise')
    df[features] = df[features].replace([np.inf, -np.inf], np.nan)
    train = df.loc[df.split == 'train'].copy()
    val = df.loc[df.split == 'val'].copy()
    test = df.loc[df.split == 'test']
    if len(train) == 0 or len(val) == 0 or len(test) == 0:
        raise ValueError('Expected nonempty train, val, and test splits')
    if train.pneumonia_label.nunique() != 2 or val.pneumonia_label.nunique() != 2:
        raise ValueError('Train and validation each need both classes')

    print('Split counts:', df.split.value_counts().to_dict(), flush=True)
    print('Feature count:', len(features), flush=True)
    print('Lab coverage by split:', df.groupby('split').any_lab_available.mean().round(4).to_dict(), flush=True)
    print('Train/val prevalence:', train.pneumonia_label.mean(), val.pneumonia_label.mean(), flush=True)

    model = XGBClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_lambda=2.0,
        objective='binary:logistic',
        tree_method='hist',
        device='cpu',
        eval_metric='auc',
        early_stopping_rounds=args.early_stopping_rounds,
        random_state=args.seed,
        n_jobs=args.n_jobs,
    )
    model.fit(
        train[features], train.pneumonia_label.astype(int),
        eval_set=[(val[features], val.pneumonia_label.astype(int))],
        verbose=False,
    )
    y = val.pneumonia_label.astype(int).to_numpy()
    probs = model.predict_proba(val[features])[:, 1]
    auroc = float(roc_auc_score(y, probs))
    auprc = float(average_precision_score(y, probs))
    print(f'Best iteration: {model.best_iteration}', flush=True)
    print(f'Validation AUROC: {auroc:.6f}', flush=True)
    print(f'Validation AUPRC (average precision): {auprc:.6f}', flush=True)

    model.save_model(str(out/'model.json'))
    pred = val[['subject_id', 'hadm_id', 'study_id', 'split', 'pneumonia_label']].copy()
    pred['predicted_probability'] = probs
    pred.to_csv(out/'validation_predictions.csv', index=False)
    (out/'features.json').write_text(json.dumps(features, indent=2)+'\n')
    metrics = {
        'model': 'EHR-only XGBoost', 'target': 'pneumonia_label',
        'feature_file': str(feature_path), 'feature_count': len(features),
        'train_n': len(train), 'val_n': len(val), 'test_n_held_out': len(test),
        'train_positive': int(train.pneumonia_label.sum()),
        'val_positive': int(val.pneumonia_label.sum()),
        'val_auroc': auroc, 'val_auprc_average_precision': auprc,
        'best_iteration_zero_based': int(model.best_iteration),
        'best_validation_auc_during_fit': float(model.best_score),
        'seed': args.seed,
        'params': model.get_params(),
        'note': 'Test set was not evaluated. Lab availability based on charttime and storetime <= CXR timestamp.',
    }
    (out/'validation_metrics.json').write_text(json.dumps(metrics, indent=2, default=str)+'\n')

    # Gain is descriptive model importance, not a causal or SHAP explanation.
    gains = model.get_booster().get_score(importance_type='gain')
    importance = pd.DataFrame({'feature': features, 'gain': [float(gains.get(f, 0)) for f in features]})
    importance.sort_values('gain', ascending=False).to_csv(out/'feature_importance_gain.csv', index=False)
    top = importance.nlargest(15, 'gain').sort_values('gain')
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.feature, top.gain)
    ax.set_xlabel('XGBoost feature importance (gain)')
    ax.set_title('EHR-only XGBoost: top 15 features')
    fig.tight_layout()
    fig.savefig(out/'feature_importance_gain.png', dpi=180)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y, probs)
    precision, recall, _ = precision_recall_curve(y, probs)
    pd.DataFrame({'fpr': fpr, 'tpr': tpr}).to_csv(out/'validation_roc.csv', index=False)
    pd.DataFrame({'recall': recall, 'precision': precision}).to_csv(out/'validation_pr.csv', index=False)
    print('Saved outputs to:', out, flush=True)


if __name__ == '__main__':
    main()
