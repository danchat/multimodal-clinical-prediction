#!/usr/bin/env python3
"""Generate validation-set SHAP plots for the saved EHR-only XGBoost baseline.

Uses XGBoost's native exact TreeSHAP contributions (pred_contribs=True),
without requiring the external shap package or retraining the model.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path('/nfs/turbo/si-acastel/mimic-project')
LAB_NAMES = {
    '50983': 'Sodium', '50971': 'Potassium', '50902': 'Chloride',
    '50912': 'Creatinine', '51006': 'Urea nitrogen (BUN)',
    '50882': 'Bicarbonate', '50868': 'Anion gap', '50931': 'Glucose',
    '51221': 'Hematocrit', '50960': 'Magnesium',
}

def friendly(name):
    if name == 'anchor_age': return 'Age'
    if name == 'gender': return 'Sex (M=1, F=0)'
    if name == 'any_lab_available': return 'Any lab available'
    bits = name.split('_')
    if len(bits) >= 3 and bits[0] == 'lab':
        base = LAB_NAMES.get(bits[1], 'Lab '+bits[1])
        if bits[2] == 'missing': return base + ' (missing)'
        return base + ' (' + bits[2] + ')'
    return name

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--top', type=int, default=15)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    root = args.root
    results = root/'Capstone/results/xgboost_pneumonia'
    features_path = root/'Capstone/data/ehr_pneumonia_top10labs_pre_cxr_24h.parquet'
    features = json.loads((results/'features.json').read_text())
    df = pd.read_parquet(features_path)
    val = df.loc[df['split'].eq('val')].copy()
    if val.empty or val['study_id'].duplicated().any():
        raise ValueError('Validation data empty or contains duplicate study IDs')
    if not set(features).issubset(val.columns):
        raise ValueError('Missing model features from EHR table')
    X = val[features].apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan)
    booster = xgb.Booster()
    booster.load_model(str(results/'model.json'))
    # Early stopping was used: only explain the trees used for saved validation predictions.
    best = booster.attr('best_iteration')
    if best is None:
        raise ValueError('Saved model lacks best_iteration; inspect training metadata before explaining')
    rounds = int(best) + 1
    dmatrix = xgb.DMatrix(X, feature_names=features, missing=np.nan)
    contributions = booster.predict(dmatrix, pred_contribs=True, iteration_range=(0, rounds))
    if contributions.shape != (len(X), len(features) + 1):
        raise ValueError(f'Unexpected SHAP shape: {contributions.shape}')
    shap_values = contributions[:, :-1]
    base_values = contributions[:, -1]
    # Native XGBoost contributions sum to raw log odds, not probability.
    raw_margin = booster.predict(dmatrix, output_margin=True, iteration_range=(0, rounds))
    max_error = float(np.max(np.abs(shap_values.sum(axis=1) + base_values - raw_margin)))
    if max_error > 1e-4:
        raise ValueError(f'SHAP additivity check failed: max error={max_error}')

    importance = np.abs(shap_values).mean(axis=0)
    order = np.argsort(importance)[::-1]
    top_idx = order[:min(args.top, len(features))]
    importance_df = pd.DataFrame({'feature': features, 'label': [friendly(f) for f in features],
                                  'mean_abs_shap_log_odds': importance}).sort_values('mean_abs_shap_log_odds', ascending=False)
    importance_df.to_csv(results/'shap_importance.csv', index=False)
    full = pd.DataFrame(shap_values, columns=features)
    full.insert(0, 'study_id', val['study_id'].to_numpy())
    full.insert(1, 'pneumonia_label', val['pneumonia_label'].to_numpy())
    full['base_value_log_odds'] = base_values
    full.to_csv(results/'validation_shap_values.csv', index=False)

    fig, ax = plt.subplots(figsize=(10, max(5, 0.44 * len(top_idx) + 1.6)))
    labels = [friendly(features[j]) for j in top_idx[::-1]]
    vals = importance[top_idx[::-1]]
    ax.barh(np.arange(len(vals)), vals, color='#2878a9')
    ax.set_yticks(np.arange(len(vals)), labels)
    ax.set_xlabel('Mean absolute SHAP value (log-odds)')
    ax.set_title('EHR-only XGBoost: SHAP feature importance (validation)')
    fig.tight_layout()
    fig.savefig(results/'shap_importance.png', dpi=180)
    plt.close(fig)

    rng = np.random.default_rng(args.seed)
    fig, ax = plt.subplots(figsize=(11, max(6, 0.47 * len(top_idx) + 1.8)))
    cmap = plt.get_cmap('coolwarm')
    for row, j in enumerate(top_idx[::-1]):
        s = shap_values[:, j]
        raw = X.iloc[:, j].to_numpy(dtype=float)
        finite = np.isfinite(raw)
        # Percentile-based color is relative to the feature's own distribution.
        norm = np.full(len(raw), np.nan)
        if finite.any():
            ranks = pd.Series(raw[finite]).rank(pct=True).to_numpy()
            norm[finite] = ranks
        jitter = rng.normal(0, 0.13, size=len(s)).clip(-0.35, 0.35)
        yy = np.full(len(s), row) + jitter
        if (~finite).any():
            ax.scatter(s[~finite], yy[~finite], s=9, alpha=0.42, color='#8d8d8d', linewidths=0, rasterized=True)
        if finite.any():
            ax.scatter(s[finite], yy[finite], c=norm[finite], cmap=cmap, vmin=0, vmax=1,
                       s=9, alpha=0.5, linewidths=0, rasterized=True)
    ax.axvline(0, color='#444444', lw=1, alpha=0.8)
    ax.set_yticks(np.arange(len(top_idx)), [friendly(features[j]) for j in top_idx[::-1]])
    ax.set_xlabel('SHAP contribution to pneumonia prediction (log-odds)')
    ax.set_title('EHR-only XGBoost: SHAP summary (validation set)')
    ax.grid(axis='x', alpha=0.15)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.025)
    cb.set_ticks([0, 1], labels=['Low', 'High'])
    cb.set_label('Relative feature value (within feature)')
    fig.text(0.02, 0.015, 'Gray = missing feature value. Positive SHAP increases predicted pneumonia log-odds.', fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(results/'shap_summary.png', dpi=180)
    plt.close(fig)
    print(f'Validation rows explained: {len(X)}', flush=True)
    print(f'Best iteration (zero-based): {best}; trees used: {rounds}', flush=True)
    print(f'Max additivity error: {max_error:.2g}', flush=True)
    print('Top SHAP features:\n'+importance_df.head(10).to_string(index=False), flush=True)
    print('Saved plots and CSVs in:', results, flush=True)

if __name__ == '__main__':
    main()
