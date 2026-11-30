#!/usr/bin/env python3
"""Select a simple probability-weighted late fusion on validation predictions only.

No training or test-set access. AUROC is the primary selection metric.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve

ROOT = Path('/nfs/turbo/si-acastel/mimic-project')
KEY = 'study_id'
COLUMNS = ['subject_id', 'hadm_id', 'study_id', 'split', 'pneumonia_label', 'predicted_probability']


def load_predictions(path, prefix):
    frame = pd.read_csv(path)
    missing = set(COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    frame = frame[COLUMNS].copy()
    if frame[KEY].isna().any() or frame[KEY].duplicated().any():
        raise ValueError(f'{path}: missing or duplicate study IDs')
    if not frame['split'].eq('val').all():
        raise ValueError(f'{path}: includes non-validation predictions')
    if not frame['pneumonia_label'].isin([0, 1]).all():
        raise ValueError(f'{path}: invalid labels')
    p = frame['predicted_probability'].to_numpy(dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError(f'{path}: probabilities must be finite and in [0,1]')
    return frame.rename(columns={
        'subject_id': f'subject_id_{prefix}',
        'hadm_id': f'hadm_id_{prefix}',
        'split': f'split_{prefix}',
        'pneumonia_label': f'label_{prefix}',
        'predicted_probability': f'p_{prefix}',
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--step', type=float, default=0.05)
    args = parser.parse_args()
    if not (0 < args.step <= 1):
        raise ValueError('--step must be in (0,1]')
    root = args.root
    image_path = root / 'Capstone/results/resnet_pneumonia/validation_predictions.csv'
    ehr_path = root / 'Capstone/results/xgboost_pneumonia/validation_predictions.csv'
    image = load_predictions(image_path, 'image')
    ehr = load_predictions(ehr_path, 'ehr')
    joined = image.merge(ehr, on=KEY, how='outer', validate='one_to_one', indicator=True)
    if not joined['_merge'].eq('both').all():
        raise ValueError(f'Prediction cohorts do not match: {joined["_merge"].value_counts().to_dict()}')
    if len(joined) != 1504:
        raise ValueError(f'Expected 1504 validation studies, got {len(joined)}')
    for field in ['subject_id', 'hadm_id', 'split', 'label']:
        a, b = joined[f'{field}_image'], joined[f'{field}_ehr']
        if not (a.eq(b) | (a.isna() & b.isna())).all():
            raise ValueError(f'Image/EHR mismatch for {field}')
    if joined['subject_id_image'].isna().any():
        raise ValueError('Missing subject IDs')
    if joined['subject_id_image'].nunique() < 2:
        raise ValueError('Unexpected patient count')
    y = joined['label_image'].astype(int).to_numpy()
    p_img = joined['p_image'].to_numpy(float)
    p_ehr = joined['p_ehr'].to_numpy(float)
    if len(np.unique(y)) != 2:
        raise ValueError('Validation cohort must contain both classes')

    # Endpoints are exact unimodal baselines; intermediate weights are convex combinations.
    weights = np.unique(np.r_[np.arange(0.0, 1.0 + args.step / 2, args.step), 1.0])
    weights = weights[(weights >= 0) & (weights <= 1)]
    records = []
    for weight in weights:
        p = weight * p_img + (1.0 - weight) * p_ehr
        records.append({'image_weight': float(weight), 'ehr_weight': float(1.0 - weight),
                        'val_auroc': float(roc_auc_score(y, p)),
                        'val_auprc': float(average_precision_score(y, p))})
    table = pd.DataFrame(records)
    # Prefer better AUROC, then AUPRC, then the simpler image-only endpoint in exact ties.
    best = table.sort_values(['val_auroc', 'val_auprc', 'image_weight'],
                             ascending=[False, False, False]).iloc[0]
    w = float(best['image_weight'])
    p_fused = w * p_img + (1 - w) * p_ehr
    out = root / 'Capstone/results/late_fusion_pneumonia'
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / 'validation_weight_sweep.csv', index=False)
    predictions = joined[[KEY, 'subject_id_image', 'hadm_id_image', 'label_image']].copy()
    predictions.columns = ['study_id', 'subject_id', 'hadm_id', 'pneumonia_label']
    predictions['split'] = 'val'
    predictions['p_image'] = p_img
    predictions['p_ehr'] = p_ehr
    predictions['p_fused'] = p_fused
    predictions.to_csv(out / 'validation_predictions.csv', index=False)

    metrics = {'cohort': 'validation only', 'n_studies': len(y),
               'positive_count': int(y.sum()), 'selection_metric': 'AUROC',
               'best_image_weight': w, 'best_ehr_weight': 1 - w,
               'image_auroc': float(roc_auc_score(y, p_img)),
               'image_auprc': float(average_precision_score(y, p_img)),
               'ehr_auroc': float(roc_auc_score(y, p_ehr)),
               'ehr_auprc': float(average_precision_score(y, p_ehr)),
               'fusion_auroc': float(roc_auc_score(y, p_fused)),
               'fusion_auprc': float(average_precision_score(y, p_fused)),
               'caution': 'Fusion weight selected on validation; selected validation performance is optimistic. Do not tune on test.'}
    (out / 'validation_metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(table['image_weight'], table['val_auroc'], marker='o', label='AUROC')
    ax.plot(table['image_weight'], table['val_auprc'], marker='s', label='AUPRC (average precision)')
    ax.axvline(w, linestyle='--', color='gray', label=f'Selected image weight: {w:.2f}')
    ax.set(xlabel='ResNet image weight (1 - XGBoost EHR weight)', ylabel='Validation score',
           title='Late fusion: validation weight sweep', xlim=(0, 1))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'validation_weight_sweep.png', dpi=180)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for name, p in [('ResNet-18 image', p_img), ('XGBoost EHR', p_ehr), ('Weighted late fusion', p_fused)]:
        fpr, tpr, _ = roc_curve(y, p)
        recall, precision, _ = precision_recall_curve(y, p)
        ax1.plot(fpr, tpr, label=f'{name}: {roc_auc_score(y,p):.3f}')
        ax2.plot(recall, precision, label=f'{name}: {average_precision_score(y,p):.3f}')
    ax1.plot([0, 1], [0, 1], linestyle=':', color='gray')
    ax2.axhline(y.mean(), linestyle=':', color='gray', label=f'Prevalence: {y.mean():.3f}')
    ax1.set(xlabel='False positive rate', ylabel='True positive rate', title='Validation ROC', xlim=(0,1), ylim=(0,1))
    ax2.set(xlabel='Recall', ylabel='Precision', title='Validation precision–recall', xlim=(0,1), ylim=(0,1))
    ax1.legend(fontsize=8); ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'validation_roc_pr_comparison.png', dpi=180)
    plt.close(fig)

    print('Matched validation studies:', len(y), flush=True)
    print(f'Image-only: AUROC={metrics["image_auroc"]:.6f}, AUPRC={metrics["image_auprc"]:.6f}', flush=True)
    print(f'EHR-only:   AUROC={metrics["ehr_auroc"]:.6f}, AUPRC={metrics["ehr_auprc"]:.6f}', flush=True)
    print(f'Selected image weight: {w:.2f}; EHR weight: {1-w:.2f}', flush=True)
    print(f'Late fusion: AUROC={metrics["fusion_auroc"]:.6f}, AUPRC={metrics["fusion_auprc"]:.6f}', flush=True)
    print('Outputs:', out, flush=True)

if __name__ == '__main__':
    main()
