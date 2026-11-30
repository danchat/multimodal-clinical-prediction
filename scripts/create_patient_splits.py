#!/usr/bin/env python3
"""Create one reusable, patient-disjoint split for all capstone tasks/models.

Run from anywhere:
    python Capstone/scripts/create_patient_splits.py

Inputs:
    Capstone/data/study_to_hadm.parquet
Outputs:
    Capstone/data/patient_splits.parquet
    Capstone/data/patient_split_report.json

Existing outputs are never overwritten. Split is task-independent: no labels used.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ROOT = Path('/nfs/turbo/si-acastel/mimic-project/Capstone')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    source = root / 'data' / 'study_to_hadm.parquet'
    output = root / 'data' / 'patient_splits.parquet'
    report_path = root / 'data' / 'patient_split_report.json'

    if not source.is_file():
        parser.error(f'Missing linked-study file: {source}')
    if output.exists() or report_path.exists():
        parser.error('Split output already exists. Refusing to overwrite it. '
                     'Reuse the existing patient_splits.parquet for every task/model. '
                     'To intentionally regenerate, archive both existing files first.')

    print(f'Reading patient IDs from {source}...')
    studies = pd.read_parquet(source, columns=['subject_id', 'study_id'])
    if studies.empty:
        raise ValueError('Input has no linked studies.')
    if studies[['subject_id', 'study_id']].isna().any().any():
        raise ValueError('Missing subject_id or study_id in linked studies.')
    if studies['study_id'].duplicated().any():
        raise ValueError('Duplicate study_id in linked studies; resolve before splitting.')

    # Normalize identifiers and sort before randomization so input row order
    # does not affect the result. IDs remain integers, never floats.
    patient_ids = pd.to_numeric(studies['subject_id'], errors='raise')
    if not np.isfinite(patient_ids.to_numpy(dtype=float)).all():
        raise ValueError('Non-finite subject IDs.')
    if (patient_ids % 1 != 0).any():
        raise ValueError('Non-integer subject IDs.')
    patient_ids = np.sort(patient_ids.astype('int64').unique())

    rng = np.random.default_rng(args.seed)
    shuffled = rng.permutation(patient_ids)
    n = len(shuffled)
    n_train = int(np.floor(n * 0.70))
    n_val = int(np.floor(n * 0.15))
    n_test = n - n_train - n_val
    if min(n_train, n_val, n_test) == 0:
        raise ValueError('Too few patients to populate all three splits.')

    assignments = pd.DataFrame({
        'subject_id': shuffled,
        'split': (['train'] * n_train + ['val'] * n_val + ['test'] * n_test),
    }).sort_values('subject_id').reset_index(drop=True)

    # Validate every linked study has exactly one patient assignment.
    assert assignments['subject_id'].is_unique
    linked = studies[['subject_id', 'study_id']].merge(
        assignments, on='subject_id', how='left', validate='many_to_one'
    )
    if linked['split'].isna().any() or len(linked) != len(studies):
        raise RuntimeError('Not all linked studies received a unique split.')
    assert assignments.groupby('subject_id')['split'].nunique().max() == 1

    patient_counts = assignments['split'].value_counts().reindex(['train', 'val', 'test'], fill_value=0)
    study_counts = linked['split'].value_counts().reindex(['train', 'val', 'test'], fill_value=0)
    report = {
        'source': str(source),
        'output': str(output),
        'seed': args.seed,
        'method': 'numpy.default_rng(seed).permutation(sorted unique subject_id); 70/15/15 patient-level',
        'stratified': False,
        'total_patients': n,
        'total_linked_studies': len(studies),
        'patient_counts': {k: int(v) for k, v in patient_counts.items()},
        'patient_proportions': {k: round(int(v) / n, 6) for k, v in patient_counts.items()},
        'linked_study_counts': {k: int(v) for k, v in study_counts.items()},
        'validation': 'All linked studies assigned; patient-disjoint train/val/test',
        'note': 'Do not regenerate per task. Join assignments on subject_id. '
                'Task-specific cohorts and labels may have different class balance.',
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    assignments.to_parquet(output, index=False)
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    print(f'\nSaved {output}\nSaved {report_path}')


if __name__ == '__main__':
    main()
