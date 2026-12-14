#!/usr/bin/env python3
"""Merge time-safe MIMIC-IV EHR features with every MIMIC-CXR image.

Requires outputs of build_ehr_features.py. Preserves official MIMIC-CXR
train/validate/test assignments, creates one shared patient-disjoint five-fold
CV manifest on the entire eligible official development population *before*
filtering for EHR availability or outcome labels, and exports study/image tables.

No patient from official test is used for CV. Does not impute or scale EHR.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

KEYS = ['subject_id', 'study_id']
OUTCOMES = {'pneumonia': 'Pneumonia', 'pneumothorax': 'Pneumothorax'}
LABS = (50983, 50971, 50902, 50912, 51006, 50882, 50868, 50931, 51221, 50960)
EHR_FEATURES = (['anchor_age', 'gender'] +
                [f'lab_{lab}_{stat}' for lab in LABS for stat in ('mean', 'min', 'max')] +
                [f'lab_{lab}_missing' for lab in LABS] + ['any_lab_available'])


def require(df, cols, name):
    missing = sorted(set(cols) - set(df.columns))
    if missing:
        raise ValueError(f'{name}: missing columns {missing}')


def unique(df, cols, name):
    if df.duplicated(cols).any():
        raise ValueError(f'{name}: duplicate keys {cols}')


def read_official_splits(path):
    splits = pd.read_csv(path, usecols=KEYS + ['split'])
    if splits[KEYS + ['split']].isna().any().any():
        raise ValueError('Official splits contain null keys or split')
    splits['split'] = splits['split'].astype(str).str.strip().str.lower()
    unique(splits, KEYS, 'Official splits')
    if not splits['split'].isin(['train', 'validate', 'test']).all():
        raise ValueError('Unexpected official split labels')
    return splits


def read_labels(path):
    labels = pd.read_csv(path, usecols=KEYS + list(OUTCOMES.values()))
    unique(labels, KEYS, 'CheXpert labels')
    for name, column in OUTCOMES.items():
        v = pd.to_numeric(labels[column], errors='coerce')
        labels[name] = v.where(v.isin([0, 1]))
    return labels[KEYS + list(OUTCOMES)]


def build_patient_folds(studies, n_splits, seed):
    """Freeze one patient fold across both outcomes, independent of EHR pairing.

    Uses patient-level presence of definite positive outcomes for approximate
    stratification; all studies belonging to a patient remain in one fold.
    """
    dev = studies.loc[studies.split.ne('test')].copy()
    patient = dev.groupby('subject_id', as_index=False).agg(
        pneumonia_positive=('pneumonia', lambda x: int(x.eq(1).any())),
        pneumothorax_positive=('pneumothorax', lambda x: int(x.eq(1).any())))
    if len(patient) < n_splits:
        raise ValueError('Too few development patients for cross-validation')
    patient = patient.sort_values('subject_id').reset_index(drop=True)
    strat = (patient.pneumonia_positive.astype(str) + '_' +
             patient.pneumothorax_positive.astype(str))
    # GroupKFold behavior is patient-disjoint; SGKF balances joint outcome presence.
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    patient['cv_fold'] = -1
    for fold, (_, valid_idx) in enumerate(splitter.split(patient, strat, patient.subject_id)):
        patient.loc[valid_idx, 'cv_fold'] = fold
    if patient.cv_fold.lt(0).any():
        raise AssertionError('Missing patient fold')
    test = studies.loc[studies.split.eq('test'), ['subject_id']].drop_duplicates().copy()
    test['cv_fold'] = -1
    patient = pd.concat([patient[['subject_id', 'cv_fold']], test], ignore_index=True)
    unique(patient, ['subject_id'], 'Shared patient folds')
    return patient


def outcome_summary(studies, images, outcome):
    eligible = studies.loc[studies[outcome].isin([0, 1])]
    positive = eligible.loc[eligible[outcome].eq(1)]
    imgs = images.loc[images[outcome].isin([0, 1])]
    pos_images = int(imgs[outcome].eq(1).sum())
    return {
        'definite_studies': len(eligible), 'definite_images': len(imgs),
        'eligible_patients': int(eligible.subject_id.nunique()),
        'eligible_admissions': int(eligible.hadm_id.nunique()),
        'positive_studies': len(positive), 'negative_studies': len(eligible)-len(positive),
        'positive_images': pos_images, 'negative_images': len(imgs)-pos_images,
        'positive_patients': int(positive.subject_id.nunique()),
        'positive_admissions': int(positive.hadm_id.nunique()),
        'study_prevalence': len(positive)/len(eligible) if len(eligible) else None,
        'image_prevalence': pos_images/len(imgs) if len(imgs) else None,
        'missing_labels': len(studies)-len(eligible),
        'studies_per_patient': len(eligible)/eligible.subject_id.nunique() if len(eligible) else None,
        'positive_with_labs': int(positive.any_lab_available.eq(1).sum()),
        'negative_with_labs': int(eligible.loc[eligible[outcome].eq(0), 'any_lab_available'].eq(1).sum()),
        'test_studies': int(eligible.split.eq('test').sum()),
    }


def coverage_tables(studies, images, outcomes, n_splits):
    tables = {}
    issues = []
    for column, values, suffix in [('cv_fold', list(range(n_splits))+[-1], 'fold'),
                                   ('split', ['train', 'validate', 'test'], 'split')]:
        rows = []
        for outcome in outcomes:
            for value in values:
                stats = outcome_summary(studies.loc[studies[column].eq(value)],
                                        images.loc[images[column].eq(value)], outcome)
                rows.append({'outcome': outcome, column: value, **stats})
                if column == 'cv_fold' and not (stats['positive_studies'] and stats['negative_studies']):
                    issues.append(f'{outcome}: partition {value} lacks both classes')
        tables[f'outcome_coverage_by_{suffix}.csv'] = pd.DataFrame(rows)
    return tables, issues


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--ehr-dir', type=Path, default=None, help='Directory produced by build_ehr_features.py')
    p.add_argument('--chexpert', type=Path, default=None)
    p.add_argument('--splits', type=Path, default=None)
    p.add_argument('--images-root', type=Path, default=None, help='Root containing pXX/pSUBJECT/sSTUDY/DICOM.jpg')
    p.add_argument('--output-dir', type=Path, default=None)
    p.add_argument('--n-splits', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    if args.n_splits < 2:
        p.error('--n-splits must be at least 2')

    cxr = args.root / 'data_raw/mimic-cxr-jpg_2_1_0_gcs'
    ehr_dir = args.ehr_dir or Path(__file__).resolve().parents[2] / 'derived/v1/ehr'
    out = args.output_dir or Path(__file__).resolve().parents[2] / 'derived/v1/diagnosis'
    chexpert = args.chexpert or cxr / 'mimic-cxr-2.0.0-chexpert.csv.gz'
    split_path = args.splits or cxr / 'mimic-cxr-2.0.0-split.csv.gz'
    images_root = args.images_root or cxr / 'files'
    image_file = ehr_dir / 'cxr_image_index.parquet'
    ehr_file = ehr_dir / 'ehr_study_features.parquet'
    for path in (chexpert, split_path, image_file, ehr_file):
        if not path.is_file():
            p.error(f'Missing input: {path}')

    image = pd.read_parquet(image_file)
    require(image, KEYS + ['dicom_id', 'image_datetime', 'match_status'], 'Image index')
    unique(image, ['dicom_id'], 'Image index')
    if image[KEYS + ['dicom_id']].isna().any().any():
        raise ValueError('Image index contains null IDs')
    image['image_path'] = [str(images_root / f'p{str(int(s))[:2]}' / f'p{int(s)}' /
                               f's{int(t)}' / f'{d}.jpg')
                           for s, t, d in zip(image.subject_id, image.study_id, image.dicom_id)]
    # Paths are generated, not read; verify in training environment before model fitting.
    labels = read_labels(chexpert)
    splits = read_official_splits(split_path)
    study = image[KEYS].drop_duplicates().merge(splits, on=KEYS, how='left', validate='one_to_one')
    if study.split.isna().any():
        raise ValueError(f'{int(study.split.isna().sum())} CXR studies lack official split')
    study = study.merge(labels, on=KEYS, how='left', validate='one_to_one')
    if study[['pneumonia', 'pneumothorax']].isna().all(axis=1).any():
        # Missing/uncertain labels are permitted, but retain them in the master table.
        pass

    # Official test must be patient-disjoint from development. Train/validate may
    # share patients in source data; they are pooled for CV, preserving original tags.
    split_sets = study.groupby('subject_id')['split'].agg(lambda x: set(x))
    crossing_test = split_sets.apply(lambda s: 'test' in s and bool(s & {'train', 'validate'}))
    if crossing_test.any():
        raise ValueError(f'{int(crossing_test.sum())} patients cross official test/development boundary')

    patients = build_patient_folds(study, args.n_splits, args.seed)
    study = study.merge(patients, on='subject_id', validate='many_to_one')
    if study.loc[study.split.eq('test'), 'cv_fold'].ne(-1).any():
        raise AssertionError('Test studies received CV folds')
    if study.loc[study.split.ne('test'), 'cv_fold'].lt(0).any():
        raise AssertionError('Development studies lack CV folds')
    unique(study, KEYS, 'All CXR studies')

    ehr = pd.read_parquet(ehr_file).drop(columns=['mortality_48h'], errors='ignore')
    require(ehr, KEYS + ['hadm_id', 'study_datetime'] + EHR_FEATURES, 'EHR features')
    unique(ehr, KEYS, 'EHR features')
    # Upstream builder owns temporal validity; reject accidental duplicate labels/splits.
    prohibited = set(OUTCOMES) | set(OUTCOMES.values()) | {'split', 'cv_fold', 'image_path', 'dicom_id'}
    prohibited |= {'deathtime', 'hospital_expire_flag', 'hours_to_death', 'hours_to_discharge', 'mortality_status', 'dischtime'}
    unexpected = sorted(prohibited.intersection(ehr.columns))
    if unexpected:
        raise ValueError(f'EHR table contains columns owned by final merge: {unexpected}')
    study = study.merge(ehr, on=KEYS, how='left', validate='one_to_one', indicator=True)
    study['has_ehr'] = study['_merge'].eq('both')
    study.drop(columns='_merge', inplace=True)
    # Confirm EHR pairing is consistent with admission linkage of every image.
    matched = image[KEYS + ['match_status']].drop_duplicates()
    unique(matched, KEYS, 'Image match status per study')
    study = study.merge(matched, on=KEYS, validate='one_to_one')
    inconsistent = study.has_ehr.ne(study.match_status.eq('matched'))
    if inconsistent.any():
        raise ValueError(f'{int(inconsistent.sum())} studies disagree between EHR and linkage index')
    if study.loc[study.has_ehr, ['hadm_id', 'study_datetime']].isna().any().any():
        raise ValueError('Paired study missing admission or timestamp')

    paired = study.loc[study.has_ehr].copy()
    if paired.empty:
        raise ValueError('No paired studies')
    image = image.merge(study[KEYS + ['split', 'cv_fold', 'pneumonia', 'pneumothorax', 'has_ehr']],
                        on=KEYS, how='left', validate='many_to_one')
    if image.split.isna().any():
        raise AssertionError('Some images lack split')
    paired_images = image.loc[image.has_ehr].copy()
    counts = paired_images.groupby(KEYS).size().rename('image_count').reset_index()
    paired = paired.merge(counts, on=KEYS, validate='one_to_one')
    if 'n_images' in paired.columns and not paired.n_images.eq(paired.image_count).all():
        raise ValueError('Image counts disagree with upstream feature table')

    outputs = {
        'shared_patient_folds.csv': patients.merge(
            study.groupby('subject_id')['split'].agg(lambda s: 'test' if (s == 'test').all() else 'development')
                 .rename('cv_partition').reset_index(), on='subject_id', validate='one_to_one'),
        'shared_cv_manifest.csv': study[KEYS + ['split', 'cv_fold']].copy(),
        'all_cxr_studies.parquet': study,
        'multimodal_studies.parquet': paired,
        'multimodal_images.parquet': paired_images,
    }
    for outcome in OUTCOMES:
        mask = paired[outcome].isin([0, 1])
        sub = paired.loc[mask].copy()
        sub[outcome] = sub[outcome].astype('int8')
        imgs = paired_images.loc[paired_images[outcome].isin([0, 1])].copy()
        imgs[outcome] = imgs[outcome].astype('int8')
        outputs[f'multimodal_{outcome}_studies.parquet'] = sub
        outputs[f'multimodal_{outcome}_images.parquet'] = imgs

    coverage = study.groupby('split').agg(cxr_studies=('study_id', 'size'),
                                          paired_studies=('has_ehr', 'sum')).reset_index()
    coverage['paired_pct'] = (100 * coverage.paired_studies / coverage.cxr_studies).round(2)
    outputs['ehr_coverage_by_split.csv'] = coverage
    report = {
        'official_split_source': str(split_path),
        'cv': {'method': 'patient-level StratifiedGroupKFold on entire official development cohort',
               'n_splits': args.n_splits, 'seed': args.seed,
               'stratification': 'patient presence of definite positive pneumonia/pneumothorax',
               'test_fold': -1, 'folds_frozen_before_ehr_or_outcome_filtering': True},
        'ehr_source': str(ehr_file), 'image_index_source': str(image_file),
        'all_images': int(len(image)), 'all_studies': int(len(study)),
        'paired_images': int(len(paired_images)), 'paired_studies': int(len(paired)),
        'paired_patients': int(paired.subject_id.nunique()),
        'multi_image_paired_studies': int(paired.image_count.gt(1).sum()),
        'fold_counts_paired_development': {str(int(k)): int(v) for k, v in paired.loc[paired.cv_fold.ge(0), 'cv_fold'].value_counts().sort_index().items()},
        'outcomes': {name: outcome_summary(paired, paired_images, name) for name in OUTCOMES},
        'ehr_coverage_by_split': coverage.to_dict('records'),
        'notes': ['Official train and validate pooled for five-fold CV; original split retained.',
                  'No test examples used for CV, imputation, or fitting.',
                  'Patient-level evaluation can be derived from study predictions; no labels aggregated automatically.',
                  'All images preserved; EHR features are per study and not duplicated in image table.',
                  'Check generated image paths exist on the machine running training.']
    }
    tables, issues = coverage_tables(paired, paired_images, OUTCOMES, args.n_splits)
    outputs.update(tables)
    report['class_balance_warnings'] = issues
    for issue in issues:
        print('WARNING:', issue)
    outputs['merge_report.json'] = report
    existing = [str(out / name) for name in outputs if (out / name).exists()]
    if existing and not args.overwrite:
        p.error('Refusing to overwrite existing files; choose a new --output-dir or pass --overwrite: ' + ', '.join(existing))
    out.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        path = out / name
        if isinstance(content, pd.DataFrame):
            if name.endswith('.parquet'):
                content.to_parquet(path, index=False)
            else:
                content.to_csv(path, index=False)
        else:
            path.write_text(json.dumps(content, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    print(f'Saved {len(outputs)} outputs to {out}')


if __name__ == '__main__':
    main()
