#!/usr/bin/env python3
"""Build independent 48-hour mortality study/image manifests and patient-disjoint CV.

Requires the updated EHR builder and build_diagnosis_dataset.py alongside this script.
No CheXpert labels are used. Official test is held out; train/validate are pooled.

Example usage:
python build_mortality_dataset.py \
    --root /path/to/mimic-project \
    --n-splits 5 \
    --seed 42 \
    --overwrite
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from build_diagnosis_dataset import KEYS, EHR_FEATURES, require, unique, read_official_splits, outcome_summary, coverage_tables

OUTCOME = 'mortality_48h'


def build_mortality_folds(studies, n_splits, seed):
    dev = studies.loc[studies.split.ne('test')].sort_values(KEYS).reset_index(drop=True)
    if dev.subject_id.nunique() < n_splits or dev[OUTCOME].nunique() != 2:
        raise ValueError('Insufficient development patients or classes for mortality CV')
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dev['cv_fold'] = -1
    for fold, (_, valid_idx) in enumerate(splitter.split(dev, dev[OUTCOME], dev.subject_id)):
        dev.loc[valid_idx, 'cv_fold'] = fold
    if dev.cv_fold.lt(0).any():
        raise AssertionError('Missing development fold')
    patients = dev[['subject_id', 'cv_fold']].drop_duplicates()
    test = studies.loc[studies.split.eq('test'), ['subject_id']].drop_duplicates().assign(cv_fold=-1)
    patients = pd.concat([patients, test], ignore_index=True)
    unique(patients, ['subject_id'], 'Mortality patient folds')
    return patients.sort_values('subject_id').reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/nfs/turbo/si-acastel/mimic-project'))
    p.add_argument('--ehr-dir', type=Path, default=None, help='Directory produced by build_ehr_features.py')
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
    ehr_dir = args.ehr_dir or args.root / 'derived/multimodal'
    out = args.output_dir or args.root / 'derived/mortality'
    if out.resolve() == ehr_dir.resolve() or out.resolve() == (args.root / 'derived/multimodal').resolve():
        p.error('Mortality output must be separate from diagnostic/EHR directory')
    split_path = args.splits or cxr / 'mimic-cxr-2.0.0-split.csv.gz'
    images_root = args.images_root or cxr / 'files'
    image_file = ehr_dir / 'cxr_image_index.parquet'
    ehr_file = ehr_dir / 'ehr_study_features.parquet'
    for path in (split_path, image_file, ehr_file):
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
    splits = read_official_splits(split_path)
    study = image[KEYS].drop_duplicates().merge(splits, on=KEYS, how='left', validate='one_to_one')
    if study.split.isna().any():
        raise ValueError(f'{int(study.split.isna().sum())} CXR studies lack official split')
    # Official test must be patient-disjoint from development. Train/validate may
    # share patients in source data; they are pooled for CV, preserving original tags.
    split_sets = study.groupby('subject_id')['split'].agg(lambda x: set(x))
    crossing_test = split_sets.apply(lambda s: 'test' in s and bool(s & {'train', 'validate'}))
    if crossing_test.any():
        raise ValueError(f'{int(crossing_test.sum())} patients cross official test/development boundary')

    ehr = pd.read_parquet(ehr_file)
    require(ehr, KEYS + ['hadm_id', 'study_datetime', 'study_datetime_max', OUTCOME] + EHR_FEATURES, 'EHR features')
    unique(ehr, KEYS, 'EHR features')
    # Upstream builder owns temporal validity; reject accidental duplicate labels/splits.
    prohibited = {'pneumonia', 'pneumothorax', 'Pneumonia', 'Pneumothorax'} | {'split', 'cv_fold', 'image_path', 'dicom_id'}
    prohibited |= {'deathtime', 'hospital_expire_flag', 'hours_to_death', 'hours_to_discharge', 'mortality_status', 'dischtime'}
    unexpected = sorted(prohibited.intersection(ehr.columns))
    if unexpected:
        raise ValueError(f'EHR table contains columns owned by final merge: {unexpected}')
    if ehr[KEYS].isna().any().any() or not (ehr[OUTCOME].isna() | ehr[OUTCOME].isin([0, 1])).all():
        raise ValueError('Invalid EHR keys or mortality labels')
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

    paired = study.loc[study.has_ehr & study[OUTCOME].isin([0, 1])].copy()
    if paired.empty:
        raise ValueError('No eligible mortality studies')
    if paired.study_datetime_max.isna().any():
        raise ValueError('Eligible mortality study lacks completion timestamp')
    paired[OUTCOME] = paired[OUTCOME].astype('int8')
    patients = build_mortality_folds(paired, args.n_splits, args.seed)
    paired = paired.merge(patients, on='subject_id', validate='many_to_one')
    paired_images = image.merge(paired[KEYS + ['split', 'cv_fold', OUTCOME, 'has_ehr']],
                                on=KEYS, how='inner', validate='many_to_one')
    counts = paired_images.groupby(KEYS).size().rename('image_count').reset_index()
    paired = paired.merge(counts, on=KEYS, how='left', validate='one_to_one')
    if paired.image_count.isna().any() or ('n_images' in paired and not paired.n_images.eq(paired.image_count).all()):
        raise ValueError('Image counts disagree with upstream feature table')

    outputs = {
        'shared_patient_folds.csv': patients.assign(cv_partition=np.where(patients.cv_fold.eq(-1), 'test', 'development')),
        'shared_cv_manifest.csv': paired[KEYS + ['split', 'cv_fold']].copy(),
        'multimodal_mortality_48h_studies.parquet': paired,
        'multimodal_mortality_48h_images.parquet': paired_images,
    }
    tables, issues = coverage_tables(paired, paired_images, [OUTCOME], args.n_splits)
    outputs.update(tables)
    report = {
        'official_split_source': str(split_path), 'ehr_source': str(ehr_file),
        'image_index_source': str(image_file),
        'cv': {'method': 'study-level StratifiedGroupKFold grouped by subject_id',
               'n_splits': args.n_splits, 'seed': args.seed, 'test_fold': -1,
               'cohort_filtered_before_cv': True},
        'all_studies': len(study), 'all_images': len(image),
        'linked_studies': int(study.has_ehr.sum()),
        'linked_missing_mortality': int((study.has_ehr & study[OUTCOME].isna()).sum()),
        'outcomes': {OUTCOME: outcome_summary(paired, paired_images, OUTCOME)},
        'class_balance_warnings': issues,
        'development_folds_trainable': not any(
            paired.loc[paired.cv_fold.eq(f), OUTCOME].nunique() != 2 or
            paired.loc[paired.cv_fold.ge(0) & paired.cv_fold.ne(f), OUTCOME].nunique() != 2
            for f in range(args.n_splits)),
        'test_has_both_classes': paired.loc[paired.cv_fold.eq(-1), OUTCOME].nunique() == 2,
        'notes': ['No CheXpert labels used.', 'Official test partition unchanged.',
                  'All eligible study images retained; image paths not checked.',
                  'Missing class warnings must be resolved before training/evaluation.']
    }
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
    if not report['development_folds_trainable']:
        raise SystemExit('Development folds lack both classes; inspect coverage reports before training.')


if __name__ == '__main__':
    main()
