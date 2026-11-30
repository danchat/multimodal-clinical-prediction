#!/usr/bin/env python3
"""Link all MIMIC-CXR studies to admissions and build time-safe study-level EHR features.

No diagnosis filtering, image selection, split creation, imputation, or scaling.
The final multimodal builder attaches official MIMIC-CXR splits and patient CV folds.

Outputs (under --out-dir):
  ehr_study_features.parquet     One row per uniquely admission-linked study; 43 features.
  study_link_audit.parquet       One row per CXR study, including exclusion reasons.
  cxr_image_index.parquet       One row per image, including timestamp and link status.
  ehr_build_report.json         Counts and feature coverage.

The index preserves all images, including studies that cannot be linked. The EHR
feature table includes only uniquely linked studies, regardless of lab availability.

Example usage:

python build_ehr_features.py \
  --root /nfs/turbo/si-acastel/mimic-project \
  --out-dir /nfs/turbo/si-acastel/mimic-project/derived/multimodal
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TOP_LABS = (50983, 50971, 50902, 50912, 51006, 50882, 50868, 50931, 51221, 50960)
STATS = ('mean', 'min', 'max')


def parse_study_datetime(df: pd.DataFrame) -> pd.Series:
    dates = df['StudyDate'].astype('string').str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(8)
    times = df['StudyTime'].astype('string').str.strip()
    pieces = times.str.split('.', n=1, expand=True)
    whole = pieces[0].str.zfill(6)
    frac = pieces[1] if pieces.shape[1] > 1 else pd.Series('0', index=df.index, dtype='string')
    frac = frac.fillna('0').str.slice(0, 6).str.pad(6, side='right', fillchar='0')
    return pd.to_datetime(dates + whole + frac, format='%Y%m%d%H%M%S%f', errors='coerce')


def require_unique(df, cols, name):
    if df.duplicated(cols).any():
        raise ValueError(f'{name} has duplicate keys: {cols}')


def build_links(metadata_path, admissions_path):
    images = pd.read_csv(metadata_path,
        usecols=['subject_id', 'study_id', 'dicom_id', 'StudyDate', 'StudyTime', 'ViewPosition'],
        dtype={'StudyDate': 'string', 'StudyTime': 'string'})
    if images[['subject_id', 'study_id', 'dicom_id']].isna().any().any():
        raise ValueError('CXR metadata contains null identifiers')
    require_unique(images, ['dicom_id'], 'CXR image metadata')
    images['image_datetime'] = parse_study_datetime(images)
    studies = (images.groupby(['subject_id', 'study_id'], as_index=False)
        .agg(study_datetime=('image_datetime', 'min'),
             study_datetime_max=('image_datetime', 'max'),
             n_images=('dicom_id', 'size'),
             n_valid_timestamps=('image_datetime', 'count')))
    studies['all_timestamps_valid'] = studies.n_images.eq(studies.n_valid_timestamps)
    studies['timestamp_span_minutes'] = (studies.study_datetime_max - studies.study_datetime).dt.total_seconds() / 60
    require_unique(studies, ['subject_id', 'study_id'], 'CXR studies')

    admissions = pd.read_csv(admissions_path,
        usecols=['subject_id', 'hadm_id', 'admittime', 'dischtime'],
        parse_dates=['admittime', 'dischtime'])
    require_unique(admissions, ['hadm_id'], 'MIMIC admissions')
    candidates = studies.merge(admissions, on='subject_id', how='left', validate='many_to_many')
    valid = candidates.loc[
        candidates.all_timestamps_valid &
        candidates.study_datetime.ge(candidates.admittime) &
        candidates.study_datetime_max.le(candidates.dischtime)
    ].copy()
    counts = valid.groupby(['subject_id', 'study_id']).size().rename('n_matches').reset_index()
    audit = studies.merge(counts, on=['subject_id', 'study_id'], how='left', validate='one_to_one')
    audit['n_matches'] = audit.n_matches.fillna(0).astype('int32')
    audit['match_status'] = 'unmatched'
    audit.loc[~audit.all_timestamps_valid, 'match_status'] = 'invalid_timestamp'
    audit.loc[audit.n_matches.eq(1), 'match_status'] = 'matched'
    audit.loc[audit.n_matches.gt(1), 'match_status'] = 'ambiguous'

    accepted = valid.merge(counts.loc[counts.n_matches.eq(1), ['subject_id', 'study_id']],
                           on=['subject_id', 'study_id'], how='inner', validate='many_to_one')
    accepted['hours_since_admission'] = (accepted.study_datetime - accepted.admittime).dt.total_seconds() / 3600
    accepted = accepted[['subject_id', 'study_id', 'hadm_id', 'study_datetime',
                         'study_datetime_max', 'n_images', 'timestamp_span_minutes',
                         'admittime', 'dischtime', 'hours_since_admission']].copy()
    require_unique(accepted, ['subject_id', 'study_id'], 'Accepted study-admission links')

    image_index = images[['subject_id', 'study_id', 'dicom_id', 'image_datetime', 'ViewPosition']].copy()
    image_index = image_index.merge(audit[['subject_id', 'study_id', 'match_status']],
                                    on=['subject_id', 'study_id'], validate='many_to_one')
    image_index = image_index.merge(accepted[['subject_id', 'study_id', 'hadm_id']],
                                    on=['subject_id', 'study_id'], how='left', validate='many_to_one')
    return accepted, audit, image_index


def build_features(links, patients_path, labevents_path, window_hours, chunksize):
    patients = pd.read_csv(patients_path, usecols=['subject_id', 'gender', 'anchor_age'])
    require_unique(patients, ['subject_id'], 'MIMIC patients')
    patients['gender'] = patients.gender.map({'M': 1.0, 'F': 0.0})
    base = links.merge(patients, on='subject_id', how='left', validate='many_to_one')
    join = base[['hadm_id', 'study_id', 'study_datetime']].copy()
    admission_ids = set(join.hadm_id.astype('int64'))
    window = pd.Timedelta(hours=window_hours)
    partials = []
    print(f'Extracting labs for {len(base):,} linked studies across {len(admission_ids):,} admissions', flush=True)
    for i, chunk in enumerate(pd.read_csv(labevents_path,
        usecols=['hadm_id', 'itemid', 'charttime', 'storetime', 'valuenum'],
        chunksize=chunksize), 1):
        chunk = chunk.dropna(subset=['hadm_id', 'itemid', 'charttime', 'storetime', 'valuenum'])
        chunk = chunk.loc[chunk.hadm_id.isin(admission_ids) & chunk.itemid.isin(TOP_LABS)].copy()
        if chunk.empty:
            if i % 10 == 0: print(f'  scanned {i} chunks', flush=True)
            continue
        chunk['hadm_id'] = chunk.hadm_id.astype('int64')
        chunk['itemid'] = chunk.itemid.astype('int64')
        chunk['charttime'] = pd.to_datetime(chunk.charttime, errors='coerce')
        chunk['storetime'] = pd.to_datetime(chunk.storetime, errors='coerce')
        chunk = chunk.dropna(subset=['charttime', 'storetime'])
        merged = chunk.merge(join, on='hadm_id', how='inner', validate='many_to_many')
        merged = merged.loc[
            merged.charttime.ge(merged.study_datetime - window) &
            merged.charttime.le(merged.study_datetime) &
            merged.storetime.le(merged.study_datetime)
        ]
        if not merged.empty:
            part = merged.groupby(['study_id', 'itemid'], as_index=False).agg(
                lab_sum=('valuenum', 'sum'), lab_count=('valuenum', 'count'),
                lab_min=('valuenum', 'min'), lab_max=('valuenum', 'max'))
            partials.append(part)
        if i % 10 == 0: print(f'  scanned {i} chunks', flush=True)

    if partials:
        combined = pd.concat(partials, ignore_index=True)
        totals = combined.groupby(['study_id', 'itemid'], as_index=False).agg(
            lab_sum=('lab_sum', 'sum'), lab_count=('lab_count', 'sum'),
            lab_min=('lab_min', 'min'), lab_max=('lab_max', 'max'))
        totals['mean'] = totals.lab_sum / totals.lab_count
        wide = totals.pivot(index='study_id', columns='itemid', values=['mean', 'lab_min', 'lab_max'])
        wide.columns = [f'lab_{item}_{dict(mean="mean", lab_min="min", lab_max="max")[stat]}'
                        for stat, item in wide.columns]
        wide = wide.reset_index()
    else:
        wide = pd.DataFrame({'study_id': pd.Series(dtype='int64')})

    result = base.merge(wide, on='study_id', how='left', validate='one_to_one')
    lab_features = [f'lab_{item}_{stat}' for item in TOP_LABS for stat in STATS]
    for name in lab_features:
        if name not in result.columns:
            result[name] = np.nan
    missing_features = [f'lab_{item}_missing' for item in TOP_LABS]
    for item in TOP_LABS:
        result[f'lab_{item}_missing'] = result[f'lab_{item}_mean'].isna().astype('int8')
    result['any_lab_available'] = result[[f'lab_{item}_mean' for item in TOP_LABS]].notna().any(axis=1).astype('int8')
    columns = ['subject_id', 'study_id', 'hadm_id', 'study_datetime', 'study_datetime_max',
               'n_images', 'timestamp_span_minutes', 'admittime', 'dischtime',
               'hours_since_admission', 'gender', 'anchor_age']
    result = result[columns + lab_features + missing_features + ['any_lab_available']]
    if len(result) != len(links):
        raise AssertionError('Feature generation dropped or duplicated linked studies')
    require_unique(result, ['subject_id', 'study_id'], 'EHR feature table')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/nfs/turbo/si-acastel/mimic-project'))
    p.add_argument('--out-dir', type=Path, default=None)
    p.add_argument('--window-hours', type=float, default=24.0)
    p.add_argument('--chunksize', type=int, default=1_000_000)
    p.add_argument('--overwrite', action='store_true', help='Explicitly permit overwriting outputs')
    args = p.parse_args()
    if args.window_hours <= 0 or args.chunksize <= 0:
        p.error('--window-hours and --chunksize must be positive')
    root = args.root.expanduser()
    cxr_root = root / 'data_raw/mimic-cxr-jpg_2_1_0_gcs'
    hosp_root = root / 'data_raw/mimiciv_3_1/physionet.org/files/mimiciv/3.1/hosp'
    out = args.out_dir or root / 'derived/multimodal'
    paths = {
        'features': out / 'ehr_study_features.parquet',
        'audit': out / 'study_link_audit.parquet',
        'images': out / 'cxr_image_index.parquet',
        'report': out / 'ehr_build_report.json',
    }
    if not args.overwrite:
        existing = [str(path) for path in paths.values() if path.exists()]
        if existing:
            p.error('Refusing to overwrite existing outputs: ' + ', '.join(existing))
    for path in [cxr_root / 'mimic-cxr-2.0.0-metadata.csv.gz',
                 hosp_root / 'admissions.csv.gz', hosp_root / 'patients.csv.gz',
                 hosp_root / 'labevents.csv.gz']:
        if not path.is_file():
            p.error(f'Missing input: {path}')
    links, audit, images = build_links(cxr_root / 'mimic-cxr-2.0.0-metadata.csv.gz',
                                      hosp_root / 'admissions.csv.gz')
    features = build_features(links, hosp_root / 'patients.csv.gz',
                              hosp_root / 'labevents.csv.gz', args.window_hours, args.chunksize)
    out.mkdir(parents=True, exist_ok=True)
    features.to_parquet(paths['features'], index=False)
    audit.to_parquet(paths['audit'], index=False)
    images.to_parquet(paths['images'], index=False)
    report = {
        'linkage_rule': 'same subject_id; all image timestamps valid; earliest >= admittime; latest <= dischtime; exactly one matching admission',
        'ehr_rule': f'charttime in [{args.window_hours} hours before earliest image, earliest image] AND storetime <= earliest image',
        'total_images': int(len(images)), 'total_studies': int(len(audit)),
        'link_status': {str(k): int(v) for k, v in audit.match_status.value_counts().items()},
        'linked_studies': int(len(features)), 'linked_patients': int(features.subject_id.nunique()),
        'linked_admissions': int(features.hadm_id.nunique()),
        'linked_images': int(images.match_status.eq('matched').sum()),
        'multi_image_studies': int(features.n_images.gt(1).sum()),
        'studies_with_any_lab': int(features.any_lab_available.sum()),
        'feature_count': 43,
        'missing_demographics': {k: int(v) for k, v in features[['gender', 'anchor_age']].isna().sum().items()},
        'note': 'No labels or splits applied; pre-admission/ED studies outside admission window excluded from EHR table. No imputation or scaling.',
    }
    paths['report'].write_text(json.dumps(report, indent=2) + '\n')
    for name, path in paths.items():
        print(f'{name}: {path}', flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
