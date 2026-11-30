#!/usr/bin/env python3
"""Link MIMIC-CXR studies to MIMIC-IV hospital admissions

This script reads only metadata and admissions (no images/labs).
Matching rule: same subject_id and admittime <= study_datetime <= dischtime.
Unmatched studies are retained in the audit
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_study_datetime(df: pd.DataFrame) -> pd.Series:
    # StudyTime is HHMMSS.fff; pandas may infer numeric, losing leading zeros.
    dates = df['StudyDate'].astype('string').str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(8)
    times = df['StudyTime'].astype('string').str.strip()
    # Split fractional seconds, normalize HHMMSS to exactly six digits.
    parts = times.str.split('.', n=1, expand=True)
    whole = parts[0].str.zfill(6)
    fraction = parts[1] if parts.shape[1] > 1 else pd.Series('0', index=df.index)
    fraction = fraction.fillna('0').str.slice(0, 6).str.pad(6, side='right', fillchar='0')
    combined = dates + whole + fraction
    return pd.to_datetime(combined, format='%Y%m%d%H%M%S%f', errors='coerce')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path('/nfs/turbo/si-acastel/mimic-project'))
    args = parser.parse_args()
    root = args.project_root
    cxr_path = root / 'data_raw/mimic-cxr-jpg_2_1_0_gcs/mimic-cxr-2.0.0-metadata.csv.gz'
    admissions_path = root / 'data_raw/mimiciv_3_1/physionet.org/files/mimiciv/3.1/hosp/admissions.csv.gz'
    out = root / 'Capstone/data'
    out.mkdir(parents=True, exist_ok=True)

    print('Reading CXR metadata...', flush=True)
    images = pd.read_csv(cxr_path, usecols=['dicom_id', 'subject_id', 'study_id', 'StudyDate', 'StudyTime'], dtype={'StudyDate': 'string', 'StudyTime': 'string'})
    images['study_datetime'] = parse_study_datetime(images)
    if images['dicom_id'].duplicated().any():
        raise ValueError('Duplicate dicom_id in metadata')
    # Different images within one study can have different acquisition times.
    # Keep both endpoints and require every image timestamp to be valid.
    studies = (images.groupby(['subject_id', 'study_id'], as_index=False)
        .agg(study_datetime=('study_datetime', 'min'),
             study_datetime_max=('study_datetime', 'max'),
             n_images=('dicom_id', 'size'),
             n_valid_timestamps=('study_datetime', 'count')))
    studies['all_timestamps_valid'] = studies['n_images'].eq(studies['n_valid_timestamps'])
    studies['timestamp_span_minutes'] = (
        studies['study_datetime_max'] - studies['study_datetime']
    ).dt.total_seconds() / 60
    if studies.duplicated(['subject_id', 'study_id']).any():
        raise AssertionError('Study keys are not unique')
    print(f"Studies with differing image times: "
          f"{int(studies['timestamp_span_minutes'].gt(0).sum()):,}", flush=True)
    print('Timestamp span (minutes), among differing studies:',
          studies.loc[studies['timestamp_span_minutes'].gt(0),
                      'timestamp_span_minutes'].describe(percentiles=[.5, .9, .99]).to_dict(),
          flush=True)

    print('Reading admissions...', flush=True)
    admissions = pd.read_csv(admissions_path, usecols=['subject_id', 'hadm_id', 'admittime', 'dischtime'], parse_dates=['admittime', 'dischtime'])
    if admissions['hadm_id'].duplicated().any():
        raise ValueError('Duplicate hadm_id in admissions')

    # Merge on subject_id only, then enforce the admission time window.
    # This is practical for metadata-sized tables; does not load raw clinical events.
    print('Matching studies to admission windows...', flush=True)
    candidates = studies.merge(admissions, on='subject_id', how='left', validate='many_to_many')
    valid = candidates.loc[
        candidates['all_timestamps_valid']
        & candidates['study_datetime'].notna()
        & candidates['study_datetime_max'].notna()
        & candidates['admittime'].notna()
        & candidates['dischtime'].notna()
        & candidates['study_datetime'].ge(candidates['admittime'])
        & candidates['study_datetime_max'].le(candidates['dischtime'])
    ].copy()
    counts = valid.groupby(['subject_id', 'study_id']).size().rename('n_matches').reset_index()
    audit = studies.merge(counts, on=['subject_id', 'study_id'], how='left', validate='one_to_one')
    audit['n_matches'] = audit['n_matches'].fillna(0).astype('int32')
    audit['match_status'] = 'unmatched'
    audit.loc[~audit['all_timestamps_valid'], 'match_status'] = 'invalid_timestamp'
    audit.loc[audit['n_matches'] == 1, 'match_status'] = 'matched'
    audit.loc[audit['n_matches'] > 1, 'match_status'] = 'ambiguous'

    accepted = valid.merge(counts.loc[counts['n_matches'] == 1, ['subject_id', 'study_id']], on=['subject_id', 'study_id'], how='inner', validate='many_to_one')
    accepted['hours_since_admission'] = (accepted['study_datetime'] - accepted['admittime']).dt.total_seconds() / 3600
    accepted['match_status'] = 'matched'
    accepted = accepted[['subject_id', 'hadm_id', 'study_id', 'study_datetime', 'study_datetime_max', 'n_images', 'timestamp_span_minutes', 'admittime', 'dischtime', 'hours_since_admission', 'match_status']].sort_values(['subject_id', 'study_datetime', 'study_id'])
    if accepted.duplicated(['subject_id', 'study_id']).any():
        raise AssertionError('Accepted links contain duplicate studies')

    images_out = images[['subject_id', 'study_id', 'dicom_id', 'study_datetime']].copy()
    accepted.to_parquet(out / 'study_to_hadm.parquet', index=False)
    audit.sort_values(['subject_id', 'study_id']).to_parquet(out / 'study_link_audit.parquet', index=False)
    images_out.to_parquet(out / 'cxr_image_index.parquet', index=False)

    report = {
        'total_images': int(len(images)),
        'total_studies': int(len(studies)),
        'studies_with_different_image_times': int(studies['timestamp_span_minutes'].gt(0).sum()),
        'studies_with_invalid_image_timestamps': int((~studies['all_timestamps_valid']).sum()),
        'timestamp_span_minutes_quantiles': {str(k): float(v) for k, v in studies['timestamp_span_minutes'].dropna().quantile([0.5, 0.9, 0.99, 1.0]).items()},
        'total_patients_with_cxr': int(studies['subject_id'].nunique()),
        'total_admissions': int(len(admissions)),
        'study_match_status_counts': {str(k): int(v) for k, v in audit['match_status'].value_counts().items()},
        'matched_admissions': int(accepted['hadm_id'].nunique()),
        'matched_patients': int(accepted['subject_id'].nunique()),
        'rule': 'same subject_id; all image timestamps valid; admittime <= earliest image and latest image <= dischtime; exactly one admission',
        'caution': 'Pre-admission ED images are not linked; downstream prognosis features must be restricted to the prediction time.'
    }
    (out / 'study_link_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    print('Saved:', out / 'study_to_hadm.parquet')
    print('Saved:', out / 'study_link_audit.parquet')
    print('Saved:', out / 'cxr_image_index.parquet')
    print('Saved:', out / 'study_link_report.json')


if __name__ == '__main__':
    main()
