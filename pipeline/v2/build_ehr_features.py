#!/usr/bin/env python3
"""Link all MIMIC-CXR studies to admissions and build time-safe study-level EHR features.

No diagnosis filtering, image selection, split creation, imputation, or scaling.
The final multimodal builder attaches official MIMIC-CXR splits and patient CV folds.

Outputs (under --out-dir):
  ehr_study_features.parquet     One row per uniquely admission-linked study; original and expanded features plus mortality_48h.
  study_link_audit.parquet       One row per CXR study, including exclusion reasons and mortality audit.
  cxr_image_index.parquet       One row per image, including timestamp and link status.
  ehr_build_report.json         Counts and feature coverage.

The index preserves all images, including studies that cannot be linked. The EHR
feature table includes only uniquely linked studies, regardless of lab availability.
Expanded EHR, including ICU vitals, uses the 24 hours before the first image.
Pass --exclude-icu to omit vitals or --feature-set original for the legacy table.
Both cohort builders carry the expanded predictors forward without changing splits.

Example usage:
python build_ehr_features.py \
    --root /path/to/mimic-project \
    --window-hours 24 \
    --chunksize 1000000 \
    --overwrite
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

TOP_LABS = (50983, 50971, 50902, 50912, 51006, 50882, 50868, 50931, 51221, 50960)
STATS = ('mean', 'min', 'max')
KEYS = ['subject_id', 'study_id']
BASELINE_FEATURES = ['anchor_age', 'gender'] + [
    f'lab_{item}_{stat}' for item in TOP_LABS for stat in STATS
]
EHR_FEATURES = BASELINE_FEATURES + [f'lab_{item}_missing' for item in TOP_LABS] + ['any_lab_available']

# MIMIC item IDs: verify against local dictionaries before extraction.
LABS = {51301: ('wbc', 'white blood'), 51256: ('neutrophils', 'neutrophil'),
        51244: ('lymphocytes', 'lymphocyte'), 50813: ('lactate', 'lactate'),
        50820: ('ph', '^ph$'), 50821: ('po2', '^po2$'), 50818: ('pco2', '^pco2$'),
        51265: ('platelets', 'platelet'), 51222: ('hemoglobin', 'hemoglobin'),
        50862: ('albumin', 'albumin'), 50889: ('crp', 'c-reactive'),
        51006: ('bun', 'urea nitrogen'), 50983: ('sodium', 'sodium'),
        50931: ('glucose', 'glucose'), 51221: ('hematocrit', 'hematocrit')}
VITALS = {220045: ('heart_rate', 'heart rate'), 220210: ('resp_rate', 'respiratory rate'),
          224690: ('resp_rate', 'respiratory rate'), 220277: ('spo2', 'o2 saturation|spo2'),
          220179: ('sbp', 'systolic'), 220050: ('sbp', 'systolic'),
          220180: ('dbp', 'diastolic'), 220051: ('dbp', 'diastolic'),
          220181: ('map', 'mean'), 220052: ('map', 'mean'),
          223761: ('temperature', 'temperature fahrenheit'),
          223762: ('temperature', 'temperature celsius')}
RANGES = {'heart_rate': (20, 300), 'resp_rate': (1, 100), 'spo2': (1, 100),
          'sbp': (20, 300), 'dbp': (10, 200), 'map': (10, 250), 'temperature': (25, 45)}
EXPANDED_STATS = ['mean', 'min', 'max', 'last', 'count', 'missing']


def expanded_columns(measurements, prefix):
    return [
        f'{prefix}_{name}_{stat}'
        for name in sorted({name for name, _ in measurements.values()})
        for stat in EXPANDED_STATS
    ]


EXPANDED_LAB_FEATURES = expanded_columns(LABS, 'v2_lab')
EXPANDED_VITAL_FEATURES = expanded_columns(VITALS, 'v2_vital')
EXPANDED_FEATURES = (
    EXPANDED_LAB_FEATURES + EXPANDED_VITAL_FEATURES + ['v2_age_at_study']
)


def expanded_ehr_features(frame):
    features = EHR_FEATURES + EXPANDED_LAB_FEATURES + ['v2_age_at_study']
    if set(EXPANDED_VITAL_FEATURES).intersection(frame.columns):
        features = EHR_FEATURES + EXPANDED_FEATURES
    missing = sorted(set(features) - set(frame.columns))
    if missing:
        raise ValueError(f'Missing expanded EHR features. Rebuild the cohort with expanded EHR: {missing}')
    return features


def validate_dictionary(path, mapping):
    d = pd.read_csv(path, usecols=['itemid', 'label']).set_index('itemid')
    for item, (_, pattern) in mapping.items():
        if item not in d.index or not re.search(pattern, str(d.loc[item, 'label']), re.I):
            raise ValueError(f'Dictionary mismatch: {item}: {d.loc[item, "label"] if item in d.index else "absent"}; expected {pattern}')

def extract_measurements(path, links, mapping, prefix, chunksize, vital=False):
    """Aggregate the measurements available in the 24 hours before the first image."""
    names = {item: name for item, (name, _) in mapping.items()}
    admission_ids = set(links.hadm_id)
    columns = ['subject_id', 'hadm_id', 'itemid', 'charttime', 'storetime', 'valuenum']
    group = KEYS + ['name']
    order = ['charttime', 'storetime', 'itemid', 'valuenum']
    summary = {
        'total': ('valuenum', 'sum'), 'count': ('valuenum', 'count'),
        'min': ('valuenum', 'min'), 'max': ('valuenum', 'max'),
    }
    window = pd.Timedelta(hours=24)
    partials, latest = [], []
    for index, chunk in enumerate(pd.read_csv(path, usecols=columns, chunksize=chunksize), 1):
        if index % 20 == 0:
            print(f'{prefix}: scanned {index} chunks', flush=True)
        events = chunk.loc[chunk.hadm_id.isin(admission_ids) & chunk.itemid.isin(names)].dropna().copy()
        if events.empty:
            continue
        events['valuenum'] = pd.to_numeric(events.valuenum, errors='coerce').astype(float)
        events = events.loc[np.isfinite(events.valuenum)].copy()
        events['name'] = events.itemid.map(names)
        if vital:
            fahrenheit = events.itemid.eq(223761)
            events.loc[fahrenheit, 'valuenum'] = (events.loc[fahrenheit, 'valuenum'] - 32) * 5 / 9
            lower = events.name.map({name: bounds[0] for name, bounds in RANGES.items()})
            upper = events.name.map({name: bounds[1] for name, bounds in RANGES.items()})
            events = events.loc[events.valuenum.between(lower, upper)].copy()
        else:
            events = events.loc[events.valuenum.ge(0)].copy()
        for column in ('charttime', 'storetime'):
            events[column] = pd.to_datetime(events[column], errors='coerce')
        matched = events.merge(links, on=['subject_id', 'hadm_id'], validate='many_to_many')
        matched = matched.loc[
            matched.charttime.between(matched.study_datetime - window, matched.study_datetime)
            & matched.storetime.le(matched.study_datetime)
        ]
        if not matched.empty:
            partials.append(matched.groupby(group, as_index=False).agg(**summary))
            latest.append(matched.sort_values(order).drop_duplicates(group, keep='last')[group + order])

    index = pd.MultiIndex.from_frame(links[KEYS])
    values = pd.DataFrame(index=index)
    if partials:
        totals = pd.concat(partials).groupby(group, as_index=False).agg(
            total=('total', 'sum'), count=('count', 'sum'), min=('min', 'min'), max=('max', 'max'))
        totals['mean'] = totals.total / totals['count']
        last = pd.concat(latest).sort_values(order).drop_duplicates(group, keep='last')
        totals = totals.merge(last[group + ['valuenum']], on=group, validate='one_to_one')
        totals = totals.rename(columns={'valuenum': 'last'})
        wide = totals.pivot(index=KEYS, columns='name', values=EXPANDED_STATS[:-1])
        wide.columns = [f'{prefix}_{name}_{stat}' for stat, name in wide.columns]
        values = wide.reindex(index)
    columns = expanded_columns(mapping, prefix)
    values = values.reindex(columns=columns)
    counts = [column for column in columns if column.endswith('_count')]
    means = [column for column in columns if column.endswith('_mean')]
    flags = [column.removesuffix('_mean') + '_missing' for column in means]
    values[counts] = values[counts].fillna(0)
    values[flags] = values[means].isna().astype('int8').to_numpy()
    return values.reset_index()


def add_expanded_features(features, hosp_root, include_icu, chunksize):
    links = features[KEYS + ['hadm_id', 'study_datetime']]
    labs = extract_measurements(hosp_root / 'labevents.csv.gz', links, LABS, 'v2_lab', chunksize)
    result = features.merge(labs, on=KEYS, how='left', validate='one_to_one')
    if include_icu:
        vitals = extract_measurements(hosp_root.parent / 'icu' / 'chartevents.csv.gz',
                                      links, VITALS, 'v2_vital', chunksize, vital=True)
        result = result.merge(vitals, on=KEYS, how='left', validate='one_to_one')
    patients = pd.read_csv(hosp_root / 'patients.csv.gz', usecols=['subject_id', 'anchor_year'])
    anchor_year = result[['subject_id']].merge(patients, on='subject_id', how='left',
                                                validate='many_to_one').anchor_year
    age_at_study = (result.anchor_age + result.study_datetime.dt.year - anchor_year).rename('v2_age_at_study')
    return pd.concat([result, age_at_study], axis=1)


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
        usecols=['subject_id', 'hadm_id', 'admittime', 'dischtime',
                 'deathtime', 'hospital_expire_flag'],
        parse_dates=['admittime', 'dischtime'])
    # Preserve malformed nonempty death timestamps as invalid, not missing.
    raw_death = admissions['deathtime'].copy()
    admissions['deathtime'] = pd.to_datetime(raw_death, errors='coerce')
    admissions['invalid_deathtime'] = raw_death.notna() & admissions.deathtime.isna()
    admissions['hospital_expire_flag'] = pd.to_numeric(admissions.hospital_expire_flag, errors='coerce')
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
                         'admittime', 'dischtime', 'hours_since_admission',
                         'deathtime', 'hospital_expire_flag', 'invalid_deathtime']].copy()
    require_unique(accepted, ['subject_id', 'study_id'], 'Accepted study-admission links')

    image_index = images[['subject_id', 'study_id', 'dicom_id', 'image_datetime', 'ViewPosition']].copy()
    image_index = image_index.merge(audit[['subject_id', 'study_id', 'match_status']],
                                    on=['subject_id', 'study_id'], validate='many_to_one')
    image_index = image_index.merge(accepted[['subject_id', 'study_id', 'hadm_id']],
                                    on=['subject_id', 'study_id'], how='left', validate='many_to_one')
    return accepted, audit, image_index


def derive_mortality_labels(links):
    """Label death within (0, 48] hours of study completion in the linked admission.

    Live discharge is negative even before 48 hours: this is index-admission
    mortality, not all-cause mortality. Invalid records retain missing labels.
    """
    result = links.copy()
    result['hours_to_death'] = (result.deathtime - result.study_datetime_max).dt.total_seconds() / 3600
    result['hours_to_discharge'] = (result.dischtime - result.study_datetime_max).dt.total_seconds() / 3600
    flag = result.hospital_expire_flag
    death = result.deathtime
    hours = result.hours_to_death
    malformed = result.invalid_deathtime.fillna(False)
    valid_death = (flag.eq(1) & death.notna() & ~malformed &
                   death.ge(result.admittime) & death.le(result.dischtime) & hours.gt(0))
    alive = flag.eq(0) & death.isna() & ~malformed
    positive = valid_death & hours.le(48)
    late = valid_death & hours.gt(48)
    result['mortality_48h'] = pd.Series(pd.NA, index=result.index, dtype='Int8')
    result.loc[positive, 'mortality_48h'] = 1
    result.loc[alive | late, 'mortality_48h'] = 0
    # Ordered conditions provide one mutually exclusive audit reason per study.
    conditions = [~flag.isin([0, 1]), malformed, flag.eq(0) & death.notna(),
                  flag.eq(1) & death.isna(),
                  flag.eq(1) & death.notna() & (death.lt(result.admittime) | death.gt(result.dischtime)),
                  flag.eq(1) & hours.le(0), positive, late, alive]
    statuses = ['invalid_expire_flag', 'invalid_deathtime', 'inconsistent_expire_flag',
                'missing_deathtime', 'death_outside_admission', 'death_before_or_at_study',
                'death_within_48h', 'death_after_48h', 'discharged_alive']
    result['mortality_status'] = np.select([c.fillna(False).to_numpy(dtype=bool) for c in conditions],
                                           statuses, default='indeterminate')
    return result


def attach_mortality_audit(audit, links):
    cols = ['subject_id', 'study_id', 'hadm_id', 'admittime', 'dischtime',
            'deathtime', 'hospital_expire_flag', 'invalid_deathtime', 'hours_to_death',
            'hours_to_discharge', 'mortality_48h', 'mortality_status']
    result = audit.merge(links[cols], on=['subject_id', 'study_id'], how='left', validate='one_to_one')
    result['mortality_status'] = result.mortality_status.fillna('not_linked_' + result.match_status)
    return result


def mortality_report(features, audit):
    eligible = features.loc[features.mortality_48h.notna()]
    positive = eligible.loc[eligible.mortality_48h.eq(1)]
    negative = eligible.loc[eligible.mortality_48h.eq(0)]
    pos_audit = audit.loc[audit.mortality_48h.eq(1).fillna(False)]
    def describe(values):
        return {str(k): float(v) if pd.notna(v) else None for k, v in values.describe().items()}
    def coverage(frame):
        return float(frame.any_lab_available.mean()) if len(frame) else None
    n_images = int(eligible.n_images.sum())
    return {
        'horizon_hours': 48, 'prediction_time': 'study_datetime_max',
        'definition': 'Death in linked admission strictly after study completion and within 48 hours inclusive; live discharge is negative',
        'eligible_studies': len(eligible), 'positive_studies': len(positive),
        'negative_studies': len(negative), 'missing_labels_linked': int(features.mortality_48h.isna().sum()),
        'missing_labels_all_studies': int(audit.mortality_48h.isna().sum()),
        'eligible_patients': int(eligible.subject_id.nunique()), 'eligible_admissions': int(eligible.hadm_id.nunique()),
        'positive_patients': int(positive.subject_id.nunique()), 'positive_admissions': int(positive.hadm_id.nunique()),
        'eligible_images': n_images, 'positive_images': int(positive.n_images.sum()),
        'negative_images': int(negative.n_images.sum()),
        'study_prevalence': len(positive) / len(eligible) if len(eligible) else None,
        'image_prevalence': int(positive.n_images.sum()) / n_images if n_images else None,
        'discharged_alive_within_48h': int((audit.mortality_status.eq('discharged_alive') & audit.hours_to_discharge.lt(48)).sum()),
        'status_counts': {str(k): int(v) for k, v in audit.mortality_status.value_counts().items()},
        'positive_hours_to_death': describe(pos_audit.hours_to_death),
        'positive_studies_per_patient': describe(positive.groupby('subject_id').size()),
        'positive_studies_per_admission': describe(positive.groupby('hadm_id').size()),
        'any_lab_available_fraction': {'positive': coverage(positive), 'negative': coverage(negative)},
    }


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
               'n_images', 'timestamp_span_minutes', 'admittime',
               'hours_since_admission', 'gender', 'anchor_age']
    result = result[columns + lab_features + missing_features + ['any_lab_available', 'mortality_48h']]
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
    p.add_argument('--feature-set', choices=['original', 'expanded'], default='expanded')
    icu = p.add_mutually_exclusive_group()
    icu.add_argument('--include-icu', dest='include_icu', action='store_true',
                     help='Add ICU vitals (default for expanded EHR)')
    icu.add_argument('--exclude-icu', dest='include_icu', action='store_false',
                     help='Omit ICU vitals from expanded EHR')
    p.set_defaults(include_icu=None)
    p.add_argument('--overwrite', action='store_true', help='Explicitly permit overwriting outputs')
    args = p.parse_args()
    if args.include_icu and args.feature_set != 'expanded':
        p.error('--include-icu requires expanded EHR')
    if args.include_icu is None:
        args.include_icu = args.feature_set == 'expanded'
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
    if args.include_icu and not (hosp_root.parent / 'icu' / 'chartevents.csv.gz').is_file():
        p.error('Missing ICU chartevents.csv.gz. Pass --exclude-icu to build expanded EHR without vitals.')
    if args.feature_set == 'expanded':
        validate_dictionary(hosp_root / 'd_labitems.csv.gz', LABS)
        if args.include_icu:
            validate_dictionary(hosp_root.parent / 'icu' / 'd_items.csv.gz', VITALS)
    links, audit, images = build_links(cxr_root / 'mimic-cxr-2.0.0-metadata.csv.gz',
                                      hosp_root / 'admissions.csv.gz')
    links = derive_mortality_labels(links)
    audit = attach_mortality_audit(audit, links)
    features = build_features(links, hosp_root / 'patients.csv.gz',
                              hosp_root / 'labevents.csv.gz', args.window_hours, args.chunksize)
    if args.feature_set == 'expanded':
        features = add_expanded_features(features, hosp_root, args.include_icu, args.chunksize)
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
        'feature_count': len(expanded_ehr_features(features)) if args.feature_set == 'expanded' else len(EHR_FEATURES),
        'feature_set': args.feature_set,
        'expanded_window_hours': 24 if args.feature_set == 'expanded' else None,
        'icu_vitals': args.include_icu,
        'missing_demographics': {k: int(v) for k, v in features[['gender', 'anchor_age']].isna().sum().items()},
        'mortality': mortality_report(features, audit),
        'note': 'Mortality label only; no radiographic labels or splits applied; pre-admission/ED studies outside admission window excluded from EHR table. No imputation or scaling.',
    }
    paths['report'].write_text(json.dumps(report, indent=2) + '\n')
    for name, path in paths.items():
        print(f'{name}: {path}', flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
