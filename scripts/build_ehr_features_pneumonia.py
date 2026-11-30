#!/usr/bin/env python3
"""Build leakage-conscious pre-CXR EHR features for the fixed pneumonia cohort.

Uses charttime AND storetime <= CXR time; 24h lookback on charttime.
Preserves every manifest study and split.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path('/nfs/turbo/si-acastel/mimic-project')
TOP_LABS = [50983, 50971, 50902, 50912, 51006, 50882, 50868, 50931, 51221, 50960]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--window-hours', type=float, default=24)
    p.add_argument('--chunksize', type=int, default=1_000_000)
    p.add_argument('--out', type=Path, default=None)
    args = p.parse_args()
    root = args.root
    manifest_path = root/'Capstone/data/pneumonia_diagnosis_manifest.parquet'
    patients_path = root/'data_raw/mimiciv_3_1/physionet.org/files/mimiciv/3.1/hosp/patients.csv.gz'
    labs_path = root/'data_raw/mimiciv_3_1/physionet.org/files/mimiciv/3.1/hosp/labevents.csv.gz'
    output = args.out or root/'Capstone/data/ehr_pneumonia_top10labs_pre_cxr_24h.parquet'
    if args.window_hours <= 0: raise ValueError('window-hours must be positive')

    base = pd.read_parquet(manifest_path)
    required = {'subject_id','hadm_id','study_id','study_datetime','pneumonia_label','split'}
    if not required.issubset(base.columns): raise ValueError(f'Missing manifest columns: {required-set(base.columns)}')
    if base.study_id.duplicated().any(): raise ValueError('Manifest contains duplicate study_id')
    if base.groupby('subject_id').split.nunique().max() != 1: raise ValueError('Patient split leakage in manifest')
    if base[['study_id','hadm_id','study_datetime']].isna().any().any(): raise ValueError('Manifest has missing join/time fields')
    base = base[['subject_id','hadm_id','study_id','study_datetime','pneumonia_label','split']].copy()
    base['study_datetime'] = pd.to_datetime(base.study_datetime, errors='raise')
    base['hadm_id'] = base.hadm_id.astype('int64')
    base['subject_id'] = base.subject_id.astype('int64')
    base['study_id'] = base.study_id.astype('int64')
    if not base.pneumonia_label.isin([0,1]).all(): raise ValueError('Expected binary pneumonia labels')

    pats = pd.read_csv(patients_path, usecols=['subject_id','gender','anchor_age'])
    if pats.subject_id.duplicated().any(): raise ValueError('Duplicate patient IDs in patients table')
    pats['gender'] = pats.gender.map({'M':1.0,'F':0.0})
    base = base.merge(pats, on='subject_id', how='left', validate='many_to_one')
    join = base[['hadm_id','study_id','study_datetime']]
    admissions = set(join.hadm_id)
    window = pd.Timedelta(hours=args.window_hours)
    # One chunk aggregation per (study, lab), combined exactly via sum/count/min/max.
    parts = []
    for i, chunk in enumerate(pd.read_csv(labs_path, compression='gzip',
                        usecols=['hadm_id','itemid','charttime','storetime','valuenum'],
                        chunksize=args.chunksize), 1):
        chunk = chunk.dropna(subset=['hadm_id','itemid','charttime','storetime','valuenum'])
        chunk = chunk[chunk.hadm_id.isin(admissions) & chunk.itemid.isin(TOP_LABS)].copy()
        if chunk.empty: continue
        chunk['hadm_id'] = chunk.hadm_id.astype('int64')
        chunk['itemid'] = chunk.itemid.astype('int64')
        chunk['charttime'] = pd.to_datetime(chunk.charttime, errors='coerce')
        chunk['storetime'] = pd.to_datetime(chunk.storetime, errors='coerce')
        chunk = chunk.dropna(subset=['charttime','storetime'])
        if chunk.empty: continue
        merged = chunk.merge(join, on='hadm_id', how='inner', validate='many_to_many')
        merged = merged[(merged.charttime >= merged.study_datetime-window) &
                        (merged.charttime <= merged.study_datetime) &
                        (merged.storetime <= merged.study_datetime)]
        if merged.empty: continue
        agg = merged.groupby(['study_id','itemid'], as_index=False).valuenum.agg(['sum','count','min','max'])
        parts.append(agg)
        if i % 5 == 0: print(f'Processed {i} lab chunks', flush=True)
    if parts:
        all_agg = pd.concat(parts, ignore_index=True)
        totals = all_agg.groupby(['study_id','itemid'], as_index=False).agg(
            sum=('sum','sum'),count=('count','sum'),min=('min','min'),max=('max','max'))
        totals['mean'] = totals['sum']/totals['count']
        wide = totals.pivot(index='study_id',columns='itemid',values=['mean','min','max'])
        wide.columns = [f'lab_{item}_{stat}' for stat,item in wide.columns]
        wide = wide.reset_index()
    else:
        wide = pd.DataFrame({'study_id':pd.Series(dtype='int64')})
    result = base.merge(wide,on='study_id',how='left',validate='one_to_one')
    feature_cols = [f'lab_{item}_{stat}' for item in TOP_LABS for stat in ('mean','min','max')]
    for col in feature_cols:
        if col not in result: result[col] = np.nan
    for item in TOP_LABS:
        result[f'lab_{item}_missing'] = result[f'lab_{item}_mean'].isna().astype('int8')
    result['any_lab_available'] = result[[f'lab_{i}_mean' for i in TOP_LABS]].notna().any(axis=1).astype('int8')
    result = result[['subject_id','hadm_id','study_id','study_datetime','pneumonia_label','split',
                     'gender','anchor_age']+feature_cols+
                    [f'lab_{item}_missing' for item in TOP_LABS]+['any_lab_available']]
    assert len(result)==len(base) and result.study_id.is_unique
    assert result.groupby('subject_id').split.nunique().max()==1
    output.parent.mkdir(parents=True,exist_ok=True)
    result.to_parquet(output,index=False)
    print('Saved:',output,flush=True)
    print('Shape:',result.shape,flush=True)
    print('Split counts:\n'+result.groupby('split').agg(n=('study_id','size'), positives=('pneumonia_label','sum')).to_string(),flush=True)
    print('Studies with >=1 available lab:',int(result.any_lab_available.sum()),'/',len(result),flush=True)
    print('Missing demographics:',result[['gender','anchor_age']].isna().sum().to_dict(),flush=True)

if __name__=='__main__': main()
