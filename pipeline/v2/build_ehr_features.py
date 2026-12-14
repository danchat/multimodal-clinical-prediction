#!/usr/bin/env python3
"""Append time-safe clinical features to frozen V1 cohorts; never regenerate splits."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

KEYS = ['subject_id', 'study_id']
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
STATS = ['mean', 'min', 'max', 'last', 'count', 'missing']

def validate_dictionary(path, mapping):
    d = pd.read_csv(path, usecols=['itemid', 'label']).set_index('itemid')
    import re
    for item, (_, pattern) in mapping.items():
        if item not in d.index or not re.search(pattern, str(d.loc[item, 'label']), re.I):
            raise ValueError(f'Dictionary mismatch: {item}: {d.loc[item, "label"] if item in d.index else "absent"}; expected {pattern}')

def extract(path, links, mapping, prefix, chunksize, vital=False):
    """Reduce each chunk before combining; preserve true weighted means and latest time."""
    partials, latest = [], []
    ids = set(links.hadm_id)
    names = {k: v[0] for k, v in mapping.items()}
    cols = ['subject_id','hadm_id','itemid','charttime','storetime','valuenum']
    for i, c in enumerate(pd.read_csv(path, usecols=cols, chunksize=chunksize), 1):
        c = c.loc[c.hadm_id.isin(ids) & c.itemid.isin(mapping)].dropna(subset=cols).copy()
        if not c.empty:
            c['valuenum'] = pd.to_numeric(c.valuenum, errors='coerce')
            c = c.loc[np.isfinite(c.valuenum)].copy()
            c['name'] = c.itemid.map(names)
            if vital:
                f = c.itemid.eq(223761)
                c.loc[f,'valuenum'] = (c.loc[f,'valuenum'] - 32) * 5/9
                lo = c.name.map({k:v[0] for k,v in RANGES.items()})
                hi = c.name.map({k:v[1] for k,v in RANGES.items()})
                c = c.loc[c.valuenum.between(lo,hi)].copy()
            else:
                c = c.loc[c.valuenum.ge(0)].copy()
            for col in ['charttime','storetime']:
                c[col] = pd.to_datetime(c[col], errors='coerce')
            m = c.merge(links, on=['subject_id','hadm_id'], validate='many_to_many')
            m = m.loc[m.charttime.ge(m.study_datetime-pd.Timedelta(hours=24)) &
                      m.charttime.le(m.study_datetime) & m.storetime.le(m.study_datetime)]
            if not m.empty:
                group = KEYS+['name']
                partials.append(m.groupby(group, as_index=False).agg(total=('valuenum','sum'), count=('valuenum','count'), min=('valuenum','min'), max=('valuenum','max')))
                latest.append(m.sort_values(['charttime','storetime','itemid','valuenum']).drop_duplicates(group, keep='last')[group+['charttime','storetime','itemid','valuenum']])
        if i % 20 == 0: print(f'{prefix}: scanned {i} chunks', flush=True)
    out = links[KEYS].copy()
    if partials:
        group = KEYS+['name']
        a = pd.concat(partials).groupby(group, as_index=False).agg(total=('total','sum'),count=('count','sum'),min=('min','min'),max=('max','max'))
        a['mean'] = a.total/a['count']
        last = pd.concat(latest).sort_values(['charttime','storetime','itemid','valuenum']).drop_duplicates(group,keep='last')
        a = a.merge(last[group+['valuenum']],on=group,validate='one_to_one').rename(columns={'valuenum':'last'})
        w = a.pivot(index=KEYS,columns='name',values=STATS[:-1])
        w.columns = [f'{prefix}_{name}_{stat}' for stat,name in w.columns]
        out = out.merge(w.reset_index(),on=KEYS,how='left',validate='one_to_one')
    for name in sorted(set(names.values())):
        for stat in STATS[:-1]:
            col = f'{prefix}_{name}_{stat}'
            if col not in out: out[col] = np.nan
            if stat == 'count': out[col] = out[col].fillna(0)
        out[f'{prefix}_{name}_missing'] = out[f'{prefix}_{name}_mean'].isna().astype('int8')
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--task',choices=['diagnosis','mortality'],required=True)
    p.add_argument('--v1-dir',type=Path)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--include-icu',action='store_true',help='Explicitly enable ICU charted vitals; missing for other patients')
    p.add_argument('--chunksize',type=int,default=1_000_000)
    a=p.parse_args()
    repo = Path(__file__).resolve().parents[2]
    a.v1_dir = a.v1_dir or repo / "derived/v1" / a.task
    a.output_dir = a.output_dir or repo / "derived/v2" / a.task
    outcomes = ["pneumonia", "pneumothorax"] if a.task == "diagnosis" else ["mortality_48h"]
    if a.output_dir.resolve()==a.v1_dir.resolve() or a.output_dir.exists(): p.error('Choose a new, nonexistent output directory')
    if a.chunksize<=0: p.error('chunksize must be positive')
    raw=a.root/'data_raw/mimiciv_3_1/physionet.org/files/mimiciv/3.1'
    hosp=raw/'hosp'; icu=raw/'icu'
    validate_dictionary(hosp/'d_labitems.csv.gz',LABS)
    if a.include_icu: validate_dictionary(icu/'d_items.csv.gz',VITALS)
    frames={o:pd.read_parquet(a.v1_dir/f'multimodal_{o}_studies.parquet') for o in outcomes}
    cols=KEYS+['hadm_id','study_datetime']
    links=pd.concat([f[cols] for f in frames.values()]).drop_duplicates()
    if links.duplicated(KEYS).any() or links.isna().any().any(): raise ValueError('Invalid frozen links')
    links['study_datetime']=pd.to_datetime(links.study_datetime)
    extra=extract(hosp/'labevents.csv.gz',links,LABS,'v2_lab',a.chunksize)
    if a.include_icu:
        extra=extra.merge(extract(icu/'chartevents.csv.gz',links,VITALS,'v2_vital',a.chunksize,True),on=KEYS,validate='one_to_one')
    # Age at study, using the patient's shifted anchor year (approximate to one year).
    patients=pd.read_csv(hosp/'patients.csv.gz',usecols=['subject_id','anchor_age','anchor_year'])
    age=links.merge(patients,on='subject_id',validate='many_to_one')
    age['v2_age_at_study']=age.anchor_age+age.study_datetime.dt.year-age.anchor_year
    extra=extra.merge(age[KEYS+['v2_age_at_study']],on=KEYS,validate='one_to_one')
    a.output_dir.mkdir(parents=True)
    import shutil
    for name in ['shared_patient_folds.csv','shared_cv_manifest.csv']:
        shutil.copyfile(a.v1_dir/name,a.output_dir/name)
    features=[c for c in extra if c not in KEYS]
    (a.output_dir/'added_features.json').write_text(json.dumps(features,indent=2))
    for o,f in frames.items():
        g=f.merge(extra,on=KEYS,how='left',validate='one_to_one',sort=False)
        pd.testing.assert_frame_equal(g[f.columns].reset_index(drop=True),f.reset_index(drop=True))
        g.to_parquet(a.output_dir/f'multimodal_{o}_studies.parquet',index=False)
        dev=g.loc[g.split.ne('test')]
        coverage=pd.DataFrame({'feature':features,'development_nonmissing_fraction':[dev[c].notna().mean() for c in features]})
        coverage.to_csv(a.output_dir/f'{o}_development_coverage.csv',index=False)
        print(o,len(g),'studies; preserved all original columns and rows',flush=True)
    (a.output_dir/'build_metadata.json').write_text(json.dumps({'source':str(a.v1_dir.resolve()),'window_hours':24,'icu_vitals':a.include_icu,'lab_mapping':LABS,'vital_mapping':VITALS if a.include_icu else {},'note':'No fitting; ICU coverage is selective; blood gas specimen not restricted to arterial.'},indent=2))

if __name__=='__main__': main()
