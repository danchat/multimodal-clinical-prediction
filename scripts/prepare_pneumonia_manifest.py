#!/usr/bin/env python3
"""Prepare one image per admission for pneumonia diagnosis, using frozen shared patient splits."""
from pathlib import Path
import json
import pandas as pd
ROOT=Path('/nfs/turbo/si-acastel/mimic-project')
D=ROOT/'Capstone/data'
C=ROOT/'data_raw/mimic-cxr-jpg_2_1_0_gcs'
links=pd.read_parquet(D/'study_to_hadm.parquet')
splits=pd.read_parquet(D/'patient_splits.parquet')
assert splits.subject_id.is_unique and links.study_id.is_unique
assert set(splits['split'])=={'train','val','test'}, f"Unexpected split names: {splits.split.unique()}"
images=pd.read_csv(C/'mimic-cxr-2.0.0-metadata.csv.gz',usecols=['subject_id','study_id','dicom_id','ViewPosition'])
images['ViewPosition']=images.ViewPosition.astype('string').str.upper().str.strip()
images=images[images.ViewPosition.isin(['AP','PA'])].copy()
images['rank']=images.ViewPosition.map({'PA':0,'AP':1})
images=images.sort_values(['study_id','rank','dicom_id']).drop_duplicates('study_id')
images['image_path']=[str(C/'files'/f'p{str(s)[:2]}'/f'p{s}'/f's{t}'/f'{i}.jpg') for s,t,i in zip(images.subject_id,images.study_id,images.dicom_id)]
cohort=links.merge(images[['subject_id','study_id','dicom_id','ViewPosition','image_path']],on=['subject_id','study_id'],validate='one_to_one')
# Pick index X-ray BEFORE seeing the labels.
cohort=cohort.sort_values(['hadm_id','study_datetime','study_id']).drop_duplicates('hadm_id')
labels=pd.read_csv(C/'mimic-cxr-2.0.0-chexpert.csv.gz',usecols=['subject_id','study_id','Pneumonia'])
assert labels.study_id.is_unique
cohort=cohort.merge(labels,on=['subject_id','study_id'],how='left',validate='one_to_one')
print('Index study label counts:',cohort.Pneumonia.value_counts(dropna=False).to_dict(),flush=True)
cohort=cohort[cohort.Pneumonia.isin([0,1])].copy()
cohort['pneumonia_label']=cohort.Pneumonia.astype('int8')
cohort=cohort.drop(columns=['Pneumonia'])
cohort=cohort.merge(splits[['subject_id','split']],on='subject_id',validate='many_to_one')
assert cohort.study_id.is_unique and cohort.hadm_id.is_unique
assert cohort.groupby('subject_id').split.nunique().max()==1
assert cohort.split.nunique()==3
out=D/'pneumonia_diagnosis_manifest.parquet'
if out.exists(): raise FileExistsError(f'Refusing to overwrite {out}')
cohort.to_parquet(out,index=False)
report={'total':len(cohort),'by_split':{k:{'rows':len(v),'positive':int(v.pneumonia_label.sum()),'negative':int((v.pneumonia_label==0).sum()),'patients':v.subject_id.nunique()} for k,v in cohort.groupby('split')}}
(D/'pneumonia_dataset_report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
print('Saved',out,flush=True)
