#!/usr/bin/env python3
"""Train expanded EHR XGBoost using frozen V1 folds; explicit separate test mode."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.v1.train_ehr_only import BASELINE_FEATURES, load_cohort, metrics, get_xgb_params, sha256_file

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path)
    p.add_argument('--v1-dir',type=Path)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--outcome',choices=['pneumonia','pneumothorax','mortality_48h'],required=True)
    p.add_argument('--feature-set',choices=['original','missingness','expanded'],default='expanded')
    p.add_argument('--config',choices=['baseline','tuned','regularized'],default='regularized')
    p.add_argument('--n-jobs',type=int,default=8)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--evaluate-test',action='store_true')
    a=p.parse_args()
    repo=Path(__file__).resolve().parents[2]
    task='mortality' if a.outcome=='mortality_48h' else 'diagnosis'
    a.data_dir=a.data_dir or repo/'derived/v2'/task
    a.v1_dir=a.v1_dir or repo/'derived/v1'/task
    a.output_dir=a.output_dir or repo/'outputs/v2/ehr_only'
    if task=='mortality' and a.config=='tuned':
        p.error('Mortality uses baseline or regularized configurations')
    if task=='mortality' and a.evaluate_test:
        p.error('Use the dedicated held-out mortality evaluator')
    name=f'multimodal_{a.outcome}_studies.parquet'
    path=a.data_dir/name; original=a.v1_dir/name
    full=pd.read_parquet(path); old=pd.read_parquet(original)
    pd.testing.assert_frame_equal(full[old.columns],old)
    manifest=a.data_dir/'shared_patient_folds.csv'
    if sha256_file(manifest)!=sha256_file(a.v1_dir/manifest.name): raise ValueError('Fold manifest changed')
    folds=pd.read_csv(manifest,usecols=['subject_id','cv_fold'])
    check=full[['subject_id','cv_fold']].merge(folds,on='subject_id',validate='many_to_one',suffixes=('','_manifest'),how='left')
    if not check.cv_fold.eq(check.cv_fold_manifest).all(): raise ValueError('Fold mismatch')
    dev,n_test=load_cohort(path,a.outcome,5)
    features=list(BASELINE_FEATURES)
    if a.feature_set!='original': features += [c for c in old if c.startswith('lab_') and c.endswith('_missing')]+['any_lab_available']
    if a.feature_set=='expanded': features += json.loads((a.data_dir/'added_features.json').read_text())
    if len(set(features))!=len(features): raise ValueError('Duplicate features')
    run=a.output_dir/a.outcome/a.feature_set/a.config
    provenance={'dataset_sha256':sha256_file(path),'v1_sha256':sha256_file(original),'manifest_sha256':sha256_file(manifest),'features':features,'seed':a.seed}
    if a.evaluate_test:
        summary=json.loads((run/'summary.json').read_text())
        if summary['provenance']!=provenance: raise ValueError('Training provenance mismatch')
        dest=run/'test'; dest.mkdir(exist_ok=False)
        test=full.loc[full.split.eq('test')].copy()
        probs=[]
        for k in range(5):
            pipe=joblib.load(run/f'fold_{k}_model.joblib')
            probs.append(pipe.predict_proba(test[list(pipe.feature_names_in_)].replace([np.inf,-np.inf],np.nan))[:,1])
        pred=test[['subject_id','study_id','hadm_id','split','cv_fold']].copy()
        pred['y_true']=test[a.outcome].to_numpy(); pred['y_prob']=np.mean(probs,axis=0)
        pred.to_csv(dest/'test_study_predictions.csv',index=False)
        result=metrics(pred.y_true,pred.y_prob)
        (dest/'test_metrics.json').write_text(json.dumps(result,indent=2)); print(result); return
    run.mkdir(parents=True,exist_ok=False)
    params=get_xgb_params(a.outcome,a.config) if a.config!='regularized' else dict(n_estimators=500,max_depth=3,learning_rate=.03,subsample=.8,colsample_bytree=.8,reg_lambda=5,min_child_weight=10,reg_alpha=.1)
    rows=[]; predictions=[]
    for k in range(5):
        train=dev.loc[dev.cv_fold.ne(k)]; val=dev.loc[dev.cv_fold.eq(k)]
        if set(train.subject_id)&set(val.subject_id): raise ValueError('Patient leakage')
        if train[a.outcome].nunique()!=2 or val[a.outcome].nunique()!=2: raise ValueError('Missing class')
        x=train[features].replace([np.inf,-np.inf],np.nan)
        # Drop only features entirely missing in this training fold; save exact schema in pipeline.
        active=x.columns[x.notna().any()].tolist()
        pipe=Pipeline([('prep',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())])),('clf',XGBClassifier(**params,objective='binary:logistic',eval_metric='logloss',tree_method='hist',random_state=a.seed,n_jobs=a.n_jobs))])
        pipe.fit(x[active],train[a.outcome])
        prob=pipe.predict_proba(val[active].replace([np.inf,-np.inf],np.nan))[:,1]
        result=metrics(val[a.outcome],prob); result.update(fold=k,train_logloss=metrics(train[a.outcome],pipe.predict_proba(x[active])[:,1])['logloss'],n_features=len(active))
        rows.append(result); print(result,flush=True)
        joblib.dump(pipe,run/f'fold_{k}_model.joblib')
        pred=val[['subject_id','study_id','hadm_id','split','cv_fold']].copy(); pred['outcome']=a.outcome; pred['y_true']=val[a.outcome].to_numpy(); pred['y_prob']=prob; predictions.append(pred)
    oof=pd.concat(predictions).sort_values(['subject_id','study_id'])
    if len(oof)!=len(dev) or oof.duplicated(['subject_id','study_id']).any(): raise ValueError('Invalid OOF coverage')
    oof.to_csv(run/'oof_study_predictions.csv',index=False); pd.DataFrame(rows).to_csv(run/'fold_metrics.csv',index=False)
    summary={'provenance':provenance,'outcome':a.outcome,'config':a.config,'feature_set':a.feature_set,'params':params,'n_test_excluded':n_test,'test_evaluated':False,'oof_metrics':metrics(oof.y_true,oof.y_prob)}
    (run/'summary.json').write_text(json.dumps(summary,indent=2)); (run/'feature_names.json').write_text(json.dumps(features,indent=2)); print(summary['oof_metrics'])
if __name__=='__main__': main()
