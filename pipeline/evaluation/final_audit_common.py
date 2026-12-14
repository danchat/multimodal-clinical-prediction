import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
MODELS=['resnet50','xgboost','late_fusion','early_fusion','tri_branch']
KEYS=['subject_id','study_id']
OUTCOMES=['pneumonia','pneumothorax','mortality_48h']
VERSIONS=['v1','v2']
BRANCHES=['image','ehr','joint']
def paths(root,o,v):
    task = 'mortality' if o == 'mortality_48h' else 'diagnosis'
    return (root/'outputs'/v/'test_evaluation'/o/'test_study_predictions.csv',
            root/'derived'/v/task/f'multimodal_{o}_studies.parquet')

def oof_path(root,o,v,m):
    name={'resnet50':'image_only','xgboost':'ehr_only'}.get(m,m)
    folder=root/'outputs'/('shared' if m=='resnet50' else v)/name/o
    config='baseline' if o=='mortality_48h' else 'tuned'
    if m=='xgboost': folder=folder/(config if v=='v1' else 'expanded/regularized')
    if m=='late_fusion': folder=folder/(config if v=='v1' else 'regularized')
    return folder/'oof_study_predictions.csv'

def require(ok,msg):
    if not ok: raise ValueError(msg)

def load(root,o,cohort):
    _,p=paths(root,o,'v2')
    cols=KEYS+['split','cv_fold',o]
    d=pd.read_parquet(p,columns=cols).sort_values(KEYS).reset_index(drop=True)
    _,old=paths(root,o,'v1')
    q=pd.read_parquet(old,columns=cols).sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(d,q,check_dtype=False)
    require(not d.duplicated(KEYS).any(),str(p))
    require(d[o].isin([0,1]).all(),str(p))
    require(d.split.isin(['train','validate','test']).all(),str(p))
    require(d.assign(test=d.split.eq('test')).groupby('subject_id').test.nunique().le(1).all(),'Patient leakage')
    require(d.groupby('subject_id').cv_fold.nunique().le(1).all(),'Fold leakage')
    d=d[d.split.eq('test') if cohort=='test' else d.split.ne('test')].rename(columns={o:'y_true'}).reset_index(drop=True)
    require(d.cv_fold.isin([-1] if cohort=='test' else range(5)).all(),'Invalid fold')
    f=d.copy()
    for v in VERSIONS:
        for m in MODELS:
            path=paths(root,o,v)[0] if cohort=='test' else oof_path(root,o,v,m)
            q=pd.read_csv(path).sort_values(KEYS).reset_index(drop=True)
            pd.testing.assert_frame_equal(d[KEYS+['y_true']],q[KEYS+['y_true']],check_dtype=False)
            if cohort=='oof': require(np.array_equal(q['cv_fold' if 'cv_fold' in q else 'fold'],d.cv_fold),str(path))
            prob=m if cohort=='test' else ('fused_prob' if m=='late_fusion' and 'fused_prob' in q else 'y_prob')
            mapping={m:prob}
            if m=='tri_branch': mapping.update({b+'_branch':('tnf_'+b+'_branch' if cohort=='test' else b+'_prob') for b in BRANCHES})
            for name,col in mapping.items():
                x=q[col].to_numpy(dtype=float)
                require(np.isfinite(x).all() and ((x>=0)&(x<=1)).all(),f'{path}: {col}')
                f[v+'_'+name]=x
        require(np.allclose(f[v+'_tri_branch'],f[[v+'_'+b+'_branch' for b in BRANCHES]].mean(axis=1),atol=2e-6,rtol=0),'Branch mean mismatch')
    require(np.allclose(f.v1_resnet50,f.v2_resnet50,atol=1e-10,rtol=0),'Image prediction mismatch')
    return f

def scores(y,p):
    return dict(auroc=roc_auc_score(y,p),auprc=average_precision_score(y,p),brier=np.mean((p-y)**2),log_loss=log_loss(y,p,labels=[0,1]))

def parser():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]); p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--bootstrap',type=int,default=1000); p.add_argument('--seed',type=int,default=42); p.add_argument('--smoke',action='store_true'); return p

def datasets(a):
    for o in (OUTCOMES[:1] if a.smoke else OUTCOMES):
        for c in (['test'] if a.smoke else ['test','oof']):
            print(o,c,flush=True); yield o,c,load(a.root,o,c)
