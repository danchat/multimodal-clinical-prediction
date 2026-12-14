"""Study-level age and recorded-sex evaluation with patient-cluster bootstrap."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODELS=['resnet50','xgboost','late_fusion','early_fusion','tri_branch']
KEYS=['subject_id','study_id']
METRICS=['auroc','auprc','sensitivity','specificity','precision','f1','brier']

def metrics(y,p):
    z=p>=.5
    tp=np.sum(z & (y==1)); fp=np.sum(z & (y==0)); tn=np.sum(~z & (y==0)); fn=np.sum(~z & (y==1))
    div=lambda a,b: a/b if b else np.nan
    both=len(np.unique(y))==2
    return np.array([roc_auc_score(y,p) if both else np.nan,average_precision_score(y,p) if both else np.nan,div(tp,tp+fn),div(tn,tn+fp),div(tp,tp+fp),div(2*tp,2*tp+fp+fn),np.mean((p-y)**2)])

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

def load(root,o,cohort):
    _,dem=paths(root,o,'v2')
    d=pd.read_parquet(dem,columns=KEYS+['split','cv_fold',o,'gender','v2_age_at_study'])
    d=d[d.split.eq('test') if cohort=='test' else d.split.isin(['train','validate'])].copy()
    d=d.rename(columns={o:'y_true'}).sort_values(KEYS).reset_index(drop=True)
    assert not d.duplicated(KEYS).any() and d.y_true.isin([0,1]).all(),dem
    assert d.groupby('subject_id').cv_fold.nunique().le(1).all(),dem
    assert d.cv_fold.isin([-1] if cohort=='test' else range(5)).all(),dem
    f=d.copy()
    for v in ['v1','v2']:
        if cohort=='test':
            path,_=paths(root,o,v)
            pred=pd.read_csv(path)
            sources=[(m,path,pred,m) for m in MODELS]
        else:
            sources=[]
            for m in MODELS:
                path=oof_path(root,o,v,m)
                pred=pd.read_csv(path)
                prob='fused_prob' if m=='late_fusion' and 'fused_prob' in pred else 'y_prob'
                sources.append((m,path,pred,prob))
        for m,path,pred,prob in sources:
            cols=KEYS+['y_true',prob]
            if cohort=='oof':
                fold='cv_fold' if 'cv_fold' in pred else 'fold'
                cols.append(fold)
            q=pred[cols].sort_values(KEYS).reset_index(drop=True)
            assert not q.duplicated(KEYS).any(),path
            pd.testing.assert_frame_equal(d[KEYS+['y_true']],q[KEYS+['y_true']],check_dtype=False)
            if cohort=='oof':
                assert np.array_equal(q[fold],d.cv_fold),path
            assert np.isfinite(q[prob]).all() and q[prob].between(0,1).all(),path
            f[v+'_'+m]=q[prob].to_numpy()
            print('Validated',path,flush=True)
    print(o,cohort,'image predictions identical:',np.allclose(f.v1_resnet50,f.v2_resnet50,atol=1e-10,rtol=0),flush=True)
    age=pd.to_numeric(f.v2_age_at_study,errors='coerce'); age=age.where(age>=0)
    f['age_group']=pd.cut(age,[-np.inf,45,65,80,np.inf],right=False,labels=['Under 45','45–64','65–79','80+']).astype('string').fillna('Unknown')
    # Do not guess numeric encoding; preserve unrecognized recorded values.
    sex=f.gender.astype('string').str.strip().str.upper()
    f['recorded_sex']=sex.replace({
        'F': 'Female',
        'FEMALE': 'Female',
        '0': 'Female',
        '0.0': 'Female',
        'M': 'Male',
        'MALE': 'Male',
        '1': 'Male',
        '1.0': 'Male'
    }).fillna('Unknown')
    print(o,'recorded sex counts:',f.recorded_sex.value_counts().to_dict(),flush=True)
    return f

def run(args):
    out=args.output_dir / args.cohort; out.mkdir(parents=True,exist_ok=True)
    rows=[]; cohorts=[]; comparisons=[]
    for o in ['pneumonia','pneumothorax','mortality_48h']:
        f=load(args.root,o,args.cohort)
        groups=[('overall','All',f)]
        for dim in ['age_group','recorded_sex']:
            groups.extend((dim,str(g),s) for g,s in f.groupby(dim,sort=False))
        for dim,g,s in groups:
            y=s.y_true.to_numpy(); n=len(s)
            ids=s.subject_id.to_numpy(); unique=np.unique(ids)
            clusters=[np.flatnonzero(ids==i) for i in unique]
            pos=len(np.unique(ids[y==1])); neg=len(np.unique(ids[y==0]))
            info=dict(cohort=args.cohort,outcome=o,dimension=dim,group=g,n_studies=n,n_patients=len(unique),positive_studies=int(y.sum()),positive_patients=pos,negative_patients=neg,prevalence=y.mean(),unstable=len(unique)<50 or min(pos,neg)<20)
            cohorts.append(info)
            print(o,dim,g,n,'studies',pos,'positive patients',flush=True)
            rng=np.random.default_rng(args.seed)
            patient_folds=s.drop_duplicates('subject_id').set_index('subject_id').loc[unique,'cv_fold'].to_numpy()
            strata=[np.flatnonzero(patient_folds==k) for k in np.unique(patient_folds)]
            draws=[np.concatenate([clusters[i] for st in strata for i in rng.choice(st,size=len(st),replace=True)]) for _ in range(args.bootstrap)]
            for m in MODELS:
                boots=[]; points=[]
                for v in ['v1','v2']:
                    p=s[v+'_'+m].to_numpy(); point=metrics(y,p)
                    boot=np.array([metrics(y[ix],p[ix]) for ix in draws])
                    if not len(draws): boot=np.empty((0,len(METRICS)))
                    boots.append(boot); points.append(point)
                    for j,k in enumerate(METRICS):
                        valid=boot[:,j][np.isfinite(boot[:,j])]
                        lo,hi=np.percentile(valid,[2.5,97.5]) if len(valid)>=max(20,.9*args.bootstrap) else (np.nan,np.nan)
                        rows.append(dict(**info,version=v,model=m,metric=k,value=point[j],ci_low=lo,ci_high=hi,valid_bootstraps=len(valid)))
                for j,k in enumerate(METRICS):
                    delta=boots[1][:,j]-boots[0][:,j]; valid=delta[np.isfinite(delta)]
                    lo,hi=np.percentile(valid,[2.5,97.5]) if len(valid)>=max(20,.9*args.bootstrap) else (np.nan,np.nan)
                    comparisons.append(dict(**info,model=m,metric=k,delta_v2_minus_v1=points[1][j]-points[0][j],ci_low=lo,ci_high=hi,valid_bootstraps=len(valid)))
    r=pd.DataFrame(rows); r.to_csv(out/'subgroup_metrics.csv',index=False)
    pd.DataFrame(cohorts).to_csv(out/'cohort_summary.csv',index=False)
    pd.DataFrame(comparisons).to_csv(out/'version_comparison.csv',index=False)
    gaps=[]
    for key,s in r[r.dimension!='overall'].groupby(['outcome','dimension','version','model','metric']):
        s=s[(s.group!='Unknown') & s.value.notna()]
        if len(s)>=2:
            lo=s.loc[s.value.idxmin()]; hi=s.loc[s.value.idxmax()]
            gaps.append(dict(zip(['outcome','dimension','version','model','metric'],key),gap=hi.value-lo.value,lowest_group=lo.group,highest_group=hi.group,any_unstable=bool(s.unstable.any()),groups_compared=len(s)))
    pd.DataFrame(gaps).to_csv(out/'subgroup_disparities.csv',index=False)
    for (o,dim,v,k),s in r[(r.dimension!='overall') & r.metric.isin(['auroc','auprc'])].groupby(['outcome','dimension','version','metric']):
        groups=list(s.group.unique()); fig,ax=plt.subplots(figsize=(9,max(3,len(groups)*1.1)))
        for i,m in enumerate(MODELS):
            for j,g in enumerate(groups):
                t=s[(s.model==m)&(s.group==g)].iloc[0]; yy=j+(i-2)*.14
                if np.isfinite(t.value):
                    line=ax.plot(t.value,yy,'o',color=f'C{i}',label=m if j==0 else None,markerfacecolor='none' if t.unstable else f'C{i}')[0]
                    if np.isfinite(t.ci_low): ax.hlines(yy,t.ci_low,t.ci_high,color=line.get_color())
        ax.set_yticks(range(len(groups)),groups); ax.set_xlim(0,1); ax.set_xlabel(k.upper()+' (95% patient-bootstrap CI)'); ax.set_title(f'{o} | {args.cohort} | {v} | {dim}'); ax.legend(handles=[plt.Line2D([],[],marker='o',linestyle='',color=f'C{i}',label=m) for i,m in enumerate(MODELS)],loc='upper center',bbox_to_anchor=(.5,-.15),ncol=3); fig.tight_layout()
        folder=out/'figures'/o; folder.mkdir(parents=True,exist_ok=True)
        for ext in ['png','pdf']: fig.savefig(folder/f'{v}_{dim}_{k}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    (out/'evaluation_metadata.json').write_text(json.dumps(dict(seed=args.seed,bootstrap=args.bootstrap,threshold=.5,age_bins=[45,65,80],unit='study',cohort=args.cohort,bootstrap_unit='patient within subgroup, stratified by fold',unstable='fewer than 50 patients or 20 positive or negative patients',ci_rule='at least 90% valid and at least 20 draws',auprc='average precision; undefined for single-class samples',gap='descriptive max minus min; no significance test',sex='MIMIC-IV recorded gender; 0=Female, 1=Male; unknown codes preserved',plots='open markers indicate unstable estimates'),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--cohort',choices=['test','oof'],required=True); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]); p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'outputs/age_sex_analysis'); p.add_argument('--bootstrap',type=int,default=1000); p.add_argument('--seed',type=int,default=42); args=p.parse_args(); run(args)
