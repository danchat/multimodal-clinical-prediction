#!/usr/bin/env python3
"""Probability-space permutation SHAP for the selected model; optional native TreeSHAP.

Example usage:
python generate_shap_v2.py \
  --outcome pneumonia \
  --model tri_branch \
  --split test \
  --data-dir derived/multimodal_v2 --image-data-dir derived/multimodal \
  --evaluation-dir outputs/test_evaluation/pneumonia \
  --image-checkpoint-dir outputs/resnet50_pneumonia \
  --tri-branch-dir outputs/tri_branch_pneumonia \
  --output-dir outputs/interpretability/pneumonia/shap \
  --method permutation \
  --samples 100 \
  --background-size 20 \
  --permutations 5 \
  --plotly
"""
from interpretability_utils import Context, parser, KEYS, resolve_paths
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABS=dict(zip('50983 50971 50902 50912 51006 50882 50868 50931 51221 50960'.split(), 'Sodium|Potassium|Chloride|Creatinine|BUN|Bicarbonate|Anion gap|Glucose|Hematocrit|Magnesium'.split('|')))
def friendly(f):
    if f.startswith('lab_'):
        parts=f.split('_'); code=parts[1]; return LABS.get(code,code) + (' ('+parts[2]+')' if len(parts)>2 else '')
    return {'anchor_age':'Age','gender':'Sex (M=1, F=0)','any_lab_available':'Any lab available'}.get(f,f)

def main():
    p=parser(__doc__); p.add_argument('--method',choices=['permutation','tree'],default='permutation'); p.add_argument('--top',type=int,default=15); p.add_argument('--samples',type=int,default=100); p.add_argument('--background-size',type=int,default=20); p.add_argument('--permutations',type=int,default=5); p.add_argument('--plotly',action='store_true'); a=p.parse_args(); resolve_paths(a, "shap")
    if a.model=='resnet50': p.error('ResNet50 has no EHR input')
    if a.method=='tree' and a.model!='xgboost': p.error('Native TreeSHAP only supports XGBoost')
    if min(a.samples,a.background_size,a.permutations,a.top,a.cases_per_category)<1: p.error('Counts must be positive')
    c=Context(a); features=c.features; rng=np.random.default_rng(a.seed)
    cases=c.cases(); sample=c.studies.sample(min(a.samples,len(c.studies)),random_state=a.seed); cohort=pd.concat([sample,cases]).drop_duplicates(KEYS)
    # Mask all summaries for each clinical variable together. Link duplicate
    # original/expanded lab measurements and the two age representations.
    groups={f:[f] for f in features}
    if a.method=='permutation':
        import shap
        groups={}
        aliases={'sodium':'50983','potassium':'50971','chloride':'50902','creatinine':'50912','bun':'51006','bicarbonate':'50882','anion_gap':'50868','glucose':'50931','hematocrit':'51221','magnesium':'50960'}
        for f in features:
            if f=='any_lab_available': continue
            if f.startswith('lab_'): key='lab_'+f.split('_')[1]
            elif f.startswith('v2_lab_'):
                name=f[len('v2_lab_'):].rsplit('_',1)[0]
                key='lab_'+aliases[name] if name in aliases else 'v2_lab_'+name
            elif f.startswith('v2_vital_'): key=f.rsplit('_',1)[0]
            elif f in ('anchor_age','v2_age_at_study'): key='anchor_age'
            else: key=f
            groups.setdefault(key,[]).append(f)
    names=list(groups); records=[]; vals=[]; rawvals=[]
    for _,row in cohort.iterrows():
        raw=pd.DataFrame([row[features].to_dict()]); prepared=c.prepare(row); pred=float(c.predict(prepared,raw)[0]); c.check(row,pred)
        if a.method=='tree':
            import xgboost as xgb
            contributions=[]
            for fold,_ in prepared:
                clf=fold.pipe.named_steps['clf']; z=fold.pipe.named_steps['prep'].transform(raw[fold.pipe_features])
                booster=clf.get_booster(); best=booster.attr('best_iteration'); rounds=(0,int(best)+1) if best is not None else (0,0)
                dm=xgb.DMatrix(z,feature_names=booster.feature_names); v=booster.predict(dm,pred_contribs=True,iteration_range=rounds)[0]
                margin=booster.predict(dm,output_margin=True,iteration_range=rounds)[0]
                if not np.isclose(v.sum(),margin,atol=1e-4): raise ValueError('TreeSHAP additivity failed')
                aligned=np.zeros(len(features)+1)
                for j,f in enumerate(fold.pipe_features): aligned[features.index(f)]=v[j]
                aligned[-1]=v[-1]
                contributions.append(aligned)
            v=np.mean(contributions,axis=0); phi=v[:-1]; base=v[-1]; target=v.sum()
        else:
            bg=c.background
            if a.split=='development': bg=bg[bg.cv_fold.ne(row.cv_fold)]
            bg=bg.sample(min(a.background_size,len(bg)),random_state=a.seed)[features].reset_index(drop=True)
            if bg.empty: raise ValueError('Empty background')
            # Binary coalition mask; prediction averages over development reference rows.
            def predict_masks(masks):
                result=[]
                for mask in masks:
                    frame=bg.copy()
                    for enabled,cols in zip(mask,groups.values()):
                        if enabled>0.5:
                            for col in cols: frame[col]=raw.iloc[0][col]
                    if 'any_lab_available' in features:
                        missing=[f for f in features if f.startswith('lab_') and f.endswith('_missing')]
                        frame['any_lab_available']=frame[missing].eq(0).any(axis=1).astype(int)
                    result.append(c.predict(prepared,frame).mean())
                return np.asarray(result)
            explainer=shap.PermutationExplainer(predict_masks,np.zeros((1,len(names))),seed=int(rng.integers(2**31-1)))
            explanation=explainer(np.ones((1,len(names))),max_evals=a.permutations*(2*len(names)+1),silent=True)
            phi=explanation.values[0]; base=float(explanation.base_values[0]); target=pred
            if not np.isclose(base+phi.sum(),target,atol=2e-5): raise ValueError('Probability attribution additivity failed')
        records.append({**{k:row[k] for k in KEYS},'y_true':row[a.outcome],'probability':pred,'base':base,'target':target,**dict(zip(names,phi))}); vals.append(phi)
        rawvals.append([raw.iloc[0][groups[n][0]] for n in names])
    out=a.output_dir; df=pd.DataFrame(records); df.to_csv(out/'shap_values.csv',index=False)
    # Global summaries use random sample only, not enriched local cases.
    idx=cohort[KEYS].merge(sample[KEYS].assign(global_sample=True),on=KEYS,how='left').global_sample.eq(True).to_numpy()
    v=np.asarray(vals)[idx]; raw=np.asarray(rawvals)[idx]; importance=np.abs(v).mean(0); order=np.argsort(importance)[-a.top:]; labels=[friendly(names[j]) if names[j].count('_')!=1 or not names[j].startswith('lab_') else LABS.get(names[j].split('_')[1],names[j]) for j in range(len(names))]; unit='mean fold log-odds' if a.method=='tree' else 'probability'
    pd.DataFrame({'feature':names,'label':labels,'mean_abs_shap':importance}).sort_values('mean_abs_shap',ascending=False).to_csv(out/'shap_importance.csv',index=False)
    def save(fig,name):
        for ext in ('png','pdf'): fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,6)); ax.barh([labels[j] for j in order],importance[order]); ax.set_xlabel(f'Mean absolute SHAP ({unit})'); save(fig,'shap_importance')
    fig,ax=plt.subplots(figsize=(10,7))
    for i,j in enumerate(order):
        x=raw[:,j]; finite=np.isfinite(x); y=i+rng.normal(0,.12,len(x)); ranks=pd.Series(x[finite]).rank(pct=True)
        ax.scatter(v[~finite,j],y[~finite],c='gray',s=10); ax.scatter(v[finite,j],y[finite],c=ranks,cmap='coolwarm',vmin=0,vmax=1,s=10)
    ax.set_yticks(range(len(order)),[labels[j] for j in order]); ax.axvline(0); ax.set_xlabel(f'SHAP ({unit}); color = relative first feature value in group'); save(fig,'shap_summary')
    for _,r in cases[KEYS].merge(df,on=KEYS).iterrows():
        values=r[names].to_numpy(float); ix=np.argsort(np.abs(values))[-a.top:]; fig,ax=plt.subplots(figsize=(9,6)); ax.barh([labels[j] for j in ix],values[ix]); ax.set_title(f'Study {r.study_id}: p={r.probability:.3f}, base={r.base:.3f}'); ax.set_xlabel(unit); save(fig,f'local_{r.study_id}')
    if a.plotly:
        import plotly.express as px
        px.bar(pd.DataFrame({'feature':labels,'importance':importance}).sort_values('importance'),x='importance',y='feature',orientation='h').write_html(out/'shap_importance.html')
    import json
    (out/'shap_metadata.json').write_text(json.dumps({'model':a.model,'outcome':a.outcome,'split':a.split,'method':a.method,'unit':unit,'groups':groups,'background_size':a.background_size,'seed':a.seed,'global_studies':int(idx.sum()),'note':'Grouped clinical variable attribution; original any_lab_available derived from original lab missingness. Images fixed. Development uses held-out fold only.'},indent=2))
if __name__=='__main__': main()
