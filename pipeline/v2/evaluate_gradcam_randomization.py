"""Paired parameter-randomization sanity check using existing V2 inference."""
import copy, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from interpretability_utils import Context, parser, resolve_paths


def normalize(m):
    mx=m.max(axis=(-2,-1),keepdims=True)
    return np.divide(m,mx,out=np.zeros_like(m),where=mx>0)


def reset(module):
    for m in module.modules():
        if hasattr(m,'reset_parameters'):
            m.reset_parameters()
    module.eval().requires_grad_(False)


def similarity(a,b):
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite heatmap')
    ca,cb=bool(np.ptp(a)<=1e-8),bool(np.ptp(b)<=1e-8)
    return dict(spearman=np.nan if ca or cb else float(spearmanr(a.ravel(),b.ravel()).statistic),
                ssim=float(structural_similarity(a,b,data_range=1.0)),trained_constant=ca,random_constant=cb,
                random_zero=bool(np.max(np.abs(b))<=1e-8))


def main():
    p=parser(__doc__); p.add_argument('--trained-dir',type=Path); p.add_argument('--random-seeds',nargs='+',type=int,default=[42,43,44]); a=p.parse_args()
    if a.model=='xgboost' or a.split!='test': p.error('Requires image-capable test model')
    resolve_paths(a, 'gradcam_randomization')
    if a.trained_dir is None:
        a.trained_dir = Path(__file__).resolve().parents[2]/'outputs/v2/interpretability'/a.outcome/'gradcam'/a.model/a.split
    if a.output_dir.exists(): p.error('Output already exists')
    a.case_manifest=a.trained_dir/'case_manifest.csv'
    c=Context(a); cases=c.cases(); records=[]; examples=[]
    saved=[]
    for f in c.folds:
        saved.append((copy.deepcopy({k:v.cpu() for k,v in f.encoder.state_dict().items()}),None if f.head is None else copy.deepcopy({k:v.cpu() for k,v in f.head.state_dict().items()})))
    inputs=[]
    for _,row in cases.iterrows():
        x,display,images=c.image_tensor(row); raw=pd.DataFrame([row[c.features].to_dict()]); sid=int(row.study_id)
        with np.load(a.trained_dir/f'gradcam_{sid}.npz',allow_pickle=False) as z:
            ids=images.dicom_id.astype(str).to_numpy(dtype=str)
            np.testing.assert_array_equal(z['dicom_ids'],ids); np.testing.assert_array_equal(z['fold_ids'],[f.k for f in c.folds]); original=z['fold_normalized'].copy(); mean=z['mean'].copy()
        pairs=[f.cam(x,raw) for f in c.folds]; prob=float(np.mean([v[0] for v in pairs])); c.check(row,prob)
        reproduced=normalize(np.stack([v[1] for v in pairs])); np.testing.assert_allclose(reproduced,original,atol=2e-3,rtol=2e-3); np.testing.assert_allclose(reproduced.mean(0),mean,atol=2e-3,rtol=2e-3)
        print('Baseline reproduced',sid,'max error',np.max(np.abs(reproduced-original)),flush=True)
        inputs.append((row,x,display,raw,ids,original,mean,prob))
    for seed in a.random_seeds:
        for condition in ['head','encoder_head']:
            for f,(enc,head) in zip(c.folds,saved):
                f.encoder.load_state_dict(enc)
                if head is not None: f.head.load_state_dict(head)
                torch.manual_seed(seed+1009*f.k)
                # Reset head first so its initialization is identical in both conditions.
                reset(f.encoder.fc if f.head is None else f.head)
                if condition=='encoder_head':
                    # Keep the already randomized FC identical across conditions.
                    for name,module in f.encoder.named_children():
                        if name!='fc': reset(module)
            for row,x,display,raw,ids,original,mean,prob in inputs:
                sid=int(row.study_id); pairs=[f.cam(x,raw) for f in c.folds]; probs=np.array([v[0] for v in pairs]); maps=np.stack([v[1] for v in pairs]); norm=normalize(maps); avg=norm.mean(0)
                if not np.isfinite(probs).all() or not np.isfinite(maps).all(): raise ValueError('Nonfinite randomized result')
                stem=f'{sid}_{condition}_{seed}'
                np.savez_compressed(a.output_dir/f'{stem}.npz',mean=avg,fold_normalized=norm,fold_raw=maps,dicom_ids=ids,fold_ids=np.array([f.k for f in c.folds]))
                base=dict(outcome=a.outcome,model=a.model,study_id=sid,subject_id=int(row.subject_id),condition=condition,seed=seed)
                examples.append(dict(**base,trained_probability=prob,random_probability=float(probs.mean()),fold_probabilities=json.dumps(probs.tolist())))
                for i,dicom in enumerate(ids):
                    for fold,u,v in [('ensemble',mean[i],avg[i])]+[(str(f.k),original[j,i],norm[j,i]) for j,f in enumerate(c.folds)]:
                        records.append(dict(**base,dicom_id=dicom,fold=fold,**similarity(u,v)))
                if seed==a.random_seeds[0]:
                    fig,axes=plt.subplots(len(ids),3,figsize=(10,3.5*len(ids)),squeeze=False)
                    for i in range(len(ids)):
                        for j,heat in enumerate([None,mean[i],avg[i]]):
                            axes[i,j].imshow(display[i].mean(0),cmap='gray',vmin=0,vmax=1)
                            if heat is not None: axes[i,j].imshow(heat,cmap='inferno',alpha=.55*heat,vmin=0,vmax=1)
                            axes[i,j].set_title(['Input','Trained',condition][j]); axes[i,j].axis('off')
                    fig.tight_layout()
                    for ext in ['png','pdf']: fig.savefig(a.output_dir/f'{stem}.{ext}',dpi=200)
                    plt.close(fig)
            print('Completed',condition,seed,flush=True)
    df=pd.DataFrame(records); df.to_csv(a.output_dir/'randomization_metrics.csv',index=False)
    df['level']=np.where(df.fold.eq('ensemble'),'ensemble','fold')
    df.groupby(['outcome','model','condition','level']).agg(n=('ssim','size'),valid_spearman=('spearman','count'),median_spearman=('spearman','median'),median_ssim=('ssim','median'),constant_maps=('random_constant','sum'),zero_maps=('random_zero','sum')).reset_index().to_csv(a.output_dir/'randomization_summary.csv',index=False)
    pd.DataFrame(examples).to_csv(a.output_dir/'randomization_examples.csv',index=False)
    (a.output_dir/'randomization_metadata.json').write_text(json.dumps(dict(outcome=a.outcome,model=a.model,seeds=a.random_seeds,conditions=['head','encoder_head'],fold_seed='seed+1009*fold',baseline_atol=.002,baseline_rtol=.002,ssim_data_range=1.0,constant_spearman='undefined',aggregation='mean of normalized fold maps',head_scope='entire neural fusion module or image FC; XGBoost unchanged'),indent=2))

if __name__=='__main__': main()
