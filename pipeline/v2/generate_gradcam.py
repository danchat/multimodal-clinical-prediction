#!/usr/bin/env python3
"""Positive-class probability Grad-CAM for the selected image-capable model.

Example usage:
python generate_gradcam_v2.py \
  --outcome pneumonia \
  --model tri_branch \
  --split test \
  --data-dir derived/multimodal_v2 --image-data-dir derived/multimodal \
  --evaluation-dir outputs/test_evaluation/pneumonia \
  --image-checkpoint-dir outputs/resnet50_pneumonia \
  --tri-branch-dir outputs/tri_branch_pneumonia \
  --output-dir outputs/interpretability/pneumonia/gradcam \
  --case-manifest outputs/interpretability/pneumonia/shap/case_manifest.csv \
  --save-fold-maps
"""
from interpretability_utils import Context, parser, KEYS, resolve_paths
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json

def main():
    p=parser(__doc__); p.add_argument('--save-fold-maps',action='store_true'); a=p.parse_args(); resolve_paths(a, "gradcam")
    if a.model=='xgboost': p.error('XGBoost has no image input')
    if a.cases_per_category<1: p.error('Case count must be positive')
    c=Context(a); cases=c.cases(); records=[]
    for _,row in cases.iterrows():
        x,display,images=c.image_tensor(row); raw=pd.DataFrame([row[c.features].to_dict()]); probs=[]; maps=[]
        for f in c.active(row):
            prob,heat=f.cam(x,raw); probs.append(prob); maps.append(heat)
        prob=float(np.mean(probs)); c.check(row,prob); maps=np.stack(maps)
        # Normalize per fold/image only for display; average normalized maps as a descriptive consensus.
        maxima=maps.max(axis=(-2,-1),keepdims=True); norm=np.divide(maps,maxima,out=np.zeros_like(maps),where=maxima>0); mean=norm.mean(0)
        category=('T' if int(prob>=c.threshold)==int(row[a.outcome]) else 'F')+('P' if prob>=c.threshold else 'N')
        fig,axes=plt.subplots(len(images),2,figsize=(8,4*len(images)),squeeze=False)
        for i,(_,im) in enumerate(images.iterrows()):
            gray=display[i].mean(0); axes[i,0].imshow(gray,cmap='gray',vmin=0,vmax=1); axes[i,1].imshow(gray,cmap='gray',vmin=0,vmax=1); axes[i,1].imshow(mean[i],cmap='inferno',alpha=.55*mean[i],vmin=0,vmax=1)
            axes[i,0].set_title(f'Input {i+1}'); axes[i,1].set_title('Mean normalized Grad-CAM')
            for ax in axes[i]: ax.axis('off')
            records.append({**{k:row[k] for k in KEYS},'dicom_id':im.dicom_id,'category':category,'y_true':row[a.outcome],'probability':prob,'threshold':c.threshold,'fold_probabilities':json.dumps(probs)})
        fig.suptitle(f'{a.model} | {a.outcome} | {category} | study p={prob:.3f}'); fig.tight_layout()
        for ext in ('png','pdf'): fig.savefig(a.output_dir/f'gradcam_{row.study_id}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
        np.savez_compressed(a.output_dir/f'gradcam_{row.study_id}.npz',mean=mean,dicom_ids=images.dicom_id.astype(str).to_numpy(dtype=str),**({'fold_raw':maps,'fold_normalized':norm,'fold_ids':np.array([f.k for f in c.active(row)])} if a.save_fold_maps else {}))
    pd.DataFrame(records).to_csv(a.output_dir/'gradcam_examples.csv',index=False)
    (a.output_dir/'gradcam_metadata.json').write_text(json.dumps({'model':a.model,'outcome':a.outcome,'split':a.split,'threshold':c.threshold,'target':'positive-class probability','layer':'layer4[-1]','aggregation':'mean of individually normalized fold maps','warning':'Not clinical localization; normalized maps do not quantify modality importance.'},indent=2))
if __name__=='__main__': main()
