"""Shared inference for attribution. Trusted local checkpoints only; no fitting.

Keep in the same directory as generate_shap.py and evaluate_on_test_set.py. Run with --help for usage.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import joblib
from PIL import Image
from torchvision import models, transforms
from torch import nn
NAMES = ("resnet50", "xgboost", "late_fusion", "early_fusion", "tri_branch")
KEYS = ["subject_id", "study_id"]


def parser(description):
    p = argparse.ArgumentParser(description=description)
    for name in ('data-dir','image-data-dir','evaluation-dir','output-dir','image-checkpoint-dir','ehr-model-dir','early-fusion-dir','tri-branch-dir'):
        p.add_argument('--'+name, type=Path, required=False)
    p.add_argument('--outcome', choices=['pneumonia','pneumothorax','mortality_48h'], required=True)
    p.add_argument('--model', choices=NAMES, required=True)
    p.add_argument('--split', choices=['test','development'], default='test')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cases-per-category', type=int, default=1)
    p.add_argument('--case-manifest', type=Path)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


def resolve_paths(a, method):
    repo = Path(__file__).resolve().parents[2]
    task = 'mortality' if a.outcome == 'mortality_48h' else 'diagnosis'
    base = repo / 'outputs/v2'
    a.data_dir = a.data_dir or repo / 'derived/v2' / task
    a.evaluation_dir = a.evaluation_dir or base / 'test_evaluation' / a.outcome
    a.image_checkpoint_dir = a.image_checkpoint_dir or repo / 'outputs/shared/image_only' / a.outcome
    a.early_fusion_dir = a.early_fusion_dir or base / 'early_fusion' / a.outcome
    a.tri_branch_dir = a.tri_branch_dir or base / 'tri_branch' / a.outcome
    a.output_dir = a.output_dir or base / 'interpretability' / a.outcome / method / a.model / a.split
    a.image_data_dir = a.image_data_dir or repo / 'derived/v1' / task
    a.ehr_model_dir = a.ehr_model_dir or base / 'ehr_only' / a.outcome / 'expanded/regularized'


def clean(frame, features):
    frame = frame.copy()
    for f in features:
        frame[f] = pd.to_numeric(frame[f], errors='raise').replace([np.inf,-np.inf],np.nan)
    return frame


def validate_artifacts(a, n_folds):
    """Check only the directories and files needed by the requested architecture."""
    required = []
    if a.model != 'xgboost':
        required.append(('image_checkpoint_dir', [f'{a.outcome}_fold{k}_best.pt' for k in range(n_folds)]))
    if a.model in ('xgboost', 'late_fusion'):
        required.append(('ehr_model_dir', [f'fold_{k}_model.joblib' for k in range(n_folds)]))
    if a.model in ('early_fusion', 'tri_branch'):
        required.append((a.model + '_dir', [f'fold_{k}_{suffix}' for k in range(n_folds)
                         for suffix in ('best.pt', 'ehr_preprocessor.joblib')]))
    missing = []
    for name, files in required:
        directory = getattr(a, name)
        if directory is None:
            missing.append('--' + name.replace('_', '-') + ' is required')
        else:
            missing.extend(str(directory / filename) for filename in files
                           if not (directory / filename).is_file())
    if missing:
        raise ValueError('Missing required model artifacts for ' + a.model + ': ' + '; '.join(missing))


class Context:
    def __init__(self,a):
        self.a=a; self.device=torch.device(a.device)
        self.meta=json.loads((a.evaluation_dir/'evaluation_metadata.json').read_text())
        if self.meta['outcome'] != a.outcome: raise ValueError('Outcome mismatch')
        self.weight=self.meta['image_weight']; self.threshold=self.meta['threshold']
        self.n=self.meta['n_folds']
        import evaluate_on_test_set as evaluator
        self.evaluator = evaluator
        # New evaluation metadata lists selected models; older outputs list them in metrics.
        available = self.meta.get('models')
        if available is None:
            available = pd.read_csv(a.evaluation_dir/'test_metrics_report.csv')['model'].tolist()
        if a.model not in available:
            raise ValueError(f'Model {a.model!r} was not evaluated for {a.outcome}. Available models: {", ".join(available)}')
        validate_artifacts(a, self.n)
        kwargs = {'check_image_files': a.model != 'xgboost'}
        self.images,self.studies,paths=evaluator.read_test(a.data_dir,a.outcome,a.image_data_dir,**kwargs)
        self.features=list(evaluator.ehr_features(a.data_dir,self.studies))
        if len(self.features)!=176: raise ValueError('Expected 176 features')
        if a.model in ('xgboost','late_fusion'):
            if json.loads((a.ehr_model_dir/'feature_names.json').read_text()) != self.features:
                raise ValueError('XGBoost schema mismatch')
        for path,key in zip(paths,['test_image_parquet_sha256','test_study_parquet_sha256']):
            if self.evaluator.sha256_file(path)!=self.meta[key]: raise ValueError('Dataset differs from evaluation')
        all_studies=clean(pd.read_parquet(paths[1]), self.features); self.background=all_studies[all_studies.split.ne('test')]
        if a.split=='development':
            self.studies=self.background.copy(); self.images=pd.read_parquet(paths[0]); self.images=self.images[self.images.split.ne('test')]
            # Development explanations use only the held-out fold for each study.
            self.pred=None
        else:
            self.pred=pd.read_csv(a.evaluation_dir/'test_study_predictions.csv')
            if a.model not in self.pred.columns:
                raise ValueError(f'Missing saved prediction column for {a.model}')
            expected_count=len(self.studies)
            self.studies=self.studies.merge(self.pred[KEYS+['y_true',a.model]],on=KEYS,validate='one_to_one')
            if len(self.studies)!=expected_count or len(self.studies)!=len(self.pred) or not self.studies[a.outcome].eq(self.studies.y_true).all(): raise ValueError('Prediction alignment failed')
        self.studies=self.studies.reset_index(drop=True)
        self.folds=[Fold(self,k) for k in range(self.n)]
        a.output_dir.mkdir(parents=True,exist_ok=True)

    def active(self,row):
        return self.folds if self.a.split=='test' else [self.folds[int(row.cv_fold)]]

    def image_tensor(self,row):
        subset=self.images[(self.images.subject_id==row.subject_id)&(self.images.study_id==row.study_id)].sort_values('dicom_id')
        tf=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor()])
        display=[]
        for path in subset.image_path:
            with Image.open(path) as im: display.append(tf(im.convert('RGB')))
        if not display: raise ValueError('No images for study')
        raw=torch.stack(display); x=transforms.Normalize([.485,.456,.406],[.229,.224,.225])(raw)
        return x.to(self.device),raw.numpy(),subset

    def prepare(self,row):
        x=self.image_tensor(row)[0] if self.a.model!='xgboost' else None
        return [(f,f.fixed_image(x)) for f in self.active(row)]

    def predict(self,prepared,raw):
        return np.mean([f.predict(raw,img) for f,img in prepared],axis=0)

    def check(self,row,p):
        if self.a.split=='test' and not np.isclose(p,row[self.a.model],atol=2e-5,rtol=1e-5):
            raise ValueError(f'Prediction mismatch for study {row.study_id}: {p} vs {row[self.a.model]}')

    def cases(self):
        a=self.a
        if a.case_manifest:
            keys=pd.read_csv(a.case_manifest)[KEYS].drop_duplicates()
            result=keys.merge(self.studies,on=KEYS,validate='one_to_one')
            if len(result)!=len(keys): raise ValueError('Unknown case IDs')
        else:
            if self.pred is None: raise ValueError('Development mode requires --case-manifest (OOF study IDs)')
            s=self.studies.copy(); positive=s[a.model]>=self.threshold
            s['category']=np.where(s[a.outcome].eq(1),np.where(positive,'TP','FN'),np.where(positive,'FP','TN'))
            result=pd.concat([g.sample(min(len(g),a.cases_per_category),random_state=a.seed) for _,g in s.groupby('category')])
        result[KEYS].to_csv(a.output_dir/'case_manifest.csv',index=False)
        return result


class Fold:
    def __init__(self,c,k):
        self.c=c; self.k=k; a=c.a; self.name=a.model; self.device=c.device
        self.encoder=self.head=self.pipe=self.prep=None
        if self.name!='xgboost':
            path=a.image_checkpoint_dir/f'{a.outcome}_fold{k}_best.pt'
            ck=c.evaluator.load_pt(path,self.device,a.outcome,k)
            if c.evaluator.sha256_file(path)!=c.meta['fold_provenance'][k]['resnet_sha256']: raise ValueError('Image checkpoint differs from evaluation')
            self.encoder=models.resnet50(weights=None); self.encoder.fc=nn.Linear(self.encoder.fc.in_features,1)
            self.encoder.load_state_dict(ck['state_dict']); self.encoder.to(self.device).eval().requires_grad_(False)
        if self.name in ('xgboost','late_fusion'):
            self.pipe=joblib.load(a.ehr_model_dir/f'fold_{k}_model.joblib')
            self.pipe_features=list(self.pipe.feature_names_in_)
            if not self.pipe_features or self.pipe_features != [f for f in c.features if f in self.pipe_features]:
                raise ValueError('Fold XGBoost schema mismatch')
        if self.name in ('early_fusion','tri_branch'):
            directory=a.early_fusion_dir if self.name=='early_fusion' else a.tri_branch_dir
            ck=c.evaluator.load_pt(directory/f'fold_{k}_best.pt',self.device,a.outcome,k)
            if ck['image_checkpoint_sha256']!=c.evaluator.sha256_file(path) or list(ck['feature_names'])!=list(c.features): raise ValueError('Fusion checkpoint mismatch')
            self.prep=joblib.load(directory/f'fold_{k}_ehr_preprocessor.joblib')
            if list(self.prep['features'])!=list(c.features): raise ValueError('Preprocessor schema mismatch')
            self.encoder.fc=nn.Identity()
            self.head=(c.evaluator.EarlyFusion if self.name=='early_fusion' else c.evaluator.TriBranch)(len(c.features)).to(self.device)
            self.head.load_state_dict(ck['state_dict']); self.head.eval().requires_grad_(False)

    def ehr(self,raw):
        return torch.as_tensor(self.prep['scaler'].transform(self.prep['imputer'].transform(raw[self.c.features])),dtype=torch.float32,device=self.device)

    def image_output(self,x):
        z=self.encoder(x)
        return z.mean(0,keepdim=True) if self.head is not None else z.sigmoid().mean()

    def fixed_image(self,x):
        with torch.no_grad(): return self.image_output(x) if x is not None else None

    def neural(self,img,ehr):
        logits=self.head(img.expand(len(ehr),-1),ehr)
        return logits.sigmoid().mean(1) if self.name=='tri_branch' else logits.sigmoid()

    def predict(self,raw,img):
        with torch.no_grad():
            if self.name=='resnet50': return np.repeat(img.item(),len(raw))
            if self.pipe is not None:
                p=self.pipe.predict_proba(raw[self.pipe_features])[:,1]
                return p if self.name=='xgboost' else self.c.weight*img.item()+(1-self.c.weight)*p
            return self.neural(img,self.ehr(raw)).cpu().numpy()

    def cam(self,x,raw):
        saved=[]
        handle=self.encoder.layer4[-1].register_forward_hook(lambda m,i,o:saved.append(o))
        try:
            with torch.enable_grad():
                img=self.image_output(x.detach().requires_grad_(True))
                if self.head is not None: p=self.neural(img,self.ehr(raw))[0]
                elif self.name=='late_fusion': p=self.c.weight*img+(1-self.c.weight)*float(self.pipe.predict_proba(raw[self.pipe_features])[0,1])
                else: p=img
                act=saved[0]; grad=torch.autograd.grad(p,act)[0]
                heat=(grad.mean((2,3),keepdim=True)*act).sum(1).relu()
                heat=nn.functional.interpolate(heat[:,None],size=x.shape[-2:],mode='bilinear',align_corners=False)[:,0]
                return p.item(),heat.detach().cpu().numpy()
        finally: handle.remove()
