#!/usr/bin/env python3
"""Evaluate selected saved CV model ensembles on the untouched official MIMIC-CXR test set.

No fitting, training, or test-label-based model/threshold selection is performed.
Model artifacts select the EHR schema. For expanded XGBoost, point --ehr-model-dir
to <training-output>/expanded/<config>. The fusion directories can use either
feature set in the same evaluation.

Example usage:
python evaluate_on_test_set.py \
  --outcome pneumonia \
  --data-dir derived/multimodal \
  --image-checkpoint-dir outputs/resnet50_pneumonia \
  --ehr-model-dir outputs/xgboost_pneumonia/expanded/tuned \
  --early-fusion-dir outputs/early_fusion_pneumonia \
  --tri-branch-dir outputs/tri_branch_pneumonia \
  --output-dir outputs/test_evaluation/pneumonia \
  --embedding-cache-dir derived/embedding_cache

Select only a subset of models:
python evaluate_on_test_set.py \
    --outcome mortality_48h \
    --models resnet50 xgboost tri_branch \
    --data-dir derived/mortality \
    --image-checkpoint-dir outputs/image_only/mortality_48h \
    --ehr-model-dir outputs/xgboost_mortality_48h/expanded/baseline \
    --tri-branch-dir outputs/tri_branch_mortality_48h \
    --output-dir outputs/test_evaluation/mortality_48h \
    --embedding-cache-dir derived/embedding_cache
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score,
    recall_score, accuracy_score, f1_score, fbeta_score, confusion_matrix,
    brier_score_loss, log_loss)
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from train_image_only import CXRDataset
from build_ehr_features import BASELINE_FEATURES, EXPANDED_FEATURES
from early_fusion import (KEYS, EHR_FEATURES, EMBEDDING_DIM, EarlyFusion, Images,
                          image_embeddings, cached_image_embeddings,
                          image_manifest_hash, sha256_file)
from train_tri_branch import TriBranch, probabilities_from_logits

NAMES = ('resnet50', 'xgboost', 'late_fusion', 'early_fusion', 'tri_branch')


def read_test(data_dir, outcome, check_image_files=True):
    image_path = data_dir / f'multimodal_{outcome}_images.parquet'
    study_path = data_dir / f'multimodal_{outcome}_studies.parquet'
    image, study = pd.read_parquet(image_path), pd.read_parquet(study_path)
    required_img = set(KEYS + ['dicom_id', 'image_path', 'split', 'cv_fold', outcome])
    required_study = set(KEYS + ['split', 'cv_fold', outcome] + list(EHR_FEATURES))
    for name, frame, required in [('images', image, required_img), ('studies', study, required_study)]:
        if missing := required - set(frame.columns):
            raise ValueError(f'{name} missing fields: {sorted(missing)}')
        if not frame.split.isin(['train', 'validate', 'test']).all():
            raise ValueError(f'{name} has invalid official splits')
        if frame[KEYS + ['split', 'cv_fold', outcome]].isna().any().any():
            raise ValueError(f'{name} has missing identifiers, labels, or partitions')
        if not frame[outcome].isin([0, 1]).all():
            raise ValueError(f'{name} contains uncertain or nonbinary labels')
        if not frame.loc[frame.split.eq('test'), 'cv_fold'].eq(-1).all():
            raise ValueError(f'{name}: test requires cv_fold=-1')
        if frame.groupby('subject_id').split.apply(lambda x: x.eq('test').any() and x.ne('test').any()).any():
            raise ValueError(f'{name}: official test/development patient leakage')
    if image.dicom_id.duplicated().any() or study.duplicated(KEYS).any():
        raise ValueError('Duplicate DICOM or study identifiers')
    image, study = image.loc[image.split.eq('test')].copy(), study.loc[study.split.eq('test')].copy()
    if image.empty or study.empty:
        raise ValueError('No official test data')
    check = image[KEYS + ['split', 'cv_fold', outcome]].merge(
        study[KEYS + ['split', 'cv_fold', outcome]], on=KEYS, how='outer',
        suffixes=('_image', '_study'), indicator=True, validate='many_to_one')
    if not check._merge.eq('both').all():
        raise ValueError('Test image/study cohort mismatch')
    for col in ['split', 'cv_fold', outcome]:
        if not check[f'{col}_image'].eq(check[f'{col}_study']).all():
            raise ValueError(f'Test image/study mismatch: {col}')
    features = EHR_FEATURES + [f for f in EXPANDED_FEATURES if f in study]
    study[features] = study[features].apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan)
    if check_image_files and not image.image_path.map(lambda p: Path(p).is_file()).all():
        raise FileNotFoundError('Some test image files do not exist')
    return image.sort_values(KEYS + ['dicom_id']).reset_index(drop=True), study.sort_values(KEYS).reset_index(drop=True), (image_path, study_path)


def load_pt(path, device, outcome, fold):
    if not path.is_file():
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint.get('fold') != fold or checkpoint.get('outcome') != outcome:
        raise ValueError(f'Checkpoint fold/outcome mismatch: {path}')
    return checkpoint


def image_probabilities(image, path, outcome, fold, batch_size, workers, device):
    checkpoint = load_pt(path, device, outcome, fold)
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model = model.to(device).eval()
    from train_image_only import transforms as image_transforms
    transform = image_transforms.Compose([
        image_transforms.Resize(256), image_transforms.CenterCrop(224),
        image_transforms.ToTensor(), image_transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    frame = image.rename(columns={outcome: 'y_true'})
    loader = DataLoader(CXRDataset(frame, transform), batch_size=batch_size,
                        shuffle=False, num_workers=workers, pin_memory=device.type=='cuda')
    probs = []
    with torch.inference_mode():
        for x, _ in loader:
            probs.append(torch.sigmoid(model(x.to(device)).squeeze(1)).cpu().numpy())
    result = image[KEYS].copy()
    result['p'] = np.concatenate(probs)
    del model
    if device.type == 'cuda': torch.cuda.empty_cache()
    return result.groupby(KEYS, as_index=False).p.mean()


def align(studies, frame, column):
    if frame.duplicated(KEYS).any():
        raise ValueError(f'Duplicate predictions: {column}')
    joined = studies[KEYS].merge(frame[KEYS + [column]], on=KEYS, how='left', validate='one_to_one')
    if len(frame) != len(studies) or joined[column].isna().any():
        raise ValueError(f'Incomplete study coverage: {column}')
    values = joined[column].to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError(f'Invalid probabilities: {column}')
    return values


def validate_features(studies, features, artifact):
    allowed = set(EHR_FEATURES + EXPANDED_FEATURES)
    if not features or len(features) != len(set(features)) or set(features) - (allowed & set(studies.columns)):
        raise ValueError(f'Invalid or unavailable EHR feature schema: {artifact}')


def preprocess(studies, path, features):
    payload = joblib.load(path)
    if list(payload['features']) != features:
        raise ValueError(f'Preprocessor feature order mismatch: {path}')
    return payload['scaler'].transform(payload['imputer'].transform(studies[features])).astype(np.float32)


def fusion_predict(model, img, ehr, batch_size, device, tnf=False):
    model.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(img), batch_size):
            x = torch.from_numpy(img[start:start+batch_size]).to(device)
            e = torch.from_numpy(ehr[start:start+batch_size]).to(device)
            if tnf:
                combined, branches = probabilities_from_logits(model(x, e))
                chunks.append(torch.cat([combined[:,None], branches], 1).cpu().numpy())
            else:
                chunks.append(torch.sigmoid(model(x, e)).cpu().numpy())
    return np.concatenate(chunks)


def scores(y, p, threshold):
    labels = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, labels, labels=[0,1]).ravel()
    return dict(auroc=float(roc_auc_score(y,p)), auprc=float(average_precision_score(y,p)),
        precision=float(precision_score(y,labels,zero_division=0)),
        recall=float(recall_score(y,labels,zero_division=0)),
        specificity=float(tn/(tn+fp)), accuracy=float(accuracy_score(y,labels)),
        f1=float(f1_score(y,labels,zero_division=0)),
        f2=float(fbeta_score(y,labels,beta=2,zero_division=0)),
        brier=float(brier_score_loss(y,p)), log_loss=float(log_loss(y,p,labels=[0,1])),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def bootstrap_intervals(frame, names, samples, seed):
    if samples <= 0: return {}
    rng = np.random.default_rng(seed)
    patients = frame.subject_id.unique()
    groups = {p: frame.index[frame.subject_id.eq(p)].to_numpy() for p in patients}
    results = {name: {'auroc': [], 'auprc': []} for name in names}
    for _ in range(samples):
        drawn = rng.choice(patients, size=len(patients), replace=True)
        indices = np.concatenate([groups[p] for p in drawn])
        y = frame.iloc[indices].y_true.to_numpy(dtype=int)
        if np.unique(y).size != 2: continue
        for name in names:
            p = frame.iloc[indices][name].to_numpy(dtype=float)
            results[name]['auroc'].append(roc_auc_score(y,p))
            results[name]['auprc'].append(average_precision_score(y,p))
    return {name: {key: [float(v) for v in np.quantile(vals,[.025,.975])] if vals else [None,None]
                   for key, vals in result.items()} for name, result in results.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--outcome', choices=['pneumonia','pneumothorax','mortality_48h'], required=True)
    ap.add_argument('--models', nargs='+', choices=NAMES, default=list(NAMES),
                    help='Models to evaluate (default: all five)')
    ap.add_argument('--data-dir', type=Path, required=True)
    ap.add_argument('--image-checkpoint-dir', type=Path)
    ap.add_argument('--ehr-model-dir', type=Path,
                    help='Directory containing fold_0_model.joblib through fold_4_model.joblib')
    ap.add_argument('--early-fusion-dir', type=Path)
    ap.add_argument('--tri-branch-dir', type=Path)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--embedding-cache-dir', type=Path, default=None)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--image-weight', type=float, default=.5)
    ap.add_argument('--threshold', type=float, default=.5, help='Prespecified threshold, NOT tuned on test labels')
    ap.add_argument('--bootstrap-samples', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if args.folds < 2 or args.batch_size < 1 or args.workers < 0 or args.bootstrap_samples < 0:
        ap.error('Invalid folds, batch size, workers or bootstrap count')
    if not 0 <= args.image_weight <= 1 or not 0 <= args.threshold <= 1:
        ap.error('image-weight and threshold must be in [0,1]')
    selected = tuple(name for name in NAMES if name in args.models)
    need_resnet = 'resnet50' in selected or 'late_fusion' in selected
    need_xgb = 'xgboost' in selected or 'late_fusion' in selected
    need_embeddings = any(name in selected for name in ('early_fusion', 'tri_branch'))
    need_image = need_resnet or need_embeddings
    requirements = [
        (need_image, args.image_checkpoint_dir, '--image-checkpoint-dir',
         [f'{args.outcome}_fold{fold}_best.pt' for fold in range(args.folds)]),
        (need_xgb, args.ehr_model_dir, '--ehr-model-dir',
         [f'fold_{fold}_model.joblib' for fold in range(args.folds)]),
    ]
    for name, directory, flag in (
        ('early_fusion', args.early_fusion_dir, '--early-fusion-dir'),
        ('tri_branch', args.tri_branch_dir, '--tri-branch-dir')):
        requirements.append((name in selected, directory, flag,
            [f'fold_{fold}_{suffix}' for fold in range(args.folds)
             for suffix in ('best.pt', 'ehr_preprocessor.joblib')]))
    missing = []
    for required, directory, flag, filenames in requirements:
        if not required:
            continue
        if directory is None:
            ap.error(f'{flag} is required for selected models')
        missing.extend(str(directory / filename) for filename in filenames
                       if not (directory / filename).is_file())
    if missing:
        ap.error('Missing required model artifacts:\n' + '\n'.join(missing))
    print(f'Evaluating: {", ".join(selected)}', flush=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    image, studies, paths = read_test(args.data_dir, args.outcome, check_image_files=need_image)
    feature_schemas = {}
    if need_xgb:
        schema_path = args.ehr_model_dir / 'feature_names.json'
        xgb_schema = json.loads(schema_path.read_text()) if schema_path.is_file() else list(BASELINE_FEATURES)
        validate_features(studies, xgb_schema, schema_path)
        feature_schemas['xgboost'] = xgb_schema
        if 'late_fusion' in selected:
            feature_schemas['late_fusion'] = xgb_schema
    y = studies[args.outcome].to_numpy(dtype=int)
    if np.unique(y).size != 2: raise ValueError('Test cohort must contain both classes')
    output = studies[KEYS].copy()
    output['y_true'] = y
    collected = {name: [] for name in NAMES if (name == 'resnet50' and need_resnet)
                 or (name == 'xgboost' and need_xgb)
                 or (name in selected and name in ('early_fusion', 'tri_branch'))}
    branch_preds = {name: [] for name in ('image_branch','ehr_branch','joint_branch')}
    provenance = []
    manifest = image_manifest_hash(image) if need_embeddings else None
    for fold in range(args.folds):
        print(f'Fold {fold}: test inference', flush=True)
        fold_info = {'fold': fold}
        if need_image:
            image_ckpt = args.image_checkpoint_dir / f'{args.outcome}_fold{fold}_best.pt'
            fold_info.update(resnet_checkpoint=str(image_ckpt), resnet_sha256=sha256_file(image_ckpt))
        if need_resnet:
            image_p = image_probabilities(image, image_ckpt, args.outcome, fold,
                                          args.batch_size, args.workers, device)
            image_p = image_p.rename(columns={'p':'resnet50'})
            collected['resnet50'].append(align(studies, image_p, 'resnet50'))
        if need_xgb:
            xgb_path = args.ehr_model_dir / f'fold_{fold}_model.joblib'
            xgb = joblib.load(xgb_path)
            xgb_features = list(getattr(xgb, 'feature_names_in_', xgb_schema))
            validate_features(studies, xgb_features, xgb_path)
            if xgb_features != [feature for feature in xgb_schema if feature in xgb_features]:
                raise ValueError(f'XGBoost feature schema mismatch: {xgb_path}')
            xgb_p = xgb.predict_proba(studies[xgb_features])[:,1]
            if len(xgb_p) != len(studies): raise ValueError('XGBoost prediction count mismatch')
            collected['xgboost'].append(xgb_p)
            fold_info['xgboost_model'] = str(xgb_path)
            fold_info['xgboost_sha256'] = sha256_file(xgb_path)
        if need_embeddings:
            pooled, emb_cols, status = cached_image_embeddings(
                image, image_ckpt, fold,
                (args.embedding_cache_dir / args.outcome / 'official_test') if args.embedding_cache_dir else None,
                args.batch_size, args.workers, device, manifest, sha256_file(image_ckpt))
            joined = studies[KEYS].merge(pooled, on=KEYS, how='left', validate='one_to_one')
            if len(pooled) != len(studies) or joined[emb_cols].isna().any().any():
                raise ValueError('Missing or duplicate study embeddings')
            img = joined[emb_cols].to_numpy(dtype=np.float32, copy=True)
            fold_info['embedding_cache'] = status
            for name, directory, klass, tnf in (
                ('early_fusion', args.early_fusion_dir, EarlyFusion, False),
                ('tri_branch', args.tri_branch_dir, TriBranch, True)):
                if name not in selected:
                    continue
                ckpt_path = directory / f'fold_{fold}_best.pt'
                ckpt = load_pt(ckpt_path, device, args.outcome, fold)
                features = list(ckpt.get('feature_names', []))
                validate_features(studies, features, ckpt_path)
                if feature_schemas.setdefault(name, features) != features:
                    raise ValueError(f'Fusion checkpoint feature mismatch: {ckpt_path}')
                if ckpt.get('image_checkpoint_sha256') != sha256_file(image_ckpt):
                    raise ValueError(f'Fusion checkpoint was trained with a different ResNet50: {ckpt_path}')
                prep_path = directory / f'fold_{fold}_ehr_preprocessor.joblib'
                ehr = preprocess(studies, prep_path, features)
                fold_info[name] = {'checkpoint_sha256': sha256_file(ckpt_path),
                                   'preprocessor_sha256': sha256_file(prep_path)}
                model = klass(len(features)).to(device)
                model.load_state_dict(ckpt['state_dict'], strict=True)
                p = fusion_predict(model, img, ehr, args.batch_size, device, tnf=tnf)
                if tnf:
                    collected[name].append(p[:,0])
                    for i, branch in enumerate(branch_preds): branch_preds[branch].append(p[:,i+1])
                else:
                    collected[name].append(p)
                del model
        provenance.append(fold_info)
        if device.type == 'cuda': torch.cuda.empty_cache()
    averaged = {name: np.mean(np.stack(values), axis=0) for name, values in collected.items()}
    if 'late_fusion' in selected:
        averaged['late_fusion'] = args.image_weight * averaged['resnet50'] + (1-args.image_weight) * averaged['xgboost']
    for name, values in averaged.items():
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f'Invalid {name} predictions')
    for name in selected:
        output[name] = averaged[name]
    if 'tri_branch' in selected:
        for name, values in branch_preds.items():
            output[f'tnf_{name}'] = np.mean(np.stack(values), axis=0)
    rows = []
    for name in selected:
        rows.append({'outcome':args.outcome, 'model':name, 'n_studies':len(studies),
                     'n_patients':studies.subject_id.nunique(), 'prevalence':float(y.mean()),
                     'threshold':args.threshold, **scores(y,output[name].to_numpy(),args.threshold)})
    metrics = pd.DataFrame(rows)
    ci = bootstrap_intervals(output.reset_index(drop=True), selected, args.bootstrap_samples, args.seed)
    for key in ('auroc','auprc'):
        metrics[f'{key}_ci_low'] = metrics.model.map(lambda name: ci.get(name,{}).get(key,[None,None])[0])
        metrics[f'{key}_ci_high'] = metrics.model.map(lambda name: ci.get(name,{}).get(key,[None,None])[1])
    args.output_dir.mkdir(parents=True,exist_ok=True)
    output.to_csv(args.output_dir/'test_study_predictions.csv',index=False)
    metrics.to_csv(args.output_dir/'test_metrics_full.csv',index=False)
    metrics[['outcome','model','n_studies','auroc','auroc_ci_low','auroc_ci_high',
             'auprc','auprc_ci_low','auprc_ci_high']].to_csv(
             args.output_dir/'test_metrics_report.csv',index=False)
    (args.output_dir/'evaluation_metadata.json').write_text(json.dumps({
        'outcome':args.outcome, 'n_folds':args.folds, 'models':list(selected),
        'test_image_parquet_sha256':sha256_file(paths[0]),
        'test_study_parquet_sha256':sha256_file(paths[1]),
        'image_weight':args.image_weight, 'threshold':args.threshold,
        'bootstrap_samples':args.bootstrap_samples, 'bootstrap_unit':'patient',
        'inference':f'mean of {args.folds} fold checkpoint probabilities; no training',
        'study_pooling':'mean of per-image ResNet50 probabilities; mean of image embeddings for fusion',
        'fold_provenance':provenance,
        'feature_schemas':feature_schemas,
        'warning':'No test-label-based selection. Set threshold and late-fusion weight from development data.',
    },indent=2)+'\n')
    print(metrics[['model','auroc','auprc','precision','recall','f1']].to_string(index=False))
    print(f'Wrote results to {args.output_dir}')

if __name__ == '__main__': main()
