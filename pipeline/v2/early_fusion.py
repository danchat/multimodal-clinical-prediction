#!/usr/bin/env python3
"""Five-fold study-level early fusion: frozen fold-specific ResNet50 + EHR MLP.

Uses paired multimodal_{outcome}_{images,studies}.parquet from the cohort builder.
The official test partition is excluded. Image embeddings are mean-pooled per study.
Each fold uses the corresponding image-only checkpoint; EHR preprocessing is fit
on that fold's training studies only. Outputs study-level OOF probabilities.

Note: Image embeddings for training studies are in-sample to the frozen ResNet50;
validation embeddings come from an encoder trained without validation patients.

Example usage:
    python early_fusion.py \
        --outcome mortality_48h \
        --data-dir derived/mortality_v2 \
        --image-data-dir derived/mortality \
        --image-checkpoint-dir outputs/image_only/mortality_48h \
        --output-dir outputs/early_fusion_mortality_48h \
        --embedding-cache-dir derived/embedding_cache
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torchvision import models, transforms

KEYS = ['subject_id', 'study_id']
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.v1.train_ehr_only import BASELINE_FEATURES

EHR_DIM = 176


def ehr_features(data_dir, study):
    # Match the expanded feature order in train_ehr_only_v2.py exactly.
    features = list(BASELINE_FEATURES)
    features += [c for c in study.columns if c.startswith('lab_') and c.endswith('_missing')]
    features += ['any_lab_available']
    features += json.loads((data_dir / 'added_features.json').read_text())
    if len(features) != EHR_DIM or len(set(features)) != EHR_DIM:
        raise ValueError('Expected 176 unique expanded EHR features')
    if missing := set(features) - set(study.columns):
        raise ValueError(f'Missing expanded EHR features: {sorted(missing)}')
    return features


EMBEDDING_DIM = 2048
EXTRACTION_SPEC = {
    'encoder': 'resnet50_fc_identity', 'embedding_dim': EMBEDDING_DIM,
    'resize': 256, 'center_crop': 224, 'rgb': True,
    'normalization_mean': [.485, .456, .406],
    'normalization_std': [.229, .224, .225],
    'pooling': 'study_mean', 'dtype': 'float32',
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def image_manifest_hash(image):
    # Include ordered study membership, paths, and folds, not just row count.
    columns = KEYS + ['dicom_id', 'image_path', 'split', 'cv_fold']
    ordered = image[columns].sort_values(KEYS + ['dicom_id']).reset_index(drop=True)
    digest = hashlib.sha256()
    for record in ordered.itertuples(index=False, name=None):
        digest.update((json.dumps([str(v) for v in record], separators=(',', ':')) + '\n').encode())
    return digest.hexdigest()


def cached_image_embeddings(image, checkpoint, fold, cache_dir, batch_size, workers,
                            device, manifest_hash, checkpoint_hash):
    columns = [f'image_emb_{i}' for i in range(EMBEDDING_DIM)]
    metadata = {
        'fold': fold, 'checkpoint_sha256': checkpoint_hash,
        'image_manifest_sha256': manifest_hash, 'extraction': EXTRACTION_SPEC,
        'n_images': int(len(image)), 'n_studies': int(image[KEYS].drop_duplicates().shape[0]),
    }
    if cache_dir is None:
        pooled, emb_cols = image_embeddings(image, checkpoint, batch_size, workers, device)
        return pooled, emb_cols, 'disabled'
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f'fold_{fold}_study_embeddings.parquet'
    metadata_file = cache_dir / f'fold_{fold}_study_embeddings.json'
    if cache_file.is_file() and metadata_file.is_file():
        try:
            saved = json.loads(metadata_file.read_text(encoding='utf-8'))
            if all(saved.get(k) == v for k, v in metadata.items()) and saved.get('cache_sha256') == sha256_file(cache_file):
                pooled = pd.read_parquet(cache_file)
                if (len(pooled) == metadata['n_studies'] and not pooled.duplicated(KEYS).any()
                        and set(KEYS + columns) == set(pooled.columns)
                        and np.isfinite(pooled[columns].to_numpy(dtype=np.float32)).all()
                        and set(map(tuple, pooled[KEYS].itertuples(index=False, name=None))) ==
                        set(map(tuple, image[KEYS].drop_duplicates().itertuples(index=False, name=None)))):
                    print(f'Fold {fold}: using verified cached image embeddings', flush=True)
                    return pooled, columns, 'hit'
        except (OSError, ValueError, KeyError, TypeError):
            pass
        print(f'Fold {fold}: cache stale or invalid; regenerating', flush=True)
    pooled, emb_cols = image_embeddings(image, checkpoint, batch_size, workers, device)
    temp_cache = cache_file.with_suffix('.tmp.parquet')
    pooled.to_parquet(temp_cache, index=False)
    temp_cache.replace(cache_file)
    metadata['cache_sha256'] = sha256_file(cache_file)
    temp_meta = metadata_file.with_suffix('.tmp.json')
    temp_meta.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    temp_meta.replace(metadata_file)
    return pooled, emb_cols, 'miss'



def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


class Images(Dataset):
    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True)
        self.tf = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    def __len__(self): return len(self.frame)
    def __getitem__(self, idx):
        with Image.open(self.frame.iloc[idx].image_path) as im:
            return self.tf(im.convert('RGB'))


class EarlyFusion(nn.Module):
    def __init__(self, ehr_dim, ehr_hidden=128, ehr_embed=64, dropout=.3):
        super().__init__()
        self.ehr_encoder = nn.Sequential(nn.Linear(ehr_dim, ehr_hidden), nn.ReLU(),
                                         nn.Dropout(dropout), nn.Linear(ehr_hidden, ehr_embed), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2048 + ehr_embed, 256), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(256, 1))
    def forward(self, image_embedding, ehr):
        return self.head(torch.cat([image_embedding, self.ehr_encoder(ehr)], dim=1)).squeeze(1)


def load_data(data_dir, outcome, folds, image_data_dir):
    image = pd.read_parquet(image_data_dir / f'multimodal_{outcome}_images.parquet')
    study = pd.read_parquet(data_dir / f'multimodal_{outcome}_studies.parquet')
    needed_image = set(KEYS + ['dicom_id', 'image_path', 'split', 'cv_fold', outcome])
    needed_study = set(KEYS + ['split', 'cv_fold', outcome, 'anchor_age', 'gender'])
    for name, frame, required in [('image', image, needed_image), ('study', study, needed_study)]:
        if missing := required - set(frame.columns):
            raise ValueError(f'{name} missing columns: {sorted(missing)}')
        if frame[KEYS + ['split', 'cv_fold', outcome]].isna().any().any():
            raise ValueError(f'{name} has missing keys, labels, split, or folds')
        if not frame[outcome].isin([0, 1]).all():
            raise ValueError(f'{name} contains nonbinary outcome labels')
        if not frame.split.isin(['train', 'validate', 'test']).all():
            raise ValueError(f'{name} has unexpected split names')
        if (frame.groupby('subject_id').cv_fold.nunique() > 1).any():
            raise ValueError(f'{name} has patients in multiple CV folds')
        if not (frame.loc[frame.split.eq('test'), 'cv_fold'] == -1).all():
            raise ValueError(f'{name} test rows require cv_fold=-1')
    if study.duplicated(KEYS).any() or image.dicom_id.duplicated().any():
        raise ValueError('Duplicate study or image identifier')
    image = image.loc[image.split.ne('test')].copy()
    study = study.loc[study.split.ne('test')].copy()
    if set(study.cv_fold) != set(range(folds)) or not image.cv_fold.isin(range(folds)).all():
        raise ValueError('Unexpected non-test CV fold assignments')
    linked = image.merge(study[KEYS + ['split', 'cv_fold', outcome]], on=KEYS,
                         how='outer', validate='many_to_one', suffixes=('_image', '_ehr'), indicator=True)
    if not linked._merge.eq('both').all():
        raise ValueError('Image and EHR study cohorts do not match exactly')
    for col in ['split', 'cv_fold', outcome]:
        if not linked[f'{col}_image'].eq(linked[f'{col}_ehr']).all():
            raise ValueError(f'Image/EHR mismatch: {col}')
    if not study.groupby('subject_id').cv_fold.nunique().eq(1).all():
        raise ValueError('Patient crosses CV folds')
    feature_cols = ehr_features(data_dir, study)
    missing_features = sorted(set(feature_cols) - set(study.columns))
    if missing_features:
        raise ValueError(f'Missing expected 176 EHR features: {missing_features}')
    unexpected = sorted(c for c in study.columns if c.startswith('lab_') and
                        c.endswith(('_mean', '_min', '_max', '_missing')) and c not in feature_cols)
    if unexpected:
        raise ValueError(f'Unexpected laboratory features: {unexpected}')
    if len(feature_cols) != EHR_DIM:
        raise AssertionError('Expected 176 EHR features')
    for c in feature_cols: study[c] = pd.to_numeric(study[c], errors='raise')
    study[feature_cols] = study[feature_cols].replace([np.inf, -np.inf], np.nan)
    return image, study, feature_cols


def image_embeddings(image, checkpoint, batch_size, workers, device):
    if not checkpoint.is_file(): raise FileNotFoundError(checkpoint)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(payload['state_dict'], strict=True)
    model.fc = nn.Identity()
    model.to(device).eval()
    for param in model.parameters(): param.requires_grad_(False)
    ordered = image.sort_values(KEYS + ['dicom_id']).reset_index(drop=True)
    loader = DataLoader(Images(ordered), batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=device.type == 'cuda')
    chunks = []
    with torch.inference_mode():
        for batch in loader: chunks.append(model(batch.to(device)).cpu().numpy())
    if not chunks: raise ValueError('No images available for embedding extraction')
    embeddings = np.concatenate(chunks).astype(np.float32)
    if embeddings.shape != (len(ordered), 2048):
        raise ValueError(f'Unexpected ResNet50 embedding shape: {embeddings.shape}')
    emb_cols = [f'image_emb_{i}' for i in range(2048)]
    emb_frame = pd.DataFrame(embeddings, columns=emb_cols)
    emb_frame[KEYS] = ordered[KEYS].reset_index(drop=True)
    pooled = emb_frame.groupby(KEYS, as_index=False)[emb_cols].mean()
    del model
    if device.type == 'cuda': torch.cuda.empty_cache()
    return pooled, emb_cols


def metric(y, p):
    return {'auroc': float(roc_auc_score(y, p)), 'auprc': float(average_precision_score(y, p))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--outcome', choices=['pneumonia', 'pneumothorax', 'mortality_48h'], required=True)
    ap.add_argument('--data-dir', type=Path, default=None)
    ap.add_argument('--image-data-dir', type=Path, default=None)
    ap.add_argument('--image-checkpoint-dir', type=Path, default=None)
    ap.add_argument('--output-dir', type=Path, default=None)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--patience', type=int, default=6)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--embedding-cache-dir', type=Path, default=None,
                    help='Optional directory for verified fold-specific study embeddings')
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]
    task = "mortality" if args.outcome == "mortality_48h" else "diagnosis"
    args.data_dir = args.data_dir or repo / "derived/v2" / task
    args.image_checkpoint_dir = args.image_checkpoint_dir or repo / "outputs/shared/image_only" / args.outcome
    args.output_dir = args.output_dir or repo / "outputs/v2/early_fusion" / args.outcome
    args.image_data_dir = args.image_data_dir or repo / "derived/v1" / task
    if args.folds < 2 or args.epochs < 1 or args.patience < 1:
        ap.error('folds>=2, epochs>=1, and patience>=1 are required')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    image, studies, features = load_data(args.data_dir, args.outcome, args.folds, args.image_data_dir)
    (args.output_dir / 'feature_names.json').write_text(json.dumps(features, indent=2))
    image_path = args.image_data_dir / f'multimodal_{args.outcome}_images.parquet'
    study_path = args.data_dir / f'multimodal_{args.outcome}_studies.parquet'
    manifest_hash = image_manifest_hash(image)
    input_hashes = {'image_parquet_sha256': sha256_file(image_path),
                    'study_parquet_sha256': sha256_file(study_path),
                    'image_manifest_sha256': manifest_hash}
    fold_provenance = []
    oof, fold_rows, histories = [], [], []
    for fold in range(args.folds):
        seed_all(args.seed + fold)
        train = studies.loc[studies.cv_fold.ne(fold)].copy().sort_values(KEYS).reset_index(drop=True)
        val = studies.loc[studies.cv_fold.eq(fold)].copy().sort_values(KEYS).reset_index(drop=True)
        if set(train.subject_id) & set(val.subject_id): raise ValueError('Patient leakage')
        if train[args.outcome].nunique() != 2 or val[args.outcome].nunique() != 2:
            raise ValueError(f'Fold {fold} requires both classes in train and validation')
        checkpoint = args.image_checkpoint_dir / f'{args.outcome}_fold{fold}_best.pt'
        checkpoint_hash = sha256_file(checkpoint)
        print(f'Fold {fold}: loading frozen ResNet50 embeddings from {checkpoint}', flush=True)
        pooled, emb_cols, cache_status = cached_image_embeddings(
            image, checkpoint, fold,
            (args.embedding_cache_dir / args.outcome) if args.embedding_cache_dir else None,
            args.batch_size,
            args.workers, device, manifest_hash, checkpoint_hash)
        fold_provenance.append({'fold': fold, 'image_checkpoint': str(checkpoint),
                                'image_checkpoint_sha256': checkpoint_hash,
                                'embedding_cache_status': cache_status,
                                'n_train_patients': int(train.subject_id.nunique()),
                                'n_val_patients': int(val.subject_id.nunique()),
                                'n_train_studies': int(len(train)),
                                'n_val_studies': int(len(val))})
        if pooled.duplicated(KEYS).any(): raise ValueError('Duplicate pooled study')
        train = train.merge(pooled, on=KEYS, how='left', validate='one_to_one')
        val = val.merge(pooled, on=KEYS, how='left', validate='one_to_one')
        if train[emb_cols].isna().any().any() or val[emb_cols].isna().any().any():
            raise ValueError('Missing image embedding for a study')
        imputer = SimpleImputer(strategy='median', keep_empty_features=True)
        scaler = StandardScaler()
        ehr_tr = scaler.fit_transform(imputer.fit_transform(train[features])).astype(np.float32)
        ehr_va = scaler.transform(imputer.transform(val[features])).astype(np.float32)
        joblib.dump({'imputer': imputer, 'scaler': scaler, 'features': features},
                    args.output_dir / f'fold_{fold}_ehr_preprocessor.joblib')
        img_tr = train[emb_cols].to_numpy(dtype=np.float32)
        img_va = val[emb_cols].to_numpy(dtype=np.float32)
        y_tr = train[args.outcome].to_numpy(dtype=np.float32)
        y_va = val[args.outcome].to_numpy(dtype=np.float32)
        train_ds = TensorDataset(torch.from_numpy(img_tr), torch.from_numpy(ehr_tr), torch.from_numpy(y_tr))
        loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        img_va_t = torch.from_numpy(img_va).to(device)
        ehr_va_t = torch.from_numpy(ehr_va).to(device)
        model = EarlyFusion(len(features)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
        positives = float(y_tr.sum()); negatives = float(len(y_tr) - positives)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives / positives, device=device))
        best_ap, best_epoch, best_pred = -1.0, -1, None
        for epoch in range(1, args.epochs + 1):
            model.train(); running = 0.0
            for im, ehr, y in loader:
                im, ehr, y = im.to(device), ehr.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(im, ehr), y)
                loss.backward(); optimizer.step()
                running += loss.item() * len(y)
            model.eval()
            with torch.inference_mode():
                pred = torch.sigmoid(model(img_va_t, ehr_va_t)).cpu().numpy()
            scores = metric(y_va, pred)
            histories.append({'fold': fold, 'epoch': epoch, 'train_loss': running / len(train), **scores})
            if scores['auprc'] > best_ap:
                best_ap, best_epoch, best_pred = scores['auprc'], epoch, pred.copy()
                torch.save({'state_dict': model.state_dict(), 'fold': fold, 'epoch': epoch,
                            'outcome': args.outcome, 'ehr_dim': len(features),
                            'image_checkpoint': str(checkpoint),
                            'image_checkpoint_sha256': checkpoint_hash,
                            'input_hashes': input_hashes, 'feature_names': features,
                            'embedding_extraction': EXTRACTION_SPEC,
                            'n_train_patients': int(train.subject_id.nunique()),
                            'n_val_patients': int(val.subject_id.nunique()),
                            'image_encoder_frozen': True,
                            'validation_note': 'ResNet50 checkpoint and fusion epoch both selected using this fold validation labels; developmental OOF metrics.'},
                           args.output_dir / f'fold_{fold}_best.pt')
            if epoch - best_epoch >= args.patience: break
        result = val[KEYS].copy()
        result['fold'] = fold
        result['y_true'] = y_va.astype(int)
        result['y_prob'] = best_pred
        oof.append(result)
        fold_rows.append({'fold': fold, 'best_epoch': best_epoch, 'n_train': len(train),
                          'n_val': len(val), **metric(y_va, best_pred)})
        print(f'Fold {fold}: best epoch={best_epoch}, AUPRC={best_ap:.4f}', flush=True)
        del model, img_va_t, ehr_va_t
        if device.type == 'cuda': torch.cuda.empty_cache()
    all_oof = pd.concat(oof, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    if all_oof.duplicated(KEYS).any() or len(all_oof) != len(studies):
        raise ValueError('OOF coverage mismatch')
    all_oof.to_csv(args.output_dir / 'oof_study_predictions.csv', index=False)
    pd.DataFrame(fold_rows).to_csv(args.output_dir / 'fold_metrics.csv', index=False)
    pd.DataFrame(histories).to_csv(args.output_dir / 'training_history.csv', index=False)
    summary = {'outcome': args.outcome, 'model': 'frozen_fold_specific_resnet50_plus_ehr_mlp',
               'n_studies': len(all_oof), 'n_folds': args.folds, 'n_ehr_features': len(features),
               'image_pooling': 'mean_2048d_embedding_per_study',
               'checkpoint_selection': 'validation_AUPRC', 'test_evaluated': False,
               'oof_metrics': metric(all_oof.y_true, all_oof.y_prob),
               'feature_names': features, 'input_hashes': input_hashes,
               'embedding_extraction': EXTRACTION_SPEC,
               'embedding_cache_dir': str(args.embedding_cache_dir) if args.embedding_cache_dir else None,
               'fold_provenance': fold_provenance,
               'validation_note': ('Fold-specific ResNet50 checkpoints were selected on the same '
                                   'validation folds used to select fusion epochs. OOF metrics '
                                   'are developmental and not fully independent generalization estimates.') }
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == '__main__': main()
