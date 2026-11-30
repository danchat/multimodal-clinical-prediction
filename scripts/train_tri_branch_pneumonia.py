#!/usr/bin/env python3
"""Three-branch pneumonia classifier: image head, EHR head, and joint head.

Frozen ResNet-18 embeddings; train/validation only. Global softmax gate combines
three learned logits. This is a neural multi-branch fusion.
"""
import argparse
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models

from train_early_fusion_pneumonia import extract_embeddings

ROOT = Path('/nfs/turbo/si-acastel/mimic-project')


class TriBranch(nn.Module):
    """Independent image/EHR/joint branches, with learned logit-level gating."""
    def __init__(self, ehr_dim):
        super().__init__()
        self.ehr_dim = ehr_dim
        self.image_head = nn.Sequential(
            nn.Linear(512, 64), nn.ReLU(), nn.Dropout(.3), nn.Linear(64, 1))
        self.ehr_head = nn.Sequential(
            nn.Linear(ehr_dim, 32), nn.ReLU(), nn.Dropout(.2), nn.Linear(32, 1))
        self.joint_head = nn.Sequential(
            nn.Linear(512 + ehr_dim, 128), nn.ReLU(), nn.Dropout(.3),
            nn.Linear(128, 32), nn.ReLU(), nn.Dropout(.2), nn.Linear(32, 1))
        self.gate_logits = nn.Parameter(torch.zeros(3))

    def forward(self, x, return_parts=False):
        image = x[:, :512]
        ehr = x[:, 512:]
        branch_logits = torch.cat([
            self.image_head(image), self.ehr_head(ehr), self.joint_head(x)], dim=1)
        weights = torch.softmax(self.gate_logits, dim=0)
        final_logit = (branch_logits * weights).sum(dim=1)
        return (final_logit, branch_logits, weights) if return_parts else final_logit


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        raise RuntimeError('CUDA GPU required. Submit the Slurm job.')

    root = args.root
    out = root / 'Capstone/results/tri_branch_pneumonia'
    out.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(root / 'Capstone/data/pneumonia_diagnosis_manifest.parquet')
    ehr = pd.read_parquet(root / 'Capstone/data/ehr_pneumonia_top10labs_pre_cxr_24h.parquet')
    features = json.loads((root / 'Capstone/results/xgboost_pneumonia/features.json').read_text())
    if len(features) != 43 or len(set(features)) != len(features):
        raise ValueError('Expected exactly 43 unique EHR features')
    for name, df in [('manifest', manifest), ('EHR', ehr)]:
        if df.study_id.duplicated().any():
            raise ValueError(f'Duplicate study_id in {name}')
        if df.groupby('subject_id').split.nunique().max() != 1:
            raise ValueError(f'Patient leakage in {name}')
    required = {'study_id', 'subject_id', 'split', 'pneumonia_label'}
    if not required.issubset(manifest.columns) or not required.issubset(ehr.columns):
        raise ValueError('Missing key columns')
    if not set(features).issubset(ehr.columns):
        raise ValueError('Missing EHR features')
    frame = manifest.merge(
        ehr[['study_id', 'subject_id', 'split', 'pneumonia_label'] + features],
        on='study_id', how='left', validate='one_to_one',
        suffixes=('', '_ehr'), indicator=True)
    if not (frame['_merge'] == 'both').all():
        raise ValueError('Missing EHR study rows')
    for col in ['subject_id', 'split', 'pneumonia_label']:
        if not (frame[col].astype(str) == frame[f'{col}_ehr'].astype(str)).all():
            raise ValueError(f'Manifest/EHR mismatch: {col}')
    if frame.groupby('subject_id').split.nunique().max() != 1:
        raise ValueError('Patient leakage after merge')
    train = frame.loc[frame.split == 'train'].reset_index(drop=True)
    val = frame.loc[frame.split == 'val'].reset_index(drop=True)
    if len(train) != 6832 or len(val) != 1504:
        raise ValueError('Unexpected split sizes')
    for part in [train, val]:
        if not part.pneumonia_label.isin([0, 1]).all():
            raise ValueError('Invalid label')
    print(f'Train: {len(train)}; validation: {len(val)}; EHR features: {len(features)}', flush=True)

    train_raw = train[features].apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan)
    val_raw = val[features].apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan)
    imputer = SimpleImputer(strategy='median', keep_empty_features=True)
    scaler = StandardScaler()
    ehr_train = scaler.fit_transform(imputer.fit_transform(train_raw)).astype(np.float32)
    ehr_val = scaler.transform(imputer.transform(val_raw)).astype(np.float32)
    joblib.dump({'imputer': imputer, 'scaler': scaler, 'feature_names': features},
                out / 'ehr_preprocessor.joblib')

    ckpt_path = root / 'Capstone/results/resnet_pneumonia/best.pt'
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    encoder = models.resnet18(weights=None)
    encoder.fc = nn.Linear(encoder.fc.in_features, 1)
    encoder.load_state_dict(checkpoint['state_dict'], strict=True)
    encoder.fc = nn.Identity()
    encoder = encoder.to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    print(f'Frozen ResNet checkpoint epoch: {checkpoint["epoch"]}', flush=True)
    image_train = extract_embeddings(encoder, train, device, args.batch_size, args.workers)
    image_val = extract_embeddings(encoder, val, device, args.batch_size, args.workers)
    del encoder
    torch.cuda.empty_cache()

    x_train = torch.from_numpy(np.concatenate([image_train, ehr_train], axis=1))
    x_val = torch.from_numpy(np.concatenate([image_val, ehr_val], axis=1)).to(device)
    y_train = torch.tensor(train.pneumonia_label.to_numpy(dtype=np.float32))
    y_val = val.pneumonia_label.to_numpy(dtype=np.int64)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch_size,
                        shuffle=True, num_workers=0)
    model = TriBranch(len(features)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    pos = float(y_train.sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(y_train) - pos) / pos], device=device))
    best_auc, best_epoch = -1., 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(y)
        model.eval()
        with torch.inference_mode():
            logits, branches, gate = model(x_val, return_parts=True)
            probabilities = torch.sigmoid(logits).cpu().numpy()
            branch_probabilities = torch.sigmoid(branches).cpu().numpy()
            gate_weights = gate.cpu().numpy().tolist()
        auc = float(roc_auc_score(y_val, probabilities))
        ap = float(average_precision_score(y_val, probabilities))
        record = {'epoch': epoch, 'train_loss': loss_sum / len(train),
                  'val_auroc': auc, 'val_auprc': ap,
                  'branch_weights': dict(zip(['image', 'ehr', 'joint'], gate_weights))}
        history.append(record)
        print(json.dumps(record), flush=True)
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            torch.save({'state_dict': model.state_dict(), 'epoch': epoch,
                        'val_auroc': auc, 'val_auprc': ap,
                        'ehr_dim': len(features), 'feature_names': features,
                        'resnet_checkpoint': str(ckpt_path),
                        'branch_weights': record['branch_weights']}, out / 'best.pt')
            predictions = val[['subject_id', 'hadm_id', 'study_id', 'split', 'pneumonia_label']].copy()
            predictions['predicted_probability'] = probabilities
            for idx, name in enumerate(['image_branch', 'ehr_branch', 'joint_branch']):
                predictions[f'{name}_probability'] = branch_probabilities[:, idx]
            predictions.to_csv(out / 'validation_predictions.csv', index=False)
        if epoch - best_epoch >= args.patience:
            print(f'Early stopping at epoch {epoch}', flush=True)
            break
    (out / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
    best = history[best_epoch - 1]
    (out / 'validation_metrics.json').write_text(json.dumps({
        'model': 'tri_branch_image_ehr_joint_neural_fusion',
        'best_epoch': best_epoch, 'val_auroc': best['val_auroc'],
        'val_auprc': best['val_auprc'], 'branch_weights': best['branch_weights'],
        'n_train': len(train), 'n_val': len(val), 'test_evaluated': False,
        'image_encoder_frozen': True,
        'resnet_pretrained': bool(checkpoint.get('pretrained', False)),
        'seed': args.seed
    }, indent=2) + '\n')
    print(f'Best epoch: {best_epoch}; validation AUROC: {best_auc:.6f}; '
          f'AUPRC: {best["val_auprc"]:.6f}', flush=True)
    print(f'Best branch weights: {best["branch_weights"]}', flush=True)
    print(f'Saved results to: {out}', flush=True)


if __name__ == '__main__':
    main()
