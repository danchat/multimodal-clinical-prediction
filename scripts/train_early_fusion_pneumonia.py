#!/usr/bin/env python3
"""Frozen ResNet18 embeddings + pre-CXR EHR features -> MLP pneumonia classifier.
Only train and validation splits are accessed. Test is deliberately untouched.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torchvision import models, transforms
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
import joblib

ROOT = Path('/nfs/turbo/si-acastel/mimic-project')

class ImageDataset(Dataset):
    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225])
        ])
    def __len__(self):
        return len(self.frame)
    def __getitem__(self, idx):
        with Image.open(self.frame.iloc[idx].image_path) as image:
            tensor = self.transform(image.convert('RGB'))
        return tensor

class FusionMLP(nn.Module):
    def __init__(self, ehr_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(512 + ehr_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

def extract_embeddings(encoder, frame, device, batch_size, workers):
    loader = DataLoader(ImageDataset(frame), batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=True)
    batches = []
    encoder.eval()
    with torch.inference_mode():
        for x in loader:
            batches.append(encoder(x.to(device, non_blocking=True)).cpu().numpy())
    result = np.concatenate(batches).astype(np.float32)
    if result.shape != (len(frame), 512):
        raise ValueError(f'Unexpected embedding shape: {result.shape}')
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        raise RuntimeError('A CUDA GPU is required; submit the Slurm job.')

    root = args.root
    out = root / 'Capstone/results/early_fusion_pneumonia'
    out.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(root / 'Capstone/data/pneumonia_diagnosis_manifest.parquet')
    ehr = pd.read_parquet(root / 'Capstone/data/ehr_pneumonia_top10labs_pre_cxr_24h.parquet')
    features = json.loads((root / 'Capstone/results/xgboost_pneumonia/features.json').read_text())
    if len(features) != 43 or len(features) != len(set(features)):
        raise ValueError(f'Unexpected EHR feature list: {len(features)}')
    for name, df in [('manifest', manifest), ('EHR', ehr)]:
        if df.study_id.duplicated().any():
            raise ValueError(f'Duplicate study IDs in {name}')
        if df.groupby('subject_id').split.nunique().max() != 1:
            raise ValueError(f'Patient leakage in {name}')
    required = {'study_id', 'subject_id', 'split', 'pneumonia_label'}
    if not required.issubset(manifest.columns) or not required.issubset(ehr.columns):
        raise ValueError('Missing identifiers, split, or labels')
    if not set(features).issubset(ehr.columns):
        raise ValueError('Missing expected EHR feature columns')
    frame = manifest.merge(ehr[['study_id', 'subject_id', 'split', 'pneumonia_label'] + features],
                           on='study_id', how='left', validate='one_to_one',
                           suffixes=('', '_ehr'), indicator=True)
    if not (frame._merge == 'both').all():
        raise ValueError('Some image studies have no EHR feature row')
    for col in ['subject_id', 'split', 'pneumonia_label']:
        if not (frame[col].astype(str) == frame[f'{col}_ehr'].astype(str)).all():
            raise ValueError(f'Manifest/EHR mismatch: {col}')
    if frame.groupby('subject_id').split.nunique().max() != 1:
        raise ValueError('Patient leakage after join')
    train = frame.loc[frame.split == 'train'].reset_index(drop=True)
    val = frame.loc[frame.split == 'val'].reset_index(drop=True)
    assert len(train) == 6832 and len(val) == 1504, 'Unexpected split sizes'
    for part in [train, val]:
        if not part.pneumonia_label.isin([0, 1]).all():
            raise ValueError('Non-binary label')
    print(f'Train: {len(train)}; validation: {len(val)}; EHR features: {len(features)}', flush=True)

    # Fit preprocessing on training only. Missingness indicators are already features.
    train_raw = train[features].apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan)
    val_raw = val[features].apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan)
    imputer = SimpleImputer(strategy='median', keep_empty_features=True)
    scaler = StandardScaler()
    x_ehr_train = scaler.fit_transform(imputer.fit_transform(train_raw)).astype(np.float32)
    x_ehr_val = scaler.transform(imputer.transform(val_raw)).astype(np.float32)
    joblib.dump({'imputer': imputer, 'scaler': scaler, 'feature_names': features}, out / 'ehr_preprocessor.joblib')

    checkpoint_path = root / 'Capstone/results/resnet_pneumonia/best.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    resnet = models.resnet18(weights=None)
    resnet.fc = nn.Linear(resnet.fc.in_features, 1)
    resnet.load_state_dict(checkpoint['state_dict'], strict=True)
    resnet.fc = nn.Identity()
    resnet = resnet.to(device).eval()
    for param in resnet.parameters():
        param.requires_grad_(False)
    print(f'ResNet checkpoint epoch: {checkpoint["epoch"]}; frozen image encoder', flush=True)
    image_train = extract_embeddings(resnet, train, device, args.batch_size, args.workers)
    image_val = extract_embeddings(resnet, val, device, args.batch_size, args.workers)
    del resnet
    torch.cuda.empty_cache()

    x_train = torch.from_numpy(np.concatenate([image_train, x_ehr_train], axis=1))
    x_val = torch.from_numpy(np.concatenate([image_val, x_ehr_val], axis=1)).to(device)
    y_train = torch.tensor(train.pneumonia_label.to_numpy(dtype=np.float32))
    y_val = val.pneumonia_label.to_numpy(dtype=np.int64)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch_size,
                        shuffle=True, num_workers=0)
    net = FusionMLP(len(features)).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-3)
    pos = float(y_train.sum()); neg = len(y_train) - pos
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], device=device))
    best_auc = -1.0
    best_epoch = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        net.train(); running_loss = 0.0
        for x, y in loader:
            x = x.to(device); y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net(x), y)
            loss.backward(); optimizer.step()
            running_loss += loss.item() * len(y)
        net.eval()
        with torch.inference_mode():
            probabilities = torch.sigmoid(net(x_val)).cpu().numpy()
        auc = float(roc_auc_score(y_val, probabilities))
        ap = float(average_precision_score(y_val, probabilities))
        record = {'epoch': epoch, 'train_loss': running_loss / len(train),
                  'val_auroc': auc, 'val_auprc': ap}
        history.append(record)
        print(json.dumps(record), flush=True)
        if auc > best_auc:
            best_auc = auc; best_epoch = epoch
            torch.save({'state_dict': net.state_dict(), 'epoch': epoch,
                        'val_auroc': auc, 'val_auprc': ap, 'ehr_dim': len(features),
                        'resnet_checkpoint': str(checkpoint_path),
                        'feature_names': features}, out / 'best.pt')
            predictions = val[['subject_id', 'hadm_id', 'study_id', 'split', 'pneumonia_label']].copy()
            predictions['predicted_probability'] = probabilities
            predictions.to_csv(out / 'validation_predictions.csv', index=False)
        if epoch - best_epoch >= args.patience:
            print(f'Early stopping at epoch {epoch}', flush=True)
            break
    (out / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
    (out / 'validation_metrics.json').write_text(json.dumps({
        'model': 'frozen_resnet18_embedding_plus_ehr_mlp',
        'best_epoch': best_epoch, 'val_auroc': best_auc,
        'val_auprc': next(x['val_auprc'] for x in history if x['epoch'] == best_epoch),
        'n_train': len(train), 'n_val': len(val), 'test_evaluated': False,
        'resnet_pretrained': bool(checkpoint.get('pretrained', False)),
        'image_encoder_frozen': True, 'seed': args.seed,
    }, indent=2) + '\n')
    print(f'Best epoch: {best_epoch}; validation AUROC: {best_auc:.6f}', flush=True)
    print(f'Saved results to: {out}', flush=True)

if __name__ == '__main__':
    main()
