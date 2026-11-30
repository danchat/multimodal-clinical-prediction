#!/usr/bin/env python3
"""Generate held-out validation predictions from an existing ResNet-18 checkpoint.

Does not train the model or access the test split. Run on a GPU node.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path('/nfs/turbo/si-acastel/mimic-project')

class CXRDataset(Dataset):
    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True)
        self.tf = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
        ])

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row['image_path']) as img:
            x = self.tf(img.convert('RGB'))
        return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    root = args.root
    manifest = pd.read_parquet(root / 'Capstone/data/pneumonia_diagnosis_manifest.parquet')
    if manifest['study_id'].duplicated().any():
        raise ValueError('Duplicate study IDs in manifest')
    if manifest.groupby('subject_id')['split'].nunique().max() != 1:
        raise ValueError('Patient leakage across splits')
    val = manifest.loc[manifest['split'].eq('val')].copy().reset_index(drop=True)
    if len(val) != 1504 or val['pneumonia_label'].nunique() != 2:
        raise ValueError(f'Unexpected validation cohort: {len(val)} studies')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required; submit the provided Slurm GPU job')
    device = torch.device('cuda')
    checkpoint_path = root / 'Capstone/results/resnet_pneumonia/best.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.to(device).eval()
    loader = DataLoader(CXRDataset(val), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=True)
    probs = []
    with torch.inference_mode():
        for images in loader:
            logits = model(images.to(device, non_blocking=True)).flatten()
            probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
    if len(probs) != len(val) or not np.isfinite(probs).all():
        raise RuntimeError('Prediction count mismatch or nonfinite probabilities')
    y = val['pneumonia_label'].astype(int).to_numpy()
    auroc = roc_auc_score(y, probs)
    auprc = average_precision_score(y, probs)
    out = root / 'Capstone/results/resnet_pneumonia'
    out.mkdir(parents=True, exist_ok=True)
    result = val[['subject_id', 'hadm_id', 'study_id', 'split', 'pneumonia_label']].copy()
    result['predicted_probability'] = probs
    result.to_csv(out / 'validation_predictions.csv', index=False)
    print(f'Validation studies: {len(val)}', flush=True)
    print(f'Checkpoint epoch: {checkpoint["epoch"]}', flush=True)
    print(f'Validation AUROC: {auroc:.6f}', flush=True)
    print(f'Validation AUPRC: {auprc:.6f}', flush=True)
    print(f'Saved: {out / "validation_predictions.csv"}', flush=True)
    print('Expected checkpoint AUROC: 0.701487 (allow minor numerical variation)', flush=True)

if __name__ == '__main__':
    main()
