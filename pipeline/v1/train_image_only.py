#!/usr/bin/env python3
"""Five-fold image-only ResNet50 baseline on the paired multimodal cohort.

Reproduces Milestone II's image preprocessing and main training settings.
Consumes frozen patient-level cv_fold assignments; never generates new folds.
Does NOT inspect or score the held-out test set.

Example usage:
python train_image_only.py \
  --data-dir derived/multimodal \
  --outcome pneumonia \
  --output-dir outputs/image_only/pneumonia

Optional study-level checkpoint selection:
python train_image_only.py \
  --data-dir derived/multimodal \
  --outcome pneumonia \
  --output-dir outputs/image_only/pneumonia_study_selection \
  --selection-level study \
  --study-aggregation mean

For Mortality:
python train_image_only.py \
    --data-dir derived/mortality \
    --outcome mortality_48h \
    --output-dir outputs/image_only/mortality_48h
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

OUTCOMES = ('pneumonia', 'pneumothorax', 'mortality_48h')


class CXRDataset(Dataset):
    def __init__(self, frame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row.image_path) as image:
            x = self.transform(image.convert('RGB'))
        return x, torch.tensor(float(row.y_true), dtype=torch.float32)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, loss_fn, device):
    model.eval()
    ys, ps, loss_sum = [], [], 0.0
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x).squeeze(1)
            loss_sum += float(loss_fn(logits, y).item()) * len(y)
            ys.append(y.cpu().numpy())
            ps.append(torch.sigmoid(logits).cpu().numpy())
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    return dict(loss=loss_sum / len(y), auroc=float(roc_auc_score(y, p)),
                auprc=float(average_precision_score(y, p)), y=y, p=p)


def train_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    loss_sum = 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad()
        loss = loss_fn(model(x).squeeze(1), y)
        loss.backward()
        optimizer.step()
        loss_sum += float(loss.item()) * len(y)
    return loss_sum / len(loader.dataset)


def load_cohort(path, outcome, n_folds):
    df = pd.read_parquet(path)
    required = {'subject_id', 'study_id', 'dicom_id', 'image_path', 'split', 'cv_fold', outcome}
    if missing := required - set(df.columns):
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if df.dicom_id.duplicated().any():
        raise ValueError('Duplicate dicom_id values')
    if not df[outcome].isin([0, 1]).all():
        raise ValueError('Outcome must contain definite binary labels only')
    df = df.rename(columns={outcome: 'y_true'}).copy()
    df['cv_fold'] = pd.to_numeric(df.cv_fold, errors='raise').astype(int)
    df['split'] = df['split'].astype(str).str.lower()
    if not set(df['split']).issubset({'train', 'validate', 'test'}):
        raise ValueError('Unexpected official split values')
    if (df.groupby('subject_id').cv_fold.nunique() > 1).any():
        raise ValueError('Patient appears in multiple CV folds')
    # Official train and validate are pooled for CV; only test must be isolated.
    patient_test = df.assign(is_test=df['split'].eq('test')).groupby('subject_id')['is_test'].nunique()
    if (patient_test > 1).any():
        raise ValueError('Patient appears in both official development and test sets')
    if (df.groupby(['subject_id', 'study_id'])['y_true'].nunique() > 1).any():
        raise ValueError('Inconsistent outcome labels within a study')
    if (df.groupby(['subject_id', 'study_id'])['cv_fold'].nunique() > 1).any():
        raise ValueError('Study appears in multiple CV folds')
    is_test = df.split.eq('test')
    if not (df.loc[is_test, 'cv_fold'] == -1).all():
        raise ValueError('Test rows must have cv_fold=-1')
    if not df.loc[~is_test, 'cv_fold'].between(0, n_folds - 1).all():
        raise ValueError('Non-test rows have invalid CV fold')
    if set(df.loc[~is_test, 'cv_fold']) != set(range(n_folds)):
        raise ValueError('Not all requested folds are represented')
    if not df.loc[~is_test].image_path.map(lambda p: Path(p).is_file()).all():
        raise FileNotFoundError('At least one training/validation image_path does not exist')
    return df.loc[~is_test].sort_values(['subject_id', 'study_id', 'dicom_id']).reset_index(drop=True)


def study_predictions(image_preds, aggregation='mean'):
    if aggregation != 'mean':
        raise ValueError(f'Unsupported study aggregation: {aggregation}')
    study = image_preds.groupby(['subject_id', 'study_id', 'fold'], as_index=False).agg(
        y_true=('y_true', 'first'), y_prob=('y_prob', aggregation), n_images=('dicom_id', 'size'))
    consistency = image_preds.groupby(['subject_id', 'study_id']).y_true.nunique()
    if (consistency != 1).any():
        raise ValueError('Inconsistent labels within study')
    return study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--outcome', choices=OUTCOMES, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--weights', choices=['imagenet', 'none'], default='imagenet')
    parser.add_argument('--selection-level', choices=['image', 'study'], default='image',
                        help='Validation AUPRC level for checkpoint selection (default: image)')
    parser.add_argument('--study-aggregation', choices=['mean'], default='mean',
                        help='How to pool multiple image probabilities per study (default: mean)')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    task = "mortality" if args.outcome == "mortality_48h" else "diagnosis"
    args.data_dir = args.data_dir or repo / "derived/v1" / task
    args.output_dir = args.output_dir or repo / "outputs/shared/image_only" / args.outcome
    if args.epochs < 1 or args.folds < 2:
        parser.error('--epochs must be >=1 and --folds must be >=2')
    seed_everything(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    input_file = args.data_dir / f'multimodal_{args.outcome}_images.parquet'
    frame = load_cohort(input_file, args.outcome, args.folds)
    print(f'Outcome: {args.outcome}; non-test images: {len(frame)}; patients: {frame.subject_id.nunique()}; device: {device}', flush=True)

    # Exact Milestone II transforms: Resize(256), CenterCrop(224), ImageNet normalization.
    preprocess = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize(mean=[.485, .456, .406], std=[.229, .224, .225])
    ])
    all_preds, history, fold_metrics = [], [], []
    for fold in range(args.folds):
        seed_everything(args.seed + fold)
        train = frame.loc[frame.cv_fold != fold].reset_index(drop=True)
        val = frame.loc[frame.cv_fold == fold].reset_index(drop=True)
        if set(train.subject_id) & set(val.subject_id):
            raise AssertionError('Patient leakage across train and validation')
        if train.y_true.nunique() != 2 or val.y_true.nunique() != 2:
            raise ValueError(f'Fold {fold} does not contain both classes')
        train_loader = DataLoader(CXRDataset(train, preprocess), batch_size=args.batch_size,
                                  shuffle=True, num_workers=args.workers, pin_memory=device.type == 'cuda')
        val_loader = DataLoader(CXRDataset(val, preprocess), batch_size=args.batch_size,
                                shuffle=False, num_workers=args.workers, pin_memory=device.type == 'cuda')
        weights = models.ResNet50_Weights.DEFAULT if args.weights == 'imagenet' else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 1)
        model.to(device)
        pos = int(train.y_true.sum())
        neg = len(train) - pos
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], dtype=torch.float32, device=device))
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        best_ap, best_epoch, best_probs = -1.0, None, None
        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(model, train_loader, loss_fn, optimizer, device)
            metrics = evaluate(model, val_loader, loss_fn, device)
            epoch_image = val[['subject_id', 'study_id', 'dicom_id', 'y_true']].copy()
            epoch_image['fold'] = fold
            epoch_image['y_prob'] = metrics['p']
            epoch_study = study_predictions(epoch_image, args.study_aggregation)
            study_ap = float(average_precision_score(epoch_study.y_true, epoch_study.y_prob))
            study_auc = float(roc_auc_score(epoch_study.y_true, epoch_study.y_prob))
            selection_ap = metrics['auprc'] if args.selection_level == 'image' else study_ap
            history.append(dict(fold=fold, epoch=epoch, train_loss=train_loss,
                                val_loss=metrics['loss'], val_auroc=metrics['auroc'],
                                val_auprc=metrics['auprc'], val_study_auroc=study_auc,
                                val_study_auprc=study_ap, selection_auprc=selection_ap,
                                pos_weight=neg / pos))
            print(f'Fold {fold} epoch {epoch}: loss={train_loss:.4f} val_AUROC={metrics["auroc"]:.4f} val_AUPRC={metrics["auprc"]:.4f}', flush=True)
            if selection_ap > best_ap:
                best_ap, best_epoch = selection_ap, epoch
                best_probs = metrics['p'].copy()
                torch.save({'state_dict': model.state_dict(), 'fold': fold, 'epoch': epoch,
                            'outcome': args.outcome, 'image_embedding_dim': 2048,
                            'weights': args.weights, 'cv_seed': args.seed,
                            'selection_level': args.selection_level,
                            'study_aggregation': args.study_aggregation,
                            'n_train_patients': int(train.subject_id.nunique()),
                            'n_val_patients': int(val.subject_id.nunique()),
                            'n_train_studies': int(train.study_id.nunique()),
                            'n_val_studies': int(val.study_id.nunique())},
                           args.output_dir / f'{args.outcome}_fold{fold}_best.pt')
        predictions = val[['subject_id', 'study_id', 'dicom_id', 'image_path', 'y_true']].copy()
        predictions['fold'] = fold
        predictions['y_prob'] = best_probs
        all_preds.append(predictions)
        best_image = predictions
        best_study = study_predictions(best_image, args.study_aggregation)
        fold_metrics.append(dict(fold=fold, best_epoch=best_epoch, selection_level=args.selection_level,
                                 selection_auprc=best_ap,
                                 val_auprc=float(average_precision_score(val.y_true, best_probs)),
                                 val_auroc=float(roc_auc_score(val.y_true, best_probs)),
                                 val_study_auprc=float(average_precision_score(best_study.y_true, best_study.y_prob)),
                                 val_study_auroc=float(roc_auc_score(best_study.y_true, best_study.y_prob)),
                                 n_val_images=len(val), n_val_studies=val.study_id.nunique(),
                                 n_val_patients=val.subject_id.nunique()))
        pd.DataFrame(history).to_csv(args.output_dir / 'training_history.csv', index=False)
        pd.DataFrame(fold_metrics).to_csv(args.output_dir / 'fold_metrics.csv', index=False)
    image_oof = pd.concat(all_preds, ignore_index=True)
    study_oof = study_predictions(image_oof, args.study_aggregation)
    image_oof.to_csv(args.output_dir / 'oof_image_predictions.csv', index=False)
    study_oof.to_csv(args.output_dir / 'oof_study_predictions.csv', index=False)
    summary = {
        'outcome': args.outcome, 'epochs': args.epochs, 'folds': args.folds,
        'preprocessing': 'Resize(256), CenterCrop(224), ToTensor, ImageNet normalize',
        'model': 'torchvision ResNet50, fc=1, Adam, weighted BCE',
        'checkpoint_selection': f'best validation {args.selection_level}-level AUPRC',
        'selection_level': args.selection_level,
        'study_aggregation': args.study_aggregation,
        'study_pooling': f'{args.study_aggregation} image probabilities (not independently validated)',
        'oof_image_auroc': float(roc_auc_score(image_oof.y_true, image_oof.y_prob)),
        'oof_image_auprc': float(average_precision_score(image_oof.y_true, image_oof.y_prob)),
        'oof_study_auroc': float(roc_auc_score(study_oof.y_true, study_oof.y_prob)),
        'oof_study_auprc': float(average_precision_score(study_oof.y_true, study_oof.y_prob)),
        'test_evaluated': False,
    }
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
