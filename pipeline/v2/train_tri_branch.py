#!/usr/bin/env python3
"""TNF-inspired three-branch fusion for pneumonia, pneumothorax, or mortality.

Uses the exact feature schema, study-mean ResNet50 embeddings, and optional
verified embedding cache from early_fusion.py. Official test is never used.
The three branch-specific weighted BCE losses follow Zheng et al. (2024),
TNF: Tri-branch Neural Fusion for Multimodal Medical Data Classification,
arXiv:2403.01802. Inference averages three branch probabilities equally.
This is an adaptation, not a reproduction of the published architecture.

Caution: fold-specific image checkpoints were selected using the same validation
folds used here for fusion checkpoint selection. OOF results are developmental.

Example usage:
    python train_tri_branch.py \
        --outcome mortality_48h \
        --data-dir derived/mortality_v2 \
        --image-data-dir derived/mortality \
        --image-checkpoint-dir outputs/image_only/mortality_48h \
        --output-dir outputs/tri_branch_mortality_48h \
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
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from early_fusion import (
    KEYS, EHR_DIM, EMBEDDING_DIM, EXTRACTION_SPEC,
    cached_image_embeddings, image_manifest_hash, load_data, metric,
    seed_all, sha256_file,
)

BRANCHES = ('image', 'ehr', 'joint')
VALIDATION_NOTE = (
    'Fold-specific ResNet50 checkpoint selection and TNF epoch selection reuse '
    'the corresponding validation fold. OOF scores are developmental, not '
    'fully independent generalization estimates; use untouched official test '
    'data for final evaluation.'
)


class TriBranch(nn.Module):
    """Independent image, EHR, and joint prediction heads on fixed inputs."""

    def __init__(self, ehr_dim: int = EHR_DIM):
        super().__init__()
        self.image_head = nn.Sequential(
            nn.Linear(EMBEDDING_DIM, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 1),
        )
        self.ehr_head = nn.Sequential(
            nn.Linear(ehr_dim, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 1),
        )
        self.joint_head = nn.Sequential(
            nn.Linear(EMBEDDING_DIM + ehr_dim, 128), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(128, 32), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(32, 1),
        )

    def forward(self, image: torch.Tensor, ehr: torch.Tensor):
        """Return (N,3) branch logits; columns image, EHR, joint."""
        return torch.cat((
            self.image_head(image),
            self.ehr_head(ehr),
            self.joint_head(torch.cat((image, ehr), dim=1)),
        ), dim=1)


def probabilities_from_logits(logits: torch.Tensor):
    """TNF inference: arithmetic mean of probabilities, not of logits."""
    branch_probs = torch.sigmoid(logits)
    return branch_probs.mean(dim=1), branch_probs


def evaluate(model, image, ehr, batch_size, device):
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(image), batch_size):
            im = torch.from_numpy(image[start:start + batch_size]).to(device)
            eh = torch.from_numpy(ehr[start:start + batch_size]).to(device)
            combined, branches = probabilities_from_logits(model(im, eh))
            outputs.append(torch.cat((combined[:, None], branches), dim=1).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outcome', choices=['pneumonia', 'pneumothorax', 'mortality_48h'], required=True)
    parser.add_argument('--data-dir', type=Path, default=None)
    parser.add_argument('--image-data-dir', type=Path, default=None)
    parser.add_argument('--image-checkpoint-dir', type=Path, default=None)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--embedding-cache-dir', type=Path, default=None)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--image-loss-weight', type=float, default=0.1)
    parser.add_argument('--ehr-loss-weight', type=float, default=0.1)
    parser.add_argument('--joint-loss-weight', type=float, default=0.8)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    task = "mortality" if args.outcome == "mortality_48h" else "diagnosis"
    args.data_dir = args.data_dir or repo / "derived/v2" / task
    args.image_checkpoint_dir = args.image_checkpoint_dir or repo / "outputs/shared/image_only" / args.outcome
    args.output_dir = args.output_dir or repo / "outputs/v2/tri_branch" / args.outcome
    args.image_data_dir = args.image_data_dir or repo / "derived/v1" / task
    if args.folds < 2 or args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        parser.error('folds>=2, epochs>=1, patience>=1, batch-size>=1 required')
    if args.lr <= 0 or args.workers < 0:
        parser.error('lr must be positive and workers nonnegative')
    weights = np.array([args.image_loss_weight, args.ehr_loss_weight,
                        args.joint_loss_weight], dtype=np.float32)
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        parser.error('loss weights must be finite, nonnegative, and at least one positive')
    # Keep weights as specified, rather than silently renormalizing them.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    images, studies, features = load_data(args.data_dir, args.outcome, args.folds, args.image_data_dir)
    if len(features) != EHR_DIM:
        raise ValueError('TNF and early fusion must use identical 176-feature EHR schema')
    manifest_hash = image_manifest_hash(images)
    hashes = {
        'image_parquet_sha256': sha256_file(args.image_data_dir / f'multimodal_{args.outcome}_images.parquet'),
        'study_parquet_sha256': sha256_file(args.data_dir / f'multimodal_{args.outcome}_studies.parquet'),
        'image_manifest_sha256': manifest_hash,
    }
    (args.output_dir / 'feature_names.json').write_text(json.dumps(features, indent=2) + '\n')
    all_oof, fold_metrics, history, provenance = [], [], [], []
    for fold in range(args.folds):
        seed_all(args.seed + fold)
        train = studies.loc[studies.cv_fold.ne(fold)].sort_values(KEYS).reset_index(drop=True).copy()
        val = studies.loc[studies.cv_fold.eq(fold)].sort_values(KEYS).reset_index(drop=True).copy()
        if set(train.subject_id) & set(val.subject_id):
            raise ValueError(f'Patient leakage in fold {fold}')
        if train[args.outcome].nunique() != 2 or val[args.outcome].nunique() != 2:
            raise ValueError(f'Fold {fold} needs both classes in train and validation')
        checkpoint = args.image_checkpoint_dir / f'{args.outcome}_fold{fold}_best.pt'
        checkpoint_hash = sha256_file(checkpoint)
        pooled, emb_cols, cache_status = cached_image_embeddings(
            images, checkpoint, fold,
            args.embedding_cache_dir / args.outcome if args.embedding_cache_dir else None,
            args.batch_size, args.workers, device, manifest_hash, checkpoint_hash,
        )
        if len(emb_cols) != EMBEDDING_DIM or pooled.duplicated(KEYS).any():
            raise ValueError('Invalid image embeddings')
        train = train.merge(pooled, on=KEYS, how='left', validate='one_to_one')
        val = val.merge(pooled, on=KEYS, how='left', validate='one_to_one')
        if train[emb_cols].isna().any().any() or val[emb_cols].isna().any().any():
            raise ValueError('Missing study-level image embeddings')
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
        loader = DataLoader(TensorDataset(torch.from_numpy(img_tr),
                                          torch.from_numpy(ehr_tr), torch.from_numpy(y_tr)),
                            batch_size=args.batch_size, shuffle=True)
        model = TriBranch(len(features)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
        pos = float(y_tr.sum())
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y_tr) - pos) / pos,
                                                                  device=device))
        loss_weights = torch.tensor(weights, device=device)
        best_ap, best_epoch, best_predictions = -1.0, -1, None
        fold_info = {
            'fold': fold, 'n_train_studies': len(train), 'n_val_studies': len(val),
            'n_train_patients': int(train.subject_id.nunique()),
            'n_val_patients': int(val.subject_id.nunique()),
            'image_checkpoint': str(checkpoint),
            'image_checkpoint_sha256': checkpoint_hash,
            'embedding_cache_status': cache_status,
        }
        provenance.append(fold_info)
        for epoch in range(1, args.epochs + 1):
            model.train()
            running = 0.0
            for im, ehr, labels in loader:
                im, ehr, labels = im.to(device), ehr.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(im, ehr)
                branch_losses = torch.stack([criterion(logits[:, j], labels) for j in range(3)])
                loss = (loss_weights * branch_losses).sum()
                loss.backward()
                optimizer.step()
                running += float(loss.item()) * len(labels)
            pred = evaluate(model, img_va, ehr_va, args.batch_size, device)
            scores = metric(y_va, pred[:, 0])
            record = {'fold': fold, 'epoch': epoch, 'train_loss': running / len(train),
                      'val_auroc': scores['auroc'], 'val_auprc': scores['auprc']}
            for j, branch in enumerate(BRANCHES):
                branch_scores = metric(y_va, pred[:, j + 1])
                record[f'{branch}_auroc'] = branch_scores['auroc']
                record[f'{branch}_auprc'] = branch_scores['auprc']
            history.append(record)
            if scores['auprc'] > best_ap:
                best_ap, best_epoch, best_predictions = scores['auprc'], epoch, pred.copy()
                torch.save({
                    'state_dict': model.state_dict(), 'fold': fold, 'epoch': epoch,
                    'outcome': args.outcome, 'ehr_dim': len(features), 'feature_names': features,
                    'architecture': 'tnf_inspired_independent_three_heads',
                    'inference': 'equal_mean_of_three_branch_probabilities',
                    'loss_weights': dict(zip(BRANCHES, map(float, weights))),
                    'image_checkpoint': str(checkpoint),
                    'image_checkpoint_sha256': checkpoint_hash,
                    'input_hashes': hashes, 'embedding_extraction': EXTRACTION_SPEC,
                    'image_encoder_frozen': True, 'fold_provenance': fold_info,
                    'validation_note': VALIDATION_NOTE,
                }, args.output_dir / f'fold_{fold}_best.pt')
            if epoch - best_epoch >= args.patience:
                break
        result = val[KEYS].copy()
        result['fold'] = fold
        result['y_true'] = y_va.astype(int)
        result['y_prob'] = best_predictions[:, 0]
        for j, branch in enumerate(BRANCHES):
            result[f'{branch}_prob'] = best_predictions[:, j + 1]
        all_oof.append(result)
        row = {'fold': fold, 'best_epoch': best_epoch, 'n_train': len(train),
               'n_val': len(val), **metric(y_va, best_predictions[:, 0])}
        for j, branch in enumerate(BRANCHES):
            scores = metric(y_va, best_predictions[:, j + 1])
            row[f'{branch}_auroc'] = scores['auroc']
            row[f'{branch}_auprc'] = scores['auprc']
        fold_metrics.append(row)
        print(f'Fold {fold}: best epoch {best_epoch}, ensemble AUPRC {best_ap:.4f}', flush=True)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    oof = pd.concat(all_oof, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    if len(oof) != len(studies) or oof.duplicated(KEYS).any():
        raise ValueError('OOF study coverage mismatch')
    oof.to_csv(args.output_dir / 'oof_study_predictions.csv', index=False)
    pd.DataFrame(fold_metrics).to_csv(args.output_dir / 'fold_metrics.csv', index=False)
    pd.DataFrame(history).to_csv(args.output_dir / 'training_history.csv', index=False)
    summary = {
        'outcome': args.outcome, 'model': 'tnf_inspired_tri_branch',
        'reference': 'Zheng et al. (2024), arXiv:2403.01802',
        'n_studies': len(oof), 'n_folds': args.folds, 'n_ehr_features': len(features),
        'feature_names': features, 'image_encoder_frozen': True,
        'image_pooling': 'mean_2048d_embedding_per_study',
        'branch_architectures': {'image': '2048-64-1', 'ehr': f'{len(features)}-32-1',
                                 'joint': f'{EMBEDDING_DIM + len(features)}-128-32-1'},
        'loss_weights': dict(zip(BRANCHES, map(float, weights))),
        'inference': 'equal_mean_of_three_branch_probabilities',
        'checkpoint_selection': 'validation_study_AUPRC',
        'oof_metrics': metric(oof.y_true, oof.y_prob),
        'branch_oof_metrics': {b: metric(oof.y_true, oof[f'{b}_prob']) for b in BRANCHES},
        'input_hashes': hashes, 'embedding_extraction': EXTRACTION_SPEC,
        'embedding_cache_dir': str(args.embedding_cache_dir) if args.embedding_cache_dir else None,
        'fold_provenance': provenance, 'test_evaluated': False,
        'validation_note': VALIDATION_NOTE,
    }
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
