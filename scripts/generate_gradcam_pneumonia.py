#!/usr/bin/env python3
"""Generate pneumonia-positive Grad-CAM overlays for a trained ResNet18 baseline.

Uses validation images only; preserves training-time preprocessing and architecture.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torchvision import models, transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/nfs/turbo/si-acastel/mimic-project')
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN.tolist(), STD.tolist()),
])


def load_image(path):
    with Image.open(path) as img:
        img = img.convert('RGB')
        # Display exactly the image after the model's resizing, before normalization.
        resized = img.resize((224, 224), resample=Image.Resampling.BILINEAR)
        display = np.asarray(resized, dtype=np.float32) / 255.0
        x = TF(img).unsqueeze(0)
    return x, display


def gradcam(model, x, device):
    """Grad-CAM for the pneumonia-positive logit at layer4[-1].conv2."""
    activations = {}
    gradients = {}

    def forward_hook(module, inputs, output):
        activations['value'] = output
        output.register_hook(lambda grad: gradients.__setitem__('value', grad))

    handle = model.layer4[-1].conv2.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logit = model(x.to(device)).reshape(-1)[0]
            prob = torch.sigmoid(logit).item()
            logit.backward()
        a = activations['value'].detach()[0]
        g = gradients['value'].detach()[0]
        weights = g.mean(dim=(1, 2), keepdim=True)
        heat = torch.relu((weights * a).sum(dim=0))
        heat = torch.nn.functional.interpolate(
            heat[None, None], size=(224, 224), mode='bilinear', align_corners=False
        )[0, 0].cpu().numpy()
        heat -= heat.min()
        if heat.max() > 0:
            heat /= heat.max()
        return prob, heat
    finally:
        handle.remove()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'Capstone/results/resnet_pneumonia/best.pt')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'Capstone/data/pneumonia_diagnosis_manifest.parquet')
    parser.add_argument('--outdir', type=Path, default=ROOT / 'Capstone/results/gradcam_pneumonia')
    parser.add_argument('--samples-per-class', type=int, default=80,
                        help='Number of validation images sampled from each true-label class')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device, flush=True)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model = model.to(device).eval()
    print('Loaded checkpoint from epoch:', checkpoint.get('epoch'), flush=True)

    df = pd.read_parquet(args.manifest)
    df = df[df['split'] == 'val'].copy()
    if df.empty or df['pneumonia_label'].nunique() != 2:
        raise ValueError('Validation manifest must contain both pneumonia labels')
    if not df['study_id'].is_unique:
        raise ValueError('Expected one row per study')

    sampled = []
    for label in (0, 1):
        subset = df[df['pneumonia_label'] == label]
        sampled.append(subset.sample(n=min(len(subset), args.samples_per_class), random_state=args.seed))
    candidates = pd.concat(sampled).reset_index(drop=True)

    scored = []
    with torch.inference_mode():
        for i, row in candidates.iterrows():
            x, _ = load_image(row['image_path'])
            prob = torch.sigmoid(model(x.to(device)).reshape(-1)[0]).item()
            scored.append({'idx': i, 'prob': prob, 'label': int(row['pneumonia_label'])})
    score_df = pd.DataFrame(scored)

    # Three illustrative cases; do not imply clinical localization from these heatmaps.
    cases = []
    tp = score_df[(score_df.label == 1) & (score_df.prob >= 0.5)].sort_values('prob', ascending=False)
    tn = score_df[(score_df.label == 0) & (score_df.prob < 0.5)].sort_values('prob')
    fp = score_df[(score_df.label == 0) & (score_df.prob >= 0.5)].sort_values('prob', ascending=False)
    for name, subset in [('True positive', tp), ('True negative', tn), ('False positive', fp)]:
        if not subset.empty:
            cases.append((name, subset.iloc[0]))
        else:
            print(f'No {name.lower()} found among sampled validation examples; omitting.', flush=True)
    if not cases:
        raise RuntimeError('No cases selected. Increase --samples-per-class.')

    fig, axes = plt.subplots(len(cases), 2, figsize=(9, 4.3 * len(cases)), squeeze=False)
    metadata = []
    for r, (case_name, chosen) in enumerate(cases):
        row = candidates.iloc[int(chosen['idx'])]
        x, display = load_image(row['image_path'])
        prob, heat = gradcam(model, x, device)
        gray = display.mean(axis=2)
        axes[r, 0].imshow(gray, cmap='gray', vmin=0, vmax=1)
        axes[r, 0].set_title(f'{case_name} — original X-ray')
        axes[r, 1].imshow(gray, cmap='gray', vmin=0, vmax=1)
        axes[r, 1].imshow(heat, cmap='jet', alpha=0.45, vmin=0, vmax=1)
        axes[r, 1].set_title(f'Grad-CAM toward pneumonia | p={prob:.3f}')
        for ax in axes[r]:
            ax.axis('off')
        metadata.append({
            'case': case_name,
            'study_id': row['study_id'],
            'subject_id': row['subject_id'],
            'image_path': str(row['image_path']),
            'true_pneumonia_label': int(row['pneumonia_label']),
            'predicted_probability': round(prob, 6),
            'checkpoint_epoch': checkpoint.get('epoch'),
        })
    fig.suptitle('ResNet-18 pneumonia diagnosis: validation-set Grad-CAM', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    png = args.outdir / 'gradcam_examples.png'
    fig.savefig(png, dpi=220, bbox_inches='tight')
    plt.close(fig)
    csv_path = args.outdir / 'gradcam_examples.csv'
    with csv_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(metadata[0].keys()))
        writer.writeheader()
        writer.writerows(metadata)
    print('Saved:', png, flush=True)
    print('Saved:', csv_path, flush=True)
    for item in metadata:
        print(f"{item['case']}: study={item['study_id']} label={item['true_pneumonia_label']} p={item['predicted_probability']}", flush=True)


if __name__ == '__main__':
    main()
