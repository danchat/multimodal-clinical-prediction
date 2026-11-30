#!/usr/bin/env python3
"""Freeze five pneumonia models, then run ONE held-out patient-disjoint test evaluation.

Usage:
 python evaluate_five_models_pneumonia.py --mode freeze
 python evaluate_five_models_pneumonia.py --mode evaluate --bootstrap 2000

Freeze mode records hashes without reading test labels or performing inference.
Evaluate mode verifies hashes, runs saved models in inference-only mode, and
writes results once. Do not tune models after seeing test metrics.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision import models
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from xgboost import XGBClassifier

ROOT = Path("/nfs/turbo/si-acastel/mimic-project")
ARTIFACTS = {
    "resnet": "Capstone/results/resnet_pneumonia/best.pt",
    "xgboost": "Capstone/results/xgboost_pneumonia/model.json",
    "xgb_features": "Capstone/results/xgboost_pneumonia/features.json",
    "early": "Capstone/results/early_fusion_pneumonia/best.pt",
    "early_preprocessor": "Capstone/results/early_fusion_pneumonia/ehr_preprocessor.joblib",
    "tri": "Capstone/results/tri_branch_pneumonia/best.pt",
    "tri_preprocessor": "Capstone/results/tri_branch_pneumonia/ehr_preprocessor.joblib",
    "manifest": "Capstone/data/pneumonia_diagnosis_manifest.parquet",
    "ehr_table": "Capstone/data/ehr_pneumonia_top10labs_pre_cxr_24h.parquet",
    "patient_splits": "Capstone/data/patient_splits.parquet",
}
WEIGHTS = {"image": 0.45, "ehr": 0.55}
EXPECTED = {"train": 6832, "val": 1504, "test": 1385}
NAMES = ["EHR-only XGBoost", "Image-only ResNet-18", "Simple late fusion",
         "Early fusion", "Tri-branch neural fusion"]

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def freeze(root, out):
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "experiment_manifest.json"
    if lock.exists():
        raise FileExistsError(f"Freeze file already exists: {lock}; do not overwrite it.")
    files = {}
    for name, relative in ARTIFACTS.items():
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        files[name] = {"path": relative, "sha256": sha256(path)}
    # Read ONLY metadata from checkpoints, no test data.
    res = torch.load(root / ARTIFACTS["resnet"], map_location="cpu", weights_only=True)
    early = torch.load(root / ARTIFACTS["early"], map_location="cpu", weights_only=True)
    tri = torch.load(root / ARTIFACTS["tri"], map_location="cpu", weights_only=True)
    xgb_metrics = json.loads((root / "Capstone/results/xgboost_pneumonia/validation_metrics.json").read_text())
    record = {
        "experiment": "pneumonia_diagnosis_five_architectures",
        "protocol": "Frozen checkpoints; no fitting, tuning, or checkpoint selection on test.",
        "cohort_expected": EXPECTED,
        "selection_metric": "validation_AUROC",
        "test_primary_metric": "AUROC",
        "test_secondary_metric": "average_precision_AUPRC",
        "uncertainty": "paired subject_id cluster bootstrap, percentile 95% CI",
        "late_fusion_weights": WEIGHTS,
        "checkpoint_epochs": {"resnet": int(res["epoch"]),
                              "early": int(early["epoch"]),
                              "tri": int(tri["epoch"])},
        "xgboost_best_iteration_zero_based": int(xgb_metrics["best_iteration_zero_based"]),
        "feature_names": json.loads((root / ARTIFACTS["xgb_features"]).read_text()),
        "files": files,
        "seed": 42,
        "models": NAMES,
    }
    if record["checkpoint_epochs"] != {"resnet":3, "early":4, "tri":4}:
        raise ValueError("Checkpoint epochs differ from the previously reported selections.")
    if record["xgboost_best_iteration_zero_based"] != 20:
        raise ValueError("XGBoost best iteration differs from the previously reported 20.")
    if len(record["feature_names"]) != 43:
        raise ValueError("Expected 43 EHR features.")
    lock.write_text(json.dumps(record, indent=2) + "\n")
    print("FROZEN:", lock, flush=True)
    print("Recorded SHA256 hashes for 10 required files.", flush=True)
    print("Test predictions and labels have NOT been inspected.", flush=True)

def verify(root, record):
    for name, entry in record["files"].items():
        path = root / entry["path"]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Artifact changed after freezing: {name}: {path}")
    if record["late_fusion_weights"] != WEIGHTS:
        raise ValueError("Late fusion weights changed.")
    print("All frozen artifact hashes verified.", flush=True)

def load_cohort(root, features):
    manifest = pd.read_parquet(root / ARTIFACTS["manifest"])
    ehr = pd.read_parquet(root / ARTIFACTS["ehr_table"])
    for label, df in [("manifest", manifest), ("EHR", ehr)]:
        if df.study_id.isna().any() or df.study_id.duplicated().any():
            raise ValueError(f"Invalid or duplicate study_id in {label}")
        if df.groupby("subject_id").split.nunique().max() > 1:
            raise ValueError(f"Patient leakage in {label}")
    if manifest.split.value_counts().to_dict() != EXPECTED:
        raise ValueError(f"Unexpected manifest split sizes: {manifest.split.value_counts().to_dict()}")
    if not set(features).issubset(ehr.columns):
        raise ValueError("Missing expected EHR feature columns")
    frame = manifest.merge(
        ehr[["study_id", "subject_id", "split", "pneumonia_label"] + features],
        on="study_id", how="left", validate="one_to_one",
        suffixes=("", "_ehr"), indicator=True)
    if not frame["_merge"].eq("both").all():
        raise ValueError("Some test images have no EHR row.")
    for col in ["subject_id", "split", "pneumonia_label"]:
        if not frame[col].astype(str).eq(frame[f"{col}_ehr"].astype(str)).all():
            raise ValueError(f"Image/EHR mismatch: {col}")
    frame = frame.loc[frame.split.eq("test")].reset_index(drop=True)
    if len(frame) != EXPECTED["test"] or not frame.pneumonia_label.isin([0,1]).all():
        raise ValueError("Unexpected test cohort or invalid labels")
    if frame.subject_id.isna().any() or frame.subject_id.nunique() < 2:
        raise ValueError("Invalid test subject identifiers")
    if not frame.pneumonia_label.nunique() == 2:
        raise ValueError("Test set requires both classes")
    return frame

def load_encoder(root, device):
    checkpoint = torch.load(root / ARTIFACTS["resnet"], map_location="cpu", weights_only=True)
    net = models.resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, 1)
    net.load_state_dict(checkpoint["state_dict"], strict=True)
    net.to(device).eval()
    return net

def predict_image_and_embedding(frame, net, device, batch_size, workers):
    from train_early_fusion_pneumonia import ImageDataset
    from torch.utils.data import DataLoader
    loader = DataLoader(ImageDataset(frame), batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=device.type=="cuda")
    image_probs, embeddings = [], []
    # Both outputs from exactly the same frozen checkpoint, with the same preprocessing.
    def save_embedding(_module, _inputs, output):
        embeddings.append(torch.flatten(output, 1).detach().cpu().numpy())
    hook = net.avgpool.register_forward_hook(save_embedding)
    try:
        with torch.inference_mode():
            for x in loader:
                logits = net(x.to(device, non_blocking=True)).flatten()
                image_probs.append(torch.sigmoid(logits).cpu().numpy())
    finally:
        hook.remove()
    probabilities = np.concatenate(image_probs)
    image_features = np.concatenate(embeddings).astype(np.float32)
    if image_features.shape != (len(frame), 512):
        raise ValueError(f"Unexpected image feature shape: {image_features.shape}")
    return probabilities, image_features

def predict_xgboost(root, frame, features, best_iteration):
    model = XGBClassifier()
    model.load_model(str(root / ARTIFACTS["xgboost"]))
    x = frame[features].apply(pd.to_numeric, errors="raise").replace([np.inf,-np.inf],np.nan)
    # Explicitly use best_iteration+1 trees; do not use post-early-stopping trees.
    return model.predict_proba(x, iteration_range=(0, best_iteration+1))[:, 1]

def predict_fusion(root, frame, image_features, features, kind, device):
    from train_early_fusion_pneumonia import FusionMLP
    from train_tri_branch_pneumonia import TriBranch
    prefix = "early" if kind == "early" else "tri"
    preprocess = joblib.load(root / ARTIFACTS[f"{prefix}_preprocessor"])
    if list(preprocess["feature_names"]) != list(features):
        raise ValueError(f"{kind}: EHR feature order differs from frozen list.")
    raw = frame[features].apply(pd.to_numeric, errors="raise").replace([np.inf,-np.inf],np.nan)
    ehr_features = preprocess["scaler"].transform(
        preprocess["imputer"].transform(raw)).astype(np.float32)
    x = np.concatenate([image_features, ehr_features], axis=1)
    checkpoint = torch.load(root / ARTIFACTS[prefix], map_location="cpu", weights_only=True)
    if int(checkpoint["ehr_dim"]) != len(features):
        raise ValueError(f"{kind}: EHR dimension mismatch.")
    if list(checkpoint["feature_names"]) != list(features):
        raise ValueError(f"{kind}: checkpoint feature order mismatch.")
    model = (FusionMLP(len(features)) if kind=="early" else TriBranch(len(features)))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    with torch.inference_mode():
        logits = model(torch.from_numpy(x).to(device))
        probabilities = torch.sigmoid(logits).cpu().numpy()
    return probabilities

def metric(y, p):
    return (float(roc_auc_score(y,p)), float(average_precision_score(y,p)))

def bootstrap(frame, probabilities, n, seed):
    # Resample subjects, not studies. Every model uses identical bootstrap draws.
    subject_groups = list(frame.groupby("subject_id", sort=False).indices.values())
    n_subjects = len(subject_groups)
    rng = np.random.default_rng(seed)
    y = frame.pneumonia_label.to_numpy(dtype=int)
    values = np.column_stack([probabilities[name] for name in NAMES])
    auc_samples, ap_samples = [], []
    attempts = 0
    while len(auc_samples) < n and attempts < n * 10:
        attempts += 1
        draw = rng.integers(0, n_subjects, n_subjects)
        idx = np.concatenate([subject_groups[k] for k in draw])
        yy = y[idx]
        if np.unique(yy).size < 2:
            continue
        auc_samples.append([roc_auc_score(yy, values[idx,j]) for j in range(len(NAMES))])
        ap_samples.append([average_precision_score(yy, values[idx,j]) for j in range(len(NAMES))])
    if len(auc_samples) != n:
        raise RuntimeError("Insufficient valid bootstrap draws")
    return np.asarray(auc_samples), np.asarray(ap_samples)

def plot_curves(y, predictions, out):
    fig, axes = plt.subplots(1, 2, figsize=(13,5))
    for name, p in predictions.items():
        fpr,tpr,_ = roc_curve(y,p)
        precision,recall,_ = precision_recall_curve(y,p)
        auc,ap = metric(y,p)
        axes[0].plot(fpr,tpr,label=f"{name} ({auc:.3f})")
        axes[1].plot(recall,precision,label=f"{name} ({ap:.3f})")
    axes[0].plot([0,1],[0,1],"--",color="gray",linewidth=1)
    axes[1].axhline(float(np.mean(y)),linestyle="--",color="gray",linewidth=1)
    axes[0].set(xlabel="False positive rate",ylabel="True positive rate",title="Held-out test ROC")
    axes[1].set(xlabel="Recall",ylabel="Precision",title="Held-out test precision–recall")
    for ax in axes:
        ax.legend(fontsize=8); ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(out/"test_roc_pr_comparison.png",dpi=180)
    plt.close(fig)

def evaluate(root, out, args):
    lock = out/"experiment_manifest.json"
    if not lock.exists():
        raise FileNotFoundError("First run --mode freeze to lock models and settings.")
    # No overwrites, even if a previous test evaluation completed.
    if (out/"test_metrics.json").exists() or (out/"test_predictions.csv").exists():
        raise FileExistsError("Test evaluation already exists. Do not rerun/tune against the test set.")
    record = json.loads(lock.read_text())
    verify(root, record)
    features = record["feature_names"]
    frame = load_cohort(root, features)
    print(f"Test studies: {len(frame)}; patients: {frame.subject_id.nunique()}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Submit GPU Slurm job for image inference.")
    net = load_encoder(root, device)
    image_p, image_z = predict_image_and_embedding(frame, net, device, args.batch_size, args.workers)
    del net
    ehr_p = predict_xgboost(root, frame, features, record["xgboost_best_iteration_zero_based"])
    predictions = {
        "EHR-only XGBoost": ehr_p,
        "Image-only ResNet-18": image_p,
        "Simple late fusion": WEIGHTS["image"]*image_p + WEIGHTS["ehr"]*ehr_p,
        "Early fusion": predict_fusion(root, frame, image_z, features, "early", device),
        "Tri-branch neural fusion": predict_fusion(root, frame, image_z, features, "tri", device)
    }
    for name,p in predictions.items():
        if len(p)!=len(frame) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():
            raise ValueError(f"Invalid probabilities for {name}")
    y = frame.pneumonia_label.to_numpy(dtype=int)
    auc_boot, ap_boot = bootstrap(frame, predictions, args.bootstrap, args.seed)
    results = []
    for j,name in enumerate(NAMES):
        auc,ap = metric(y,predictions[name])
        results.append({
            "model":name,"test_auroc":auc,"test_auprc":ap,
            "auroc_ci_low":float(np.quantile(auc_boot[:,j],.025)),
            "auroc_ci_high":float(np.quantile(auc_boot[:,j],.975)),
            "auprc_ci_low":float(np.quantile(ap_boot[:,j],.025)),
            "auprc_ci_high":float(np.quantile(ap_boot[:,j],.975)),
        })
    baseline = NAMES.index("Image-only ResNet-18")
    differences=[]
    for j,name in enumerate(NAMES):
        if j==baseline: continue
        diff_auc=auc_boot[:,j]-auc_boot[:,baseline]
        diff_ap=ap_boot[:,j]-ap_boot[:,baseline]
        differences.append({
            "model":name,"reference":"Image-only ResNet-18",
            "delta_auroc":results[j]["test_auroc"]-results[baseline]["test_auroc"],
            "delta_auroc_ci_low":float(np.quantile(diff_auc,.025)),
            "delta_auroc_ci_high":float(np.quantile(diff_auc,.975)),
            "delta_auprc":results[j]["test_auprc"]-results[baseline]["test_auprc"],
            "delta_auprc_ci_low":float(np.quantile(diff_ap,.025)),
            "delta_auprc_ci_high":float(np.quantile(diff_ap,.975)),
        })
    # Save after all inference and validation succeed.
    output = frame[["subject_id","hadm_id","study_id","split","pneumonia_label"]].copy()
    for name,p in predictions.items():
        output[{"EHR-only XGBoost":"xgboost","Image-only ResNet-18":"resnet",
                "Simple late fusion":"late_fusion","Early fusion":"early_fusion",
                "Tri-branch neural fusion":"tri_branch"}[name]] = p
    output.to_csv(out/"test_predictions.csv",index=False)
    pd.DataFrame(results).to_csv(out/"test_model_comparison.csv",index=False)
    pd.DataFrame(differences).to_csv(out/"test_paired_differences.csv",index=False)
    report = {"cohort":{"n_studies":len(frame),"n_patients":int(frame.subject_id.nunique()),
                        "positives":int(y.sum()),"prevalence":float(y.mean())},
              "bootstrap":{"method":"paired patient-cluster percentile","replicates":args.bootstrap,"seed":args.seed},
              "models":results,"vs_image_only":differences,
              "warning":"Descriptive test evaluation only. No model tuning based on these results."}
    (out/"test_metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    plot_curves(y,predictions,out)
    print(pd.DataFrame(results).to_string(index=False,float_format=lambda x:f"{x:.6f}"),flush=True)
    print("Saved final held-out test results to:",out,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--mode",choices=["freeze","evaluate"],required=True)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    out=args.root/"Capstone/results/five_model_pneumonia_test"
    if args.mode=="freeze": freeze(args.root,out)
    else: evaluate(args.root,out,args)
if __name__=="__main__":
    main()
