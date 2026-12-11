#!/usr/bin/env python3
"""Plot aggregate fairness results.

Example Usage Pneumonia and Mortality All 5 Models:
python plot_fairness_evaluation.py --pneumonia-dir fairness/pneumonia --mortality-dir fairness/mortality --out-dir fairness/figures

Requires pandas, numpy, matplotlib. Input directories contain outputs from
evaluate_fairness.py. Only aggregate data are used.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

MODELS = {"image_only": "Image-only", "ehr_only": "EHR-only",
          "early_fusion": "Early fusion", "late_fusion": "Late fusion",
          "tri_branch": "TNF"}
GROUPS = ["White", "Black", "Asian", "Hispanic/Latino"]
COLORS = {"White": "#626D7D", "Black": "#0072B2", "Asian": "#009E73",
          "Hispanic/Latino": "#D55E00"}
OUTCOMES = {"pneumonia": "Pneumonia", "mortality_48h": "48-hour mortality"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#273444", "text.color": "#273444",
                     "axes.titleweight": "bold", "pdf.fonttype": 42,
                     "svg.fonttype": "none", "figure.facecolor": "white"})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_results(directory, outcome):
    meta = json.loads((directory / "fairness_metadata.json").read_text(encoding="utf-8-sig"))
    require(meta["outcome"] == outcome and meta["cohort"] == "pooled_oof"
            and meta["unit"] == "study", f"{directory}: wrong outcome/cohort/unit")
    metrics = pd.read_csv(directory / "subgroup_metrics.csv")
    gaps = pd.read_csv(directory / "fairness_disparities.csv")
    for frame in (metrics, gaps):
        required = {"outcome","model","cohort","race_group","eligible","metric",
                    "estimate","ci_lower","ci_upper"}
        require(required.issubset(frame), f"{directory}: missing columns {required-set(frame)}")
        require(frame.outcome.eq(outcome).all() and frame.cohort.eq("oof").all(),
                f"{directory}: inconsistent outcome or cohort")
        require(not frame.duplicated(["model","race_group","metric"]).any(),
                f"{directory}: duplicate metric rows")
        for col in ("estimate","ci_lower","ci_upper"):
            frame[col] = pd.to_numeric(frame[col], errors="raise")
            require(not np.isinf(frame[col]).any(), f"{directory}: infinite {col}")
        require(not (frame.ci_lower > frame.ci_upper).any(), f"{directory}: reversed CI")
        frame["eligible"] = frame.eligible.astype(str).str.lower().map({"true":True,"false":False,"1":True,"0":False})
        require(frame.eligible.notna().all(), f"{directory}: invalid eligibility")
    require(gaps.reference_group.eq(meta["reference"]).all(), "Reference mismatch")
    return metrics, gaps, meta


def threshold_note(meta):
    values = {float(v) for model in meta["thresholds"].values() for v in model.values()}
    if len(values) == 1:
        return f"Fixed cutoff {next(iter(values)):g}"
    return "Model/fold-specific cutoffs (see evaluation metadata)"


def color(group):
    return COLORS.get(group, "#9467BD")


def save(fig, stem, args):
    for fmt in args.formats:
        path = args.out_dir / f"{stem}.{fmt}"
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight", facecolor="white")
        print(path)
    plt.close(fig)


def forest(results, args, disparity=False):
    definitions = [("equal_opportunity_difference","Sensitivity difference"),
                   ("fpr_difference","False positive rate difference")] if disparity else [
                       ("auroc","AUROC"),("auprc","AUPRC (average precision)")]
    ref = results[0][3]["reference"]
    groups = [g for g in args.groups if not disparity or g != ref]
    offsets = np.linspace(-.29,.29,len(groups)) if len(groups)>1 else [0]
    scale = 100 if disparity else 1
    fig, axes = plt.subplots(len(results), 2, figsize=(12, 4.35*len(results)+1),
                             squeeze=False, sharey=True)
    # Shared scales across outcomes for each metric. Disparity panels all use
    # the same symmetric scale to make the zero reference directly comparable.
    limits = []
    for metric, _ in definitions:
        vals = []
        for _, s, d, _ in results:
            x = (d if disparity else s)
            x = x[x.metric.eq(metric)&x.model.isin(args.models)&x.race_group.isin(groups)&x.eligible]
            vals.extend(x[["estimate","ci_lower","ci_upper"]].to_numpy().ravel()*scale)
        vals = np.asarray(vals); vals = vals[np.isfinite(vals)]
        require(len(vals)>0,f"No eligible data for {metric}")
        if disparity:
            bound = max(5, np.ceil(np.max(np.abs(vals))/5)*5)
            limits.append((-bound,bound))
        else:
            limits.append((max(0, np.min(vals)-.025), min(1,np.max(vals)+.025)))
    if disparity:
        bound = max(l[1] for l in limits)
        limits = [(-bound,bound)]*2
    for r,(outcome,s,d,meta) in enumerate(results):
        frame = d if disparity else s
        for c,(metric,title) in enumerate(definitions):
            ax = axes[r,c]
            ax.set_title(f"{OUTCOMES[outcome]} | {title}", loc="left", pad=12)
            ax.set_xlim(*limits[c])
            ax.set_ylim(len(args.models)-.55,-.55)
            ax.set_yticks(range(len(args.models)),[MODELS[m] for m in args.models])
            ax.tick_params(axis="y",length=0)
            ax.grid(axis="x",color="#E0E5EA",lw=.7)
            ax.set_axisbelow(True)
            for i in range(len(args.models)):
                if i%2==0: ax.axhspan(i-.48,i+.48,color="#F3F5F7",zorder=0)
            if disparity:
                ax.axvline(0,color="#45515E",ls="--",lw=1)
            for i,model in enumerate(args.models):
                for offset,group in zip(offsets,groups):
                    row = frame[(frame.model==model)&(frame.race_group==group)&(frame.metric==metric)]
                    y = i+offset
                    if row.empty or not row.iloc[0].eligible or not np.isfinite(row.iloc[0].estimate):
                        ax.text(.015,y,"NA",transform=ax.get_yaxis_transform(),fontsize=7,color=color(group),va="center")
                        continue
                    row=row.iloc[0]; v=row.estimate*scale; lo=row.ci_lower*scale; hi=row.ci_upper*scale
                    valid=np.isfinite([lo,hi]).all()
                    if valid:
                        ax.hlines(y,lo,hi,color=color(group),lw=1.6,zorder=3)
                        ax.vlines([lo,hi],y-.034,y+.034,color=color(group),lw=1.25,zorder=3)
                    ax.scatter(v,y,s=31,facecolor=color(group) if valid else "white",
                               edgecolor=color(group),zorder=4)
            ax.xaxis.set_major_locator(MaxNLocator(6))
            ax.set_xlabel("Difference (percentage points)" if disparity else "Metric estimate")
    handles=[Line2D([0],[0],marker="o",color=color(g),label=g,markersize=6) for g in groups]
    fig.suptitle("Racial and ethnic disparities in classification errors" if disparity else
                 "Discrimination performance across racial and ethnic groups",
                 fontsize=17,fontweight="bold",y=.98)
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.935),ncol=len(groups),frameon=False)
    note="Study-level pooled five-fold OOF | 95% patient-clustered bootstrap CIs (unadjusted). Hollow marker: unavailable CI; NA: unavailable estimate."
    if disparity:
        notes="; ".join(f"{OUTCOMES[o]}: {threshold_note(m)}" for o,_,_,m in results)
        note+=f"\nSigned differences = subgroup minus {ref}. {notes}."
    fig.text(.5,.025,note,ha="center",va="bottom",fontsize=8.5,color="#465465")
    fig.subplots_adjust(left=.15,right=.98,top=.86,bottom=.12,hspace=.55,wspace=.15)
    save(fig,"classification_disparities_forest" if disparity else "subgroup_discrimination_forest",args)


def heatmap(results,args):
    ref=results[0][3]["reference"]
    groups=[g for g in args.groups if g!=ref]
    arrays=[]
    for _,_,d,_ in results:
        x=d[d.metric.eq("equalized_odds_difference")&d.eligible]
        table=x.pivot(index="model",columns="race_group",values="estimate").reindex(index=args.models,columns=groups)
        arr=table.to_numpy()*100
        require(not (arr[np.isfinite(arr)]<0).any(),"Negative equalized odds gap")
        arrays.append(arr)
    finite=np.concatenate([x[np.isfinite(x)] for x in arrays])
    require(len(finite)>0,"No eligible equalized odds values")
    vmax=max(5,np.ceil(finite.max()/5)*5)
    fig, axes=plt.subplots(1,len(results),figsize=(5.5*len(results)+1.6,5.7),squeeze=False)
    cmap=plt.get_cmap("YlOrBr").copy(); cmap.set_bad("#E6E8EB")
    for ax,arr,(outcome,_,_,meta) in zip(axes[0],arrays,results):
        im=ax.imshow(np.ma.masked_invalid(arr),vmin=0,vmax=vmax,cmap=cmap,aspect="auto")
        ax.set_title(OUTCOMES[outcome],pad=12)
        ax.set_xticks(range(len(groups)),[g.replace("Hispanic/","Hispanic/\n") for g in groups])
        ax.set_yticks(range(len(args.models)),[MODELS[m] for m in args.models])
        ax.tick_params(length=0)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                v=arr[i,j]
                ax.text(j,i,f"{v:.2f}" if np.isfinite(v) else "NA",ha="center",va="center",
                        color="white" if np.isfinite(v) and v/vmax>.68 else "#273444",fontweight="medium")
        ax.set_xticks(np.arange(-.5,len(groups),1),minor=True)
        ax.set_yticks(np.arange(-.5,len(args.models),1),minor=True)
        ax.grid(which="minor",color="white",lw=1.5)
        ax.tick_params(which="minor",bottom=False,left=False)
        for spine in ax.spines.values(): spine.set_visible(False)
    fig.subplots_adjust(left=.12,right=.88,top=.80,bottom=.21,wspace=.40)
    cax=fig.add_axes([.91,.24,.018,.53])
    fig.colorbar(im,cax=cax,label="Maximum absolute gap (pp)")
    fig.suptitle("Equalized odds difference across outcomes",fontsize=17,fontweight="bold",y=.98)
    notes="; ".join(f"{OUTCOMES[o]}: {threshold_note(m)}" for o,_,_,m in results)
    fig.text(.5,.055,f"Reference: {ref} | {notes}.\nLower values indicate closer error-rate parity, not necessarily better clinical performance.\nDescriptive point estimates only; NA = unavailable. No direct between-model inference.",
             ha="center",fontsize=9,color="#465465")
    save(fig,"equalized_odds_heatmap",args)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--pneumonia-dir",type=Path)
    p.add_argument("--mortality-dir",type=Path)
    p.add_argument("--out-dir",required=True,type=Path)
    p.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS))
    p.add_argument("--groups",nargs="+",default=GROUPS)
    p.add_argument("--formats",nargs="+",choices=["png","pdf","svg"],default=["png","pdf"])
    p.add_argument("--dpi",type=int,default=300)
    p.add_argument("--overwrite",action="store_true")
    args=p.parse_args()
    require(args.dpi>0,"DPI must be positive")
    args.models=list(dict.fromkeys(args.models)); args.groups=list(dict.fromkeys(args.groups))
    args.formats=list(dict.fromkeys(args.formats))
    results=[]
    for outcome,directory in [("pneumonia",args.pneumonia_dir),("mortality_48h",args.mortality_dir)]:
        if directory: results.append((outcome,*load_results(directory,outcome)))
    require(results,"Provide --pneumonia-dir and/or --mortality-dir")
    ref=results[0][3]["reference"]
    require(ref in args.groups and len(args.groups)>=2,"Include the reference and at least one comparison group")
    for _,_,_,m in results:
        require(m["reference"]==ref,"Outcomes use different reference groups")
        require(set(args.models)<=set(m["models"]),"Requested models not present in metadata; use --models")
        require(set(args.groups)<=set(m["primary_groups"]),"Requested groups not present in metadata")
    stems=["subgroup_discrimination_forest","classification_disparities_forest","equalized_odds_heatmap"]
    require(args.overwrite or not any((args.out_dir/f"{stem}.{fmt}").exists() for stem in stems for fmt in args.formats),
            "Output already exists. Use --overwrite or another directory.")
    args.out_dir.mkdir(parents=True,exist_ok=True)
    forest(results,args)
    forest(results,args,disparity=True)
    heatmap(results,args)


if __name__=="__main__":
    main()
