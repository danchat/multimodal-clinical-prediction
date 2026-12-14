#!/usr/bin/env python3
"""Create publication-ready and interactive figures from held-out test predictions.

Reads evaluate_on_test_set.py outputs; never fits models, chooses a winning model,
changes a threshold, or recomputes test-set confidence intervals. Specify a
model selected on DEVELOPMENT data to produce threshold-dependent figures.

Examples:
    python plot_model_evaluation.py \
        --evaluation-dir outputs/test_evaluation \
        --output-dir outputs/figures \
        --backend both \
        --dpi 300

Figures for Mortality:
    python plot_model_evaluation.py \
        --evaluation-dir outputs/test_evaluation/mortality_48h \
        --output-dir outputs/figures_mortality \
        --backend both \
        --dpi 300 \
        --selected-model-mortality_48h tri_branch
"""
from __future__ import annotations
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)

MODELS = ('resnet50', 'xgboost', 'late_fusion', 'early_fusion', 'tri_branch')
LABELS = {'resnet50':'ResNet50', 'xgboost':'XGBoost', 'late_fusion':'Late fusion',
          'early_fusion':'Early fusion', 'tri_branch':'TNF tri-branch'}
BRANCHES = {'tnf_image_branch':'Image', 'tnf_ehr_branch':'EHR',
            'tnf_joint_branch':'Joint', 'tri_branch':'Combined TNF'}
OUTCOMES = ('pneumonia', 'pneumothorax', 'mortality_48h')
OUTCOME_LABELS = dict(pneumonia='Pneumonia', pneumothorax='Pneumothorax', mortality_48h='48-hour mortality')
COLORS = dict(zip(MODELS, ('#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd')))


def load_outcome(root: Path, outcome: str):
    directory = root / outcome
    direct = False
    if not (directory / 'test_study_predictions.csv').exists():
        if (root / 'test_study_predictions.csv').exists():
            directory = root
            direct = True
        else:
            return None
    predictions = pd.read_csv(directory / 'test_study_predictions.csv')
    metrics = pd.read_csv(directory / 'test_metrics_report.csv')
    full = pd.read_csv(directory / 'test_metrics_full.csv')
    metadata = json.loads((directory / 'evaluation_metadata.json').read_text())
    if direct and metadata['outcome'] != outcome:
        if metadata['outcome'] not in OUTCOMES:
            raise ValueError(f'Unsupported outcome: {metadata["outcome"]}')
        return None
    if metadata['outcome'] != outcome:
        raise ValueError(f'{directory}: expected {outcome}, found {metadata["outcome"]}')
    if len(predictions) == 0 or predictions.duplicated(['subject_id','study_id']).any():
        raise ValueError(f'{outcome}: empty or duplicated study predictions')
    if predictions[['subject_id','study_id','y_true']].isna().any().any():
        raise ValueError(f'{outcome}: missing study identifiers or labels')
    y = predictions.y_true.to_numpy()
    if not np.isin(y, [0,1]).all() or np.unique(y).size != 2:
        raise ValueError(f'{outcome}: expected both binary classes')
    available = [m for m in MODELS if m in set(metrics.model)]
    if not available or set(metrics.model) != set(available) or set(full.model) != set(available):
        raise ValueError(f'{outcome}: inconsistent or unsupported model metric rows')
    if 'models' in metadata and set(metadata['models']) != set(available):
        raise ValueError(f'{outcome}: metadata model mismatch')
    if set(predictions.columns).intersection(MODELS) != set(available):
        raise ValueError(f'{outcome}: prediction/metric model mismatch')
    for name in available + (list(BRANCHES) if 'tri_branch' in available else []):
        if name not in predictions.columns:
            raise ValueError(f'{outcome}: missing prediction column {name}')
        p = predictions[name].to_numpy(dtype=float)
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError(f'{outcome}: invalid probabilities in {name}')
    if metrics.model.duplicated().any() or full.model.duplicated().any():
        raise ValueError(f'{outcome}: duplicate metric rows')
    if not metrics.outcome.eq(outcome).all() or not full.outcome.eq(outcome).all():
        raise ValueError(f'{outcome}: metrics outcome mismatch')
    if not full.n_studies.eq(len(predictions)).all() or not metrics.n_studies.eq(len(predictions)).all():
        raise ValueError(f'{outcome}: metrics and predictions cohort size mismatch')
    for _, row in metrics.iterrows():
        p = predictions[row.model].to_numpy(dtype=float)
        if abs(roc_auc_score(y,p) - row.auroc) > 1e-6 or abs(average_precision_score(y,p) - row.auprc) > 1e-6:
            raise ValueError(f'{outcome}: metrics do not match predictions for {row.model}')
    return {'predictions':predictions, 'metrics':metrics, 'full':full, 'metadata':metadata, 'available_models':available}


def ci_text(row, key):
    value = row[key]
    lo, hi = row[f'{key}_ci_low'], row[f'{key}_ci_high']
    return f'{value:.3f} ({lo:.3f}–{hi:.3f})' if pd.notna(lo) and pd.notna(hi) else f'{value:.3f} (CI unavailable)'


def make_tables(data, output:Path, plt, dpi):
    output.mkdir(parents=True, exist_ok=True)
    long = []
    for outcome, item in data.items():
        for _, row in item['metrics'].iterrows():
            long.append({'outcome':outcome,'model':row.model,'model_label':LABELS[row.model],
                         'auroc':row.auroc,'auprc':row.auprc,
                         'auroc_95ci':ci_text(row,'auroc'),'auprc_95ci':ci_text(row,'auprc')})
    pd.DataFrame(long).to_csv(output/'model_comparison_long.csv', index=False)
    ordered = [m for m in MODELS if any(m in item['available_models'] for item in data.values())]
    table = pd.DataFrame({'Model':[LABELS[m] for m in ordered]})
    for outcome in OUTCOMES:
        if outcome not in data: continue
        frame = data[outcome]['metrics'].set_index('model')
        for key in ('auroc','auprc'):
            table[f'{OUTCOME_LABELS[outcome]} {key.upper()} (95% CI)'] = [ci_text(frame.loc[m],key) if m in frame.index else '—' for m in ordered]
    table.to_csv(output/'model_comparison.csv', index=False)
    def render_table(df, filename, title):
        width = max(9.0, 2.75 * (len(df.columns)-1) + 2.1)
        fig, ax = plt.subplots(figsize=(width, 1.5 + 0.57*len(df)))
        ax.axis('off')
        cells = ax.table(cellText=df.values, colLabels=list(df.columns), cellLoc='center', loc='center')
        cells.auto_set_font_size(False)
        cells.set_fontsize(9 if len(df.columns)>3 else 10)
        cells.scale(1, 1.75)
        for (r,c), cell in cells.get_celld().items():
            cell.set_edgecolor('#D8DEE6')
            if r == 0:
                cell.set_facecolor('#E9EEF5')
                cell.set_text_props(weight='bold')
            elif r%2 == 0:
                cell.set_facecolor('#F7F9FC')
            if c == 0: cell.set_text_props(ha='left', weight='bold' if r>0 else 'bold')
        ax.set_title(title, pad=16, fontsize=13, weight='bold')
        fig.tight_layout()
        for ext in ('png','pdf'): fig.savefig(output/f'{filename}.{ext}', dpi=dpi, bbox_inches='tight')
        plt.close(fig)
    render_table(table,'model_comparison','Held-out test performance (95% patient-bootstrap CI)')
    for outcome, item in data.items():
        m = item['metrics'].set_index('model')
        available = item['available_models']
        df = pd.DataFrame({'Model':[LABELS[x] for x in available],
                           'AUROC (95% CI)':[ci_text(m.loc[x],'auroc') for x in available],
                           'AUPRC (95% CI)':[ci_text(m.loc[x],'auprc') for x in available]})
        df.to_csv(output/f'{outcome}_comparison.csv', index=False)
        render_table(df,f'{outcome}_comparison',f'{OUTCOME_LABELS[outcome]} — held-out test performance')


def save_static(fig, directory, stem, plt, dpi):
    fig.tight_layout()
    for ext in ('png','pdf'):
        fig.savefig(directory/f'{stem}.{ext}', dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def save_interactive(fig, directory, stem):
    fig.write_html(str(directory/f'{stem}.html'), include_plotlyjs=True, full_html=True)


def curve_plots(item, directory, plt, px, go, backend, dpi, outcome):
    y = item['predictions'].y_true.to_numpy(dtype=int)
    for kind in ('roc_curve','precision_recall'):
        if backend in ('matplotlib','both'):
            fig, ax = plt.subplots(figsize=(7.5,5.6))
        if backend in ('plotly','both'):
            pfig = go.Figure()
        for name in item['available_models']:
            p = item['predictions'][name].to_numpy()
            if kind == 'roc_curve':
                x, yy, _ = roc_curve(y,p)
                label = f'{LABELS[name]} (AUROC {roc_auc_score(y,p):.3f})'
            else:
                yy, x, _ = precision_recall_curve(y,p)
                label = f'{LABELS[name]} (AUPRC {average_precision_score(y,p):.3f})'
            if backend in ('matplotlib','both'): ax.plot(x,yy,label=label,linewidth=1.8,color=COLORS[name])
            if backend in ('plotly','both'): pfig.add_trace(go.Scatter(x=x,y=yy,name=label,mode='lines',line=dict(color=COLORS[name])))
        if kind == 'roc_curve':
            base_x,base_y = [0,1],[0,1]
            xlab,ylab = 'False positive rate','True positive rate (sensitivity)'
            baseline = 'Chance'
        else:
            base_x,base_y = [0,1],[y.mean()]*2
            xlab,ylab = 'Recall','Precision'
            baseline = f'Prevalence ({y.mean():.3f})'
        if backend in ('matplotlib','both'):
            ax.plot(base_x,base_y,ls='--',color='gray',label=baseline)
            ax.set(xlim=(0,1),ylim=(0,1),xlabel=xlab,ylabel=ylab,
                   title=f'{OUTCOME_LABELS[outcome]} — {"ROC" if kind=="roc_curve" else "precision–recall"} curves')
            ax.legend(fontsize=8,loc='best'); ax.grid(alpha=.2)
            save_static(fig,directory,kind,plt,dpi)
        if backend in ('plotly','both'):
            pfig.add_trace(go.Scatter(x=base_x,y=base_y,name=baseline,mode='lines',line=dict(dash='dash',color='gray')))
            pfig.update_layout(title=f'{OUTCOME_LABELS[outcome]} — {kind.replace("_"," ").title()}',
                               xaxis_title=xlab,yaxis_title=ylab,template='plotly_white',
                               xaxis_range=[0,1],yaxis_range=[0,1])
            save_interactive(pfig,directory,kind)


def calibration_plot(item, directory, selected, plt, go, backend, dpi, outcome, bins):
    y = item['predictions'].y_true.to_numpy(dtype=int)
    names = item['available_models']
    if backend in ('matplotlib','both'): fig,ax = plt.subplots(figsize=(7,5.5))
    if backend in ('plotly','both'): pfig = go.Figure()
    for name in names:
        obs,pred = calibration_curve(y,item['predictions'][name].to_numpy(),n_bins=bins,strategy='quantile')
        if backend in ('matplotlib','both'): ax.plot(pred,obs,marker='o',label=LABELS[name],color=COLORS[name])
        if backend in ('plotly','both'): pfig.add_trace(go.Scatter(x=pred,y=obs,name=LABELS[name],mode='lines+markers',line=dict(color=COLORS[name])))
    if backend in ('matplotlib','both'):
        ax.plot([0,1],[0,1],'--',color='gray',label='Perfect calibration')
        ax.set(xlabel='Mean predicted probability',ylabel='Observed positive fraction',xlim=(0,1),ylim=(0,1),
               title=f'{OUTCOME_LABELS[outcome]} — calibration')
        ax.legend(); ax.grid(alpha=.2); save_static(fig,directory,'calibration',plt,dpi)
    if backend in ('plotly','both'):
        pfig.add_trace(go.Scatter(x=[0,1],y=[0,1],name='Perfect calibration',mode='lines',line=dict(dash='dash',color='gray')))
        pfig.update_layout(title=f'{OUTCOME_LABELS[outcome]} — calibration',xaxis_title='Mean predicted probability',
                           yaxis_title='Observed positive fraction',template='plotly_white',
                           xaxis_range=[0,1],yaxis_range=[0,1])
        save_interactive(pfig,directory,'calibration')


def threshold_plots(item, directory, selected, plt, go, backend, dpi, outcome):
    y = item['predictions'].y_true.to_numpy(dtype=int)
    p = item['predictions'][selected].to_numpy(dtype=float)
    threshold = float(item['metadata']['threshold'])
    # Descriptive test-set threshold sweep, never optimize or select thresholds here.
    grid = np.linspace(0,1,201)
    sensitivity,specificity = [],[]
    for t in grid:
        tn,fp,fn,tp = confusion_matrix(y,p>=t,labels=[0,1]).ravel()
        sensitivity.append(tp/(tp+fn)); specificity.append(tn/(tn+fp))
    if backend in ('matplotlib','both'):
        fig,ax=plt.subplots(figsize=(7.5,5.3))
        ax.plot(grid,sensitivity,label='Sensitivity'); ax.plot(grid,specificity,label='Specificity')
        ax.axvline(threshold,color='gray',ls='--',label=f'Prespecified threshold = {threshold:.2f}')
        ax.set(xlabel='Classification threshold',ylabel='Rate',xlim=(0,1),ylim=(0,1),
               title=f'{OUTCOME_LABELS[outcome]} — {LABELS[selected]} threshold analysis')
        ax.legend(); ax.grid(alpha=.2); save_static(fig,directory,'sensitivity_specificity',plt,dpi)
    if backend in ('plotly','both'):
        pfig=go.Figure()
        pfig.add_trace(go.Scatter(x=grid,y=sensitivity,name='Sensitivity',mode='lines'))
        pfig.add_trace(go.Scatter(x=grid,y=specificity,name='Specificity',mode='lines'))
        pfig.add_vline(x=threshold,line_dash='dash',annotation_text=f'Fixed {threshold:.2f}')
        pfig.update_layout(title=f'{OUTCOME_LABELS[outcome]} — {LABELS[selected]} threshold analysis',
                           xaxis_title='Classification threshold',yaxis_title='Rate',template='plotly_white',
                           yaxis_range=[0,1])
        save_interactive(pfig,directory,'sensitivity_specificity')
    matrix = confusion_matrix(y,p>=threshold,labels=[0,1])
    if backend in ('matplotlib','both'):
        fig,ax=plt.subplots(figsize=(5.8,4.8))
        image=ax.imshow(matrix,cmap='Blues')
        for i in range(2):
            for j in range(2):
                ax.text(j,i,str(matrix[i,j]),ha='center',va='center',
                        color='white' if matrix[i,j] > matrix.max()/2 else 'black',fontsize=14)
        ax.set_xticks([0,1],['Negative','Positive']); ax.set_yticks([0,1],['Negative','Positive'])
        ax.set(xlabel='Predicted label',ylabel='True label',
               title=f'{OUTCOME_LABELS[outcome]} — {LABELS[selected]} (threshold {threshold:.2f})')
        fig.colorbar(image,ax=ax,label='Studies')
        save_static(fig,directory,'confusion_matrix',plt,dpi)
    if backend in ('plotly','both'):
        pfig=go.Figure(go.Heatmap(z=matrix,x=['Negative','Positive'],y=['Negative','Positive'],
                                 colorscale='Blues',text=matrix,texttemplate='%{text}',showscale=True))
        pfig.update_layout(title=f'{OUTCOME_LABELS[outcome]} — {LABELS[selected]} confusion matrix',
                           xaxis_title='Predicted label',yaxis_title='True label',template='plotly_white')
        pfig.update_yaxes(autorange='reversed')
        save_interactive(pfig,directory,'confusion_matrix')


def tnf_plots(item, directory, plt, go, backend, dpi, outcome):
    y=item['predictions'].y_true.to_numpy(dtype=int)
    pred=item['predictions']
    branches=list(BRANCHES)
    performance=[]
    for key in branches:
        performance.append({'variant':BRANCHES[key],'auroc':roc_auc_score(y,pred[key]),
                            'auprc':average_precision_score(y,pred[key])})
    pd.DataFrame(performance).to_csv(directory/'tnf_branch_metrics.csv',index=False)
    # Branch ablation removes only one probability from the ensemble, not its modality from the joint branch.
    pI,pE,pJ=(pred[k].to_numpy(dtype=float) for k in ('tnf_image_branch','tnf_ehr_branch','tnf_joint_branch'))
    full=pred['tri_branch'].to_numpy(dtype=float)
    ablations={'Full TNF':full,'Without image':(pE+pJ)/2,
               'Without EHR':(pI+pJ)/2,'Without joint':(pI+pE)/2}
    base_roc=roc_auc_score(y,full); base_pr=average_precision_score(y,full)
    ablation_rows=[]
    for name,p in ablations.items():
        auroc=roc_auc_score(y,p); auprc=average_precision_score(y,p)
        ablation_rows.append({'variant':name,'auroc':auroc,'auprc':auprc,
                              'delta_auroc_vs_full':auroc-base_roc,
                              'delta_auprc_vs_full':auprc-base_pr})
    pd.DataFrame(ablation_rows).to_csv(directory/'tnf_ablation_metrics.csv',index=False)
    # Validate saved combined output against equal branch averaging (allow float precision).
    if not np.allclose(full,(pI+pE+pJ)/3,atol=1e-5,rtol=1e-5):
        raise ValueError(f'{outcome}: combined TNF predictions are not equal branch-probability averages')
    for stem,rows in [('tnf_branch_performance',performance),('tnf_branch_ablation',ablation_rows)]:
        labels=[r['variant'] for r in rows]
        x=np.arange(len(labels)); width=.36
        a=[r['auroc'] for r in rows]; b=[r['auprc'] for r in rows]
        if backend in ('matplotlib','both'):
            fig,ax=plt.subplots(figsize=(8,5.4))
            ax.bar(x-width/2,a,width,label='AUROC'); ax.bar(x+width/2,b,width,label='AUPRC')
            ax.set_xticks(x,labels); ax.set_ylim(0,1); ax.set_ylabel('Score')
            ax.set_title(f'{OUTCOME_LABELS[outcome]} — {stem.replace("_"," ").title()}')
            ax.legend(); ax.grid(axis='y',alpha=.2)
            save_static(fig,directory,stem,plt,dpi)
        if backend in ('plotly','both'):
            pfig=go.Figure()
            pfig.add_trace(go.Bar(x=labels,y=a,name='AUROC'))
            pfig.add_trace(go.Bar(x=labels,y=b,name='AUPRC'))
            pfig.update_layout(title=f'{OUTCOME_LABELS[outcome]} — {stem.replace("_"," ").title()}',
                               barmode='group',yaxis_title='Score',yaxis_range=[0,1],template='plotly_white')
            save_interactive(pfig,directory,stem)
    # A more direct visualization of removal effects, with positive delta = removal improves score.
    if backend in ('matplotlib','both'):
        fig,ax=plt.subplots(figsize=(8,4.5))
        rows=ablation_rows[1:]; x=np.arange(3)
        ax.bar(x-.18,[r['delta_auroc_vs_full'] for r in rows],.36,label='Δ AUROC')
        ax.bar(x+.18,[r['delta_auprc_vs_full'] for r in rows],.36,label='Δ AUPRC')
        ax.axhline(0,color='gray',linewidth=1)
        ax.set_xticks(x,[r['variant'] for r in rows]); ax.set_ylabel('Ablated − full TNF')
        ax.set_title(f'{OUTCOME_LABELS[outcome]} — effect of omitting each TNF branch')
        ax.legend(); ax.grid(axis='y',alpha=.2)
        save_static(fig,directory,'tnf_ablation_delta',plt,dpi)
    if backend in ('plotly','both'):
        pfig=go.Figure()
        rows=ablation_rows[1:]
        for key,label in [('delta_auroc_vs_full','Δ AUROC'),('delta_auprc_vs_full','Δ AUPRC')]:
            pfig.add_trace(go.Bar(x=[r['variant'] for r in rows],y=[r[key] for r in rows],name=label))
        pfig.update_layout(title=f'{OUTCOME_LABELS[outcome]} — effect of omitting each TNF branch',
                           barmode='group',yaxis_title='Ablated − full TNF',template='plotly_white')
        save_interactive(pfig,directory,'tnf_ablation_delta')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-dir',type=Path)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--backend',choices=('matplotlib','plotly','both'),default='both')
    parser.add_argument('--dpi',type=int,default=300,
                       help='Stands for dots per inch. Controls resolution of figures saved by Matplotlib.')
    parser.add_argument('--calibration-bins',type=int,default=10)
    parser.add_argument('--selected-model-pneumonia',choices=MODELS,default=None,
                        help='Model selected using development data; enables threshold figures for pneumonia')
    parser.add_argument('--selected-model-pneumothorax',choices=MODELS,default=None,
                        help='Model selected using development data; enables threshold figures for pneumothorax')
    parser.add_argument('--selected-model-mortality_48h', '--selected-model-mortality-48h', choices=MODELS, default=None,
                        help='Model selected using development data; enables threshold figures for mortality')
    args=parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    args.evaluation_dir = args.evaluation_dir or repo / 'outputs/v2/test_evaluation'
    args.output_dir = args.output_dir or repo / 'outputs/v2/figures'
    if args.dpi<50 or args.calibration_bins<2: parser.error('dpi must be >=50 and calibration-bins >=2')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    go=None
    if args.backend in ('plotly','both'):
        try:
            import plotly.graph_objects as go
        except ImportError:
            parser.error('Plotly is required for --backend plotly/both; install with pip install plotly')
    data={}
    for outcome in OUTCOMES:
        item=load_outcome(args.evaluation_dir,outcome)
        if item is not None: data[outcome]=item
    if not data: parser.error('No outcome evaluation files found; expected outcome subdirectories or a single evaluation directory')
    for outcome in OUTCOMES:
        selected = getattr(args, f'selected_model_{outcome}')
        if selected and (outcome not in data or selected not in data[outcome]['available_models']):
            parser.error(f'{outcome}: selected model {selected} has no evaluation results')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    make_tables(data,args.output_dir/'tables',plt,args.dpi)
    manifest={'source_directory':str(args.evaluation_dir),'backend':args.backend,
              'threshold_policy':'Use fixed threshold in evaluation_metadata.json; never select on test labels',
              'selected_models':{},'outcomes':list(data),
              'available_models':{o:item['available_models'] for o,item in data.items()},
              'tnf_ablation_note':'Post-hoc prediction-only ablation; not retrained; joint branch retains both modalities'}
    for outcome,item in data.items():
        directory=args.output_dir/outcome
        directory.mkdir(parents=True,exist_ok=True)
        selected=getattr(args,f'selected_model_{outcome}')
        manifest['selected_models'][outcome]=selected
        curve_plots(item,directory,plt,None,go,args.backend,args.dpi,outcome)
        calibration_plot(item,directory,selected,plt,go,args.backend,args.dpi,outcome,args.calibration_bins)
        if selected:
            threshold_plots(item,directory,selected,plt,go,args.backend,args.dpi,outcome)
        else:
            warnings.warn(f'{outcome}: no development-selected model supplied; skipping threshold and confusion figures')
        if 'tri_branch' in item['available_models']:
            tnf_plots(item,directory,plt,go,args.backend,args.dpi,outcome)
        print(f'Created {outcome} figures in {directory}')
    (args.output_dir/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Created report tables in {args.output_dir / "tables"}')

if __name__=='__main__':
    main()
