from final_audit_common import *
def main(a):
    a.output_dir.mkdir(parents=True,exist_ok=True); rows=[]
    for o,c,f in datasets(a):
        y=f.y_true.to_numpy(); names=[v+'_'+m for v in VERSIONS for m in MODELS]; P=f[names].to_numpy(); pairs=[]
        for v in VERSIONS:
            pairs.extend((v+'_'+m,v+'_'+b) for m in MODELS[2:] for b in MODELS[:2]); pairs.append((v+'_tri_branch',v+'_early_fusion'))
        pairs.extend(('v2_'+m,'v1_'+m) for m in MODELS[1:])
        def calc(ix):
            return np.array([[roc_auc_score(y[ix],P[ix,j]),average_precision_score(y[ix],P[ix,j])] for j in range(len(names))])
        point=calc(np.arange(len(y))); groups=f.groupby('subject_id',sort=True).indices; ids=list(groups); clusters=[groups[i] for i in ids]; folds=f.drop_duplicates('subject_id').set_index('subject_id').loc[ids,'cv_fold'].to_numpy(); strata=[np.flatnonzero(folds==k) for k in np.unique(folds)]; rng=np.random.default_rng(a.seed); boot=[]
        for i in range(a.bootstrap):
            ix=np.concatenate([clusters[j] for st in strata for j in rng.choice(st,len(st),replace=True)])
            if np.unique(y[ix]).size==2: boot.append(calc(ix))
            if (i+1)%100==0: print(o,c,i+1,flush=True)
        boot=np.asarray(boot).reshape(-1,len(names),2)
        for left,right in pairs:
            l,r=names.index(left),names.index(right)
            for j,k in enumerate(['auroc','auprc']):
                delta=boot[:,l,j]-boot[:,r,j]; lo,hi=np.percentile(delta,[2.5,97.5]) if len(delta)>=max(20,.9*a.bootstrap) else (np.nan,np.nan)
                rows.append(dict(outcome=o,cohort=c,left=left,right=right,metric=k,delta=point[l,j]-point[r,j],ci_low=lo,ci_high=hi,valid_bootstraps=len(delta),requested=a.bootstrap,seed=a.seed))
        pd.DataFrame(rows).to_csv(a.output_dir/'paired_comparisons.csv',index=False)
if __name__=='__main__': main(parser().parse_args())
