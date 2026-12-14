from final_audit_common import *
def main(a):
    a.output_dir.mkdir(parents=True,exist_ok=True); rows=[]
    for o,c,f in datasets(a):
        for v in VERSIONS:
            for m in ['tri_branch']+[b+'_branch' for b in BRANCHES]:
                rows.append(dict(outcome=o,cohort=c,version=v,component=m,n=len(f),**scores(f.y_true.to_numpy(),f[v+'_'+m].to_numpy())))
    pd.DataFrame(rows).to_csv(a.output_dir/'component_metrics.csv',index=False)
if __name__=='__main__': main(parser().parse_args())
