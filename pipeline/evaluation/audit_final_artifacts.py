from final_audit_common import *
import hashlib,json,sys,platform
from importlib.metadata import version
from sklearn.metrics import confusion_matrix

def main(a):
    a.output_dir.mkdir(parents=True,exist_ok=True); rows=[]
    for o,c,f in datasets(a):
        for v in VERSIONS:
            report=pd.read_csv(paths(a.root,o,v)[0].with_name('test_metrics_full.csv')).set_index('model') if c=='test' else None
            for m in MODELS:
                y=f.y_true.to_numpy(); p=f[v+'_'+m].to_numpy(); s=scores(y,p)
                tn,fp,fn,tp=confusion_matrix(y,p>=.5,labels=[0,1]).ravel(); s.update(tn=tn,fp=fp,fn=fn,tp=tp)
                if report is not None:
                    for k,val in s.items(): require(np.isclose(val,report.loc[m,k],atol=2e-6,rtol=0),f'{o} {v} {m} {k}: {val} != {report.loc[m,k]}')
                rows.append(dict(outcome=o,cohort=c,version=v,model=m,n=len(y),patients=f.subject_id.nunique(),positives=int(y.sum()),**s))
    pd.DataFrame(rows).to_csv(a.output_dir/'verified_metrics.csv',index=False)
    inventory=[]
    for folder in ['outputs','derived']:
        for p in sorted((a.root/folder).rglob('*')):
            if not p.is_file() or any('smoke' in x.lower() for x in p.parts) or a.output_dir.resolve() in p.resolve().parents: continue
            if p.suffix not in {'.csv','.json','.pt','.joblib','.parquet','.npz','.png','.pdf','.npy'}: continue
            size=p.stat().st_size; digest=None
            if p.suffix in {'.csv','.json','.pt','.joblib'} or (p.suffix=='.parquet' and ('studies' in p.name or 'split' in p.name)):
                h=hashlib.sha256()
                with p.open('rb') as stream:
                    for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
                digest=h.hexdigest()
            inventory.append(dict(path=str(p.relative_to(a.root)),bytes=size,sha256=digest))
    pd.DataFrame(inventory).to_csv(a.output_dir/'artifact_inventory.csv',index=False)
    (a.output_dir/'environment.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),packages={p:version(p) for p in ['numpy','pandas','scipy','scikit-learn','torch','scikit-image','matplotlib','pyarrow']},seed=a.seed,bootstrap=a.bootstrap,smoke=a.smoke),indent=2))
if __name__=='__main__': main(parser().parse_args())
