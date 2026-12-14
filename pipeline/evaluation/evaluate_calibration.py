from final_audit_common import *
from scipy.optimize import minimize
from scipy.special import expit, logit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def fit(y, p):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)

    x = logit(np.clip(p, 1e-7, 1 - 1e-7))
    X = np.column_stack([np.ones(len(x)), x])

    def fun(b):
        z = X @ b
        loss = np.mean(np.logaddexp(0, z) - y * z)
        grad = X.T @ (expit(z) - y) / len(y)
        return loss, grad

    def hess(b):
        q = expit(X @ b)
        return (X.T * (q * (1 - q))) @ X / len(y)

    initial = np.array([0.0, 1.0])

    r = minimize(
        fun,
        initial,
        jac=True,
        method="BFGS",
        options={"gtol": 1e-9, "maxiter": 1000}
    )

    if not r.success:
        print(
            "BFGS calibration fit failed:",
            r.message,
            "- retrying with trust-exact",
            flush=True
        )

        r = minimize(
            fun,
            initial,
            jac=True,
            hess=hess,
            method="trust-exact",
            options={"gtol": 1e-9, "maxiter": 1000}
        )

    valid = (
        r.success
        and np.isfinite(r.x).all()
        and np.linalg.norm(fun(r.x)[1]) <= 1e-8
        and np.linalg.eigvalsh(hess(r.x)).min() > 0
    )

    if valid:
        return float(r.x[0]), float(r.x[1]), True

    return np.nan, np.nan, False


def main(a):
    a.output_dir.mkdir(parents=True,exist_ok=True); rows=[]; bins=[]; distributions=[]
    for o,c,f in datasets(a):
        y=f.y_true.to_numpy(); fig,axes=plt.subplots(1,2,figsize=(12,5))
        for v,ax in zip(VERSIONS,axes):
            ax.plot([0,1],[0,1],'k--'); ax.set(title=v,xlabel='Mean predicted probability',ylabel='Observed fraction',xlim=(0,1),ylim=(0,1))
            for m in MODELS:
                p=f[v+'_'+m].to_numpy(); b=np.minimum((p*10).astype(int),9); ece=0; xx=[]; yy=[]
                info=dict(outcome=o,cohort=c,version=v,model=m)
                for k in range(10):
                    ix=b==k; n=ix.sum()
                    if n:
                        mp=p[ix].mean(); obs=y[ix].mean(); ece+=n/len(y)*abs(mp-obs); xx.append(mp); yy.append(obs)
                        bins.append(dict(**info,bin=k,n=int(n),mean_probability=mp,observed=obs))
                intercept,slope,ok=fit(y,p)
                rows.append(dict(**info,n=len(y),prevalence=y.mean(),mean_probability=p.mean(),ece=ece,intercept=intercept,slope=slope,fit_converged=ok,**scores(y,p)))
                for label in [0,1]:
                    z=p[y==label]; distributions.append(dict(**info,y_true=label,n=len(z),mean=z.mean(),q05=np.quantile(z,.05),median=np.median(z),q95=np.quantile(z,.95)))
                ax.plot(xx,yy,'o-',label=m)
            ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(a.output_dir/f'{o}_{c}_reliability.png',dpi=160); fig.savefig(a.output_dir/f'{o}_{c}_reliability.pdf'); plt.close(fig)
    for name,data in [('calibration_metrics',rows),('calibration_bins',bins),('probability_distributions',distributions)]: pd.DataFrame(data).to_csv(a.output_dir/(name+'.csv'),index=False)
if __name__=='__main__': main(parser().parse_args())
