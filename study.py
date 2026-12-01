"""Repeated descriptive comparison of correlated educational measurements."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

OUT=Path(__file__).parent/"study_results"

def main():
    OUT.mkdir(exist_ok=True)
    rows=[]
    for noise in (.15,.5,1.0):
        for seed in range(40):
            rng=np.random.default_rng(seed)
            z=rng.normal(size=900)
            x=np.column_stack([z+rng.normal(0,noise,len(z)),z+rng.normal(0,noise,len(z)),rng.normal(size=len(z))])
            y=3*z+rng.normal(size=len(z))
            model=Ridge(alpha=1).fit(x[:600],y[:600])
            test,yt=x[600:],y[600:]
            base=mean_squared_error(yt,model.predict(test))
            deltas=[]
            for cols in ([0],[1],[0,1]):
                scores=[]
                for _ in range(10):
                    changed=test.copy()
                    changed[:,cols]=test[rng.permutation(len(test))][:,cols]
                    scores.append(mean_squared_error(yt,model.predict(changed))-base)
                deltas.append(np.mean(scores))
            rows.append((noise,seed,np.corrcoef(test[:,0],test[:,1])[0,1],np.sqrt(base),*deltas))
    df=pd.DataFrame(rows,columns=["proxy_noise","seed","correlation","rmse","importance_a","importance_b","joint_importance"])
    assert len(df)==120 and np.isfinite(df).all().all()
    df.to_csv(OUT/"replicates.csv",index=False)
    summary=df.groupby("proxy_noise")[["correlation","rmse","importance_a","importance_b","joint_importance"]].mean()
    summary.to_csv(OUT/"summary.csv")
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    summary[["importance_a","importance_b","joint_importance"]].plot(marker="o",ax=ax[0])
    ax[0].set(ylabel="Mean increase in MSE",xlabel="Proxy noise scale")
    for k,g in df.groupby("proxy_noise"):
        ax[1].scatter(g.importance_a,g.importance_b,label=str(k),alpha=.55)
    ax[1].set(xlabel="Proxy A importance",ylabel="Proxy B importance"); ax[1].legend(title="Noise")
    fig.tight_layout(); fig.savefig(OUT/"study.svg"); plt.close(fig)
    print(summary.to_string())

if __name__=="__main__": main()
