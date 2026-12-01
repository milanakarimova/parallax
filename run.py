"""A descriptive explanation comparison on synthetic study variables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error

def main():
    rng = np.random.default_rng(12)
    latent = rng.normal(size=1000)
    x = np.column_stack([latent + rng.normal(0,.2,1000),
                         latent + rng.normal(0,.2,1000), rng.normal(size=1000)])
    y = 3*latent + rng.normal(size=1000)
    rows = []
    for name, cols in [("proxy A", [0,2]), ("proxy B",[1,2]), ("both",[0,1,2])]:
        model = Ridge(alpha=1).fit(x[:700,cols],y[:700])
        imp = permutation_importance(model,x[700:,cols],y[700:],n_repeats=10,
                                     random_state=42,scoring="neg_mean_squared_error")
        err = np.sqrt(mean_squared_error(y[700:],model.predict(x[700:,cols])))
        for i,c in enumerate(cols):
            rows.append((name,c,err,imp.importances_mean[i]))
    df = pd.DataFrame(rows,columns=["model","feature","test_rmse","permutation_importance"])
    assert np.isfinite(df[["test_rmse","permutation_importance"]]).all().all()
    out=Path(__file__).parent/"results"; out.mkdir(exist_ok=True)
    df.to_csv(out/"metrics.csv",index=False)
    fig,ax=plt.subplots(); df.pivot(index="feature",columns="model",values="permutation_importance").plot.bar(ax=ax)
    ax.set_ylabel("increase in MSE"); ax.set_title("Explanations across proxy choices")
    fig.tight_layout(); fig.savefig(out/"summary.svg"); plt.close(fig)
    print(df.to_string(index=False))

if __name__=="__main__": main()
