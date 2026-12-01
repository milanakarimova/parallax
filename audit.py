"""Paired, descriptive nonadditivity audit of existing attribution estimates."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT=Path(__file__).parent

def main():
    real=pd.read_csv(ROOT/"empirical_results/replicates.csv").pivot(index="seed",columns="group",values="delta_mse")
    sim=pd.read_csv(ROOT/"study_results/replicates.csv")
    groups=[("real wine",real.free,real.total,real.joint)]
    for noise,g in sim.groupby("proxy_noise"):
        groups.append((f"synthetic {noise:g}",g.importance_a,g.importance_b,g.joint_importance))
    rows=[]
    for label,a,b,j in groups:
        contrast=np.asarray(j)-np.asarray(a)-np.asarray(b)
        for i,v in enumerate(contrast): rows.append((label,i,v))
    df=pd.DataFrame(rows,columns=["setting","replicate","joint_minus_sum"])
    assert len(df)==150 and np.isfinite(df.joint_minus_sum).all()
    out=ROOT/"audit_results"; out.mkdir(exist_ok=True)
    df.to_csv(out/"paired_contrasts.csv",index=False)
    s=df.groupby("setting").joint_minus_sum.agg(["count","mean","median","std","min","max"])
    s.to_csv(out/"summary.csv")
    fig,ax=plt.subplots(figsize=(8,4)); df.boxplot(column="joint_minus_sum",by="setting",ax=ax); ax.axhline(0,color="black")
    ax.set_title("Joint minus individual attribution sum"); fig.suptitle(""); ax.set_ylabel("MSE increase contrast")
    fig.tight_layout(); fig.savefig(out/"audit.svg"); plt.close(fig); print(s)

if __name__=="__main__": main()
