"""Descriptive feature attribution on real wine-quality measurements."""
from pathlib import Path
import hashlib, io, sys
from urllib.request import urlopen
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

URL="https://raw.githubusercontent.com/aniruddhachoudhury/Red-Wine-Quality/master/winequality-red.csv"
SHA="d6a0d9bd24806944818795f22500c46cb6424cbff517aacda36595d3ed9b2daa"

def main():
    raw=Path(sys.argv[1]).read_bytes() if len(sys.argv)>1 else urlopen(URL,timeout=30).read()
    raw=raw.replace(b"\r\n",b"\n").rstrip()+b"\n"
    assert hashlib.sha256(raw).hexdigest()==SHA
    d=pd.read_csv(io.BytesIO(raw)); features=[c for c in d if c!="quality"]
    d=d.drop_duplicates(subset=features)
    x=d[features].to_numpy(); y=d.quality.to_numpy()
    a,b=features.index("free sulfur dioxide"),features.index("total sulfur dioxide")
    rows=[]
    for seed in range(30):
        xt,xv,yt,yv=train_test_split(x,y,test_size=.25,random_state=seed)
        model=make_pipeline(StandardScaler(),Ridge(alpha=1)).fit(xt,yt)
        base=mean_squared_error(yv,model.predict(xv)); rng=np.random.default_rng(seed)
        for label,cols in [("free",[a]),("total",[b]),("joint",[a,b])]:
            vals=[]
            for _ in range(10):
                p=xv.copy(); p[:,cols]=xv[rng.permutation(len(xv))][:,cols]
                vals.append(mean_squared_error(yv,model.predict(p))-base)
            rows.append((seed,label,np.sqrt(base),np.corrcoef(xv[:,a],xv[:,b])[0,1],np.mean(vals)))
    df=pd.DataFrame(rows,columns=["seed","group","rmse","correlation","delta_mse"])
    out=Path(__file__).parent/"empirical_results"; out.mkdir(exist_ok=True)
    df.to_csv(out/"replicates.csv",index=False)
    s=df.groupby("group").delta_mse.agg(["mean","std"]); s.to_csv(out/"summary.csv")
    fig,ax=plt.subplots(figsize=(7,4)); df.boxplot(column="delta_mse",by="group",ax=ax)
    ax.set_title("Wine quality: sulfur dioxide attribution"); fig.suptitle(""); ax.set_ylabel("Increase in test MSE")
    fig.tight_layout(); fig.savefig(out/"empirical.svg"); plt.close(fig)
    print("Unique feature rows:",len(d)); print(s)

if __name__=="__main__": main()
