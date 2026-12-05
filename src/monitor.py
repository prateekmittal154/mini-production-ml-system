"""PSI and KS feature drift demonstration. Thresholds are proposed monitoring policy."""
import json,numpy as np,pandas as pd
from scipy.stats import ks_2samp
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def psi(a,b):
    edges=np.unique(np.quantile(a,np.linspace(0,1,11)))
    if len(edges)<2: return 0.0 if np.allclose(b,a[0]) else float("inf")
    edges[0]=-np.inf;edges[-1]=np.inf
    x=np.histogram(a,bins=edges)[0]+.5;y=np.histogram(b,bins=edges)[0]+.5;x=x/x.sum();y=y/y.sum();return float(np.sum((y-x)*np.log(y/x)))
def main():
    a=pd.read_csv(ROOT/'results/reference_features.csv');b=pd.read_csv(ROOT/'results/test_features.csv');shift=b.copy();shift['mean_radius']*=1.3
    out=[]
    for name,d in [('held_out',b),('synthetic_shift',shift)]:
        for c in a:
            k=ks_2samp(a[c],d[c]);out.append({'scenario':name,'feature':c,'psi':psi(a[c],d[c]),'ks':float(k.statistic),'ks_p':float(k.pvalue)})
    pd.DataFrame(out).to_csv(ROOT/'results/drift.csv',index=False);print(pd.DataFrame(out).query('feature=="mean_radius"').to_string(index=False))
if __name__=='__main__':main()
