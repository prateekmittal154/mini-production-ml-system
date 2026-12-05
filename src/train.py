"""Fit candidates on training partition, select operating point on validation, evaluate once on test."""
import json
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score, confusion_matrix, brier_score_loss, accuracy_score, precision_recall_curve
from src.data_pipeline import split_data, SEED
ROOT=Path(__file__).resolve().parents[1]

def metrics(y,p,t):
    z=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel()
    return dict(ap=float(average_precision_score(y,p)),roc_auc=float(roc_auc_score(y,p)),macro_f1=float(f1_score(y,z,average='macro')),precision=float(precision_score(y,z,zero_division=0)),recall=float(recall_score(y,z)),specificity=float(tn/(tn+fp)),accuracy=float(accuracy_score(y,z)),brier=float(brier_score_loss(y,p)),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),cost=int(5*fn+fp),threshold=float(t))

def operating_point(y,p):
    # Predeclared cost ratio, finite grid; ties favor higher recall then higher threshold.
    return min(np.linspace(.05,.95,91),key=lambda t:(metrics(y,p,t)['cost'],-metrics(y,p,t)['recall'],-t))

def main():
    import time
    from sklearn import __version__ as sklearn_version
    (ROOT/'artifacts').mkdir(exist_ok=True); (ROOT/'results').mkdir(exist_ok=True)
    (X,y),(V,v),(T,t)=split_data()
    make_lr=lambda weight:Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler()),('model',LogisticRegression(max_iter=2000,class_weight=weight,random_state=SEED))])
    candidates={'baseline_logistic':make_lr(None),'weighted_logistic':make_lr('balanced'),'weighted_forest':Pipeline([('impute',SimpleImputer(strategy='median')),('model',RandomForestClassifier(n_estimators=200,min_samples_leaf=3,class_weight='balanced',random_state=SEED,n_jobs=1))])}
    runs={}; predictions={}
    for name,model in candidates.items():
        start=time.perf_counter();model.fit(X,y);elapsed=time.perf_counter()-start
        p=model.predict_proba(V)[:,1]; threshold=.5 if name=='baseline_logistic' else operating_point(v,p)
        runs[name]={'validation':metrics(v,p,threshold),'fit_seconds':elapsed}
    winner=min(('weighted_logistic','weighted_forest'),key=lambda n:(runs[n]['validation']['cost'],-runs[n]['validation']['ap']))
    for name in ('baseline_logistic',winner):
        model=candidates[name]; p=model.predict_proba(T)[:,1];threshold=runs[name]['validation']['threshold'];runs[name]['test']=metrics(t,p,threshold);predictions[name]=p
    chosen=candidates[winner];threshold=runs[winner]['validation']['threshold']
    bundle={'pipeline':chosen,'threshold':threshold,'features':list(X.columns),'prior':float(y.mean()),'version':'1.0.0','model_name':winner,'sklearn_version':sklearn_version,'ranges':{c:[float(X[c].min()),float(X[c].max())] for c in X.columns},'medians':X.median().to_dict()}
    joblib.dump(bundle,ROOT/'artifacts/model.joblib',compress=3)
    # Training reference is feature distributions only; labels are not used by monitoring.
    X.to_csv(ROOT/'results/reference_features.csv',index=False)
    T.to_csv(ROOT/'results/test_features.csv',index=False)
    pd.DataFrame({'record_id':T.index,'actual':t.values,**predictions}).to_csv(ROOT/'results/test_predictions.csv',index=False)
    counts={n:{'n':len(a),'malignant':int(b.sum()),'benign':int(len(b)-b.sum())} for n,(a,b) in zip(['train','validation','test'],[(X,y),(V,v),(T,t)])}
    out={'counts':counts,'winner':winner,'models':runs,'artifact_bytes':(ROOT/'artifacts/model.joblib').stat().st_size,'feature_count':len(X.columns),'seed':SEED,'cost_ratio':'5:1','test_prevalence':float(t.mean()),'duplicate_feature_rows':int(pd.concat([X,V,T]).duplicated().sum()),'missing_cells':int(pd.concat([X,V,T]).isna().sum().sum())}
    (ROOT/'results/metrics.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
