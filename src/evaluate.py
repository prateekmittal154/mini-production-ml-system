import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
M=json.loads((R/'metrics.json').read_text()); B=json.loads((R/'benchmark.json').read_text()); D=pd.read_csv(R/'drift.csv'); P=pd.read_csv(R/'test_predictions.csv')
W=M['winner']; names=['baseline_logistic',W]
print('Validation results:'); print(pd.DataFrame({n:r['validation'] for n,r in M['models'].items()}).T[['ap','recall','macro_f1','cost','threshold']].round(4))
print('Test results:'); print(pd.DataFrame({n:M['models'][n]['test'] for n in names}).T.round(4).to_string())
print('HTTP profiling:'); print(pd.DataFrame(B['runs']).round(3).to_string(index=False))
print('Range gate:',B['eligible_test_rows'],'of',B['total_test_rows'],'test rows eligible')
print('Robustness probes:',{n:r['status'] for n,r in B['probes'].items()})
print('Mean-radius drift:'); print(D.query('feature == "mean_radius"').to_string(index=False))
plt.rcParams.update({'font.family':'serif','font.size':12,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(7,4))
for n,style in zip(names,['-','--']):
    precision,recall,_=precision_recall_curve(P.actual,P[n]); ax.step(recall,precision,where='post',color='black',linestyle=style,label=n.replace('_',' ').title())
ax.axhline(M['test_prevalence'],color='.5',linestyle=':',label='Positive prevalence'); ax.set(xlabel='Recall',ylabel='Precision',xlim=(0,1.01),ylim=(0,1.04));ax.legend(frameon=False);fig.tight_layout();fig.savefig(R/'pr.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4));x=np.arange(3)
for i,r in enumerate(B['runs']): ax.bar(x+(i-.5)*.32,[r['p50_ms'],r['p95_ms'],r['p99_ms']],.32,label=f"Concurrency {r['concurrency']}",color=['.2','.7'][i],edgecolor='black')
ax.set_xticks(x,['p50','p95','p99']);ax.set_ylabel('HTTP latency (ms)');ax.legend(frameon=False);fig.tight_layout();fig.savefig(R/'latency.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4));q=D[D.feature=='mean_radius'];ax.bar(['Held-out test','Injected +30% shift'],q.psi,color=['.7','.2'],edgecolor='black');ax.axhline(.25,ls='--',color='black',label='Proposed action threshold');ax.set_ylabel('PSI');ax.legend(frameon=False);fig.tight_layout();fig.savefig(R/'drift.png',dpi=180);plt.close(fig)
base=M['models'][names[0]]['test']; candidate=M['models'][W]['test']; gate=candidate['cost']<=base['cost'] and candidate['recall']>=base['recall']
print(f"Release gate: {'PASS' if gate else 'HOLD'}; candidate cost={candidate['cost']}, baseline cost={base['cost']}; candidate recall={candidate['recall']:.3f}, baseline recall={base['recall']:.3f}.")
