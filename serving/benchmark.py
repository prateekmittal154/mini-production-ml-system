"""Benchmark live loopback HTTP requests (not just model predict calls)."""
import json,time,platform,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np,pandas as pd,httpx,joblib
ROOT=Path(__file__).resolve().parents[1]
def main():
    # In-range held-out payloads only; report separate rejected-range probes.
    b=joblib.load(ROOT/'artifacts/model.joblib'); df=pd.read_csv(ROOT/'results/test_features.csv'); valid=df.apply(lambda r:all(b['ranges'][c][0]<=r[c]<=b['ranges'][c][1] for c in b['features']),axis=1);rows=df[valid].to_dict('records');assert rows
    with httpx.Client(base_url='http://127.0.0.1:8765',timeout=20) as client:
        assert client.get('/health').status_code==200
        def one(i):
            st=time.perf_counter();r=client.post('/predict',json={'record_id':str(i),'features':rows[i%len(rows)]});return (1000*(time.perf_counter()-st),r.status_code)
        for i in range(20):one(i)
        results=[]
        for workers in [1,4]:
            start=time.perf_counter()
            with ThreadPoolExecutor(max_workers=workers) as pool: values=list(pool.map(one,range(200)))
            wall=time.perf_counter()-start;lat=np.array([v[0] for v in values]);codes=[v[1] for v in values]
            results.append(dict(concurrency=workers,requests=len(values),p50_ms=float(np.percentile(lat,50)),p95_ms=float(np.percentile(lat,95)),p99_ms=float(np.percentile(lat,99)),throughput_rps=len(values)/wall,success=codes.count(200),wall_seconds=wall))
        sample=rows[0]; probes={}
        for name,f in [('valid',sample),('one_null',{**sample,'mean_radius':None}),('unknown_key',{**sample,'unexpected':1}),('extreme',{**sample,'mean_radius':99999}),('negative',{**sample,'mean_radius':-1}),('string',{**sample,'mean_radius':'bad'}),('all_null',{c:None for c in sample})]:
            response=client.post('/predict',json={'record_id':name,'features':f});probes[name]={'status':response.status_code,'response':response.json()}
        out={'runs':results,'probes':probes,'eligible_test_rows':int(valid.sum()),'total_test_rows':len(df),'platform':platform.platform(),'python':platform.python_version(),'cpu_count':os.cpu_count()};(ROOT/'results/benchmark.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
