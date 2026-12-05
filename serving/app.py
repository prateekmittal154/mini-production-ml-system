"""Load trusted artifact at startup; fail closed rather than returning a misleading diagnosis."""
from contextlib import asynccontextmanager
from pathlib import Path
import logging,time,joblib,pandas as pd
from fastapi import FastAPI,HTTPException,Request
from fastapi.responses import JSONResponse
from serving.schemas import PredictionRequest,PredictionResponse,FEATURES
ROOT=Path(__file__).resolve().parents[1]
log=logging.getLogger('mlme')
@asynccontextmanager
async def lifespan(app):
    app.state.bundle=None
    try:
        b=joblib.load(ROOT/'artifacts/model.joblib')
        if tuple(b['features'])!=FEATURES:raise ValueError('artifact schema mismatch')
        app.state.bundle=b
    except Exception:log.exception('Artifact unavailable')
    yield
app=FastAPI(title='WDBC research scoring service',version='1.0.0',lifespan=lifespan)
@app.middleware('http')
async def timings(request:Request,call_next):
    start=time.perf_counter();response=await call_next(request)
    log.info('route=%s status=%d latency_ms=%.3f',request.url.path,response.status_code,1000*(time.perf_counter()-start))
    return response
@app.get('/health')
def health():
    b=app.state.bundle
    if b is None:return JSONResponse(status_code=503,content={'status':'unavailable'})
    return {'status':'ready','model_version':b['version']}
@app.post('/predict',response_model=PredictionResponse)
def predict(req:PredictionRequest):
    b=app.state.bundle
    if b is None:raise HTTPException(503,'Scoring unavailable; retry or route for manual review')
    warnings=[]
    for key,value in req.features.items():
        if value is None:warnings.append(f'missing:{key}')
        elif not b['ranges'][key][0]<=value<=b['ranges'][key][1]:warnings.append(f'outside_training_range:{key}')
    if any(w.startswith('outside_training_range:') for w in warnings):
        raise HTTPException(422,detail={'message':'Out-of-training-range input; manual review required','warnings':warnings})
    try:
        frame=pd.DataFrame([req.features],columns=b['features'],dtype=float)
        score=float(b['pipeline'].predict_proba(frame)[0,1])
    except Exception:
        log.exception('Prediction failed');raise HTTPException(503,'Scoring unavailable; route for manual review')
    return PredictionResponse(record_id=req.record_id,malignant_score=score,flag_for_review=score>=b['threshold'],threshold=b['threshold'],model_version=b['version'],warnings=warnings)
