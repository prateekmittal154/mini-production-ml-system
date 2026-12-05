import joblib,pandas as pd,pytest
from fastapi.testclient import TestClient
from serving.app import app,ROOT
@pytest.fixture
def sample():
    b=joblib.load(ROOT/'artifacts/model.joblib');return {'record_id':'test','features':b['medians']}
def test_ready_and_parity(sample):
    with TestClient(app) as c:
        assert c.get('/health').status_code==200
        r=c.post('/predict',json=sample);assert r.status_code==200
        b=app.state.bundle; p=b['pipeline'].predict_proba(pd.DataFrame([sample['features']],columns=b['features']))[0,1]
        assert r.json()['malignant_score']==pytest.approx(p);assert r.json()['flag_for_review']==bool(p>=b['threshold'])
def test_invalid(sample):
    with TestClient(app) as c:
        for value in ['x',-1,True,1e9,99999]:
            x={**sample,'features':{**sample['features'],'mean_radius':value}};assert c.post('/predict',json=x).status_code==422
        x={**sample,'features':{**sample['features'],'extra':1}};assert c.post('/predict',json=x).status_code==422
def test_missing(sample):
    with TestClient(app) as c:
        x={**sample,'features':{**sample['features'],'mean_radius':None}};r=c.post('/predict',json=x);assert r.status_code==200 and 'missing:mean_radius' in r.json()['warnings']
def test_unavailable(sample):
    with TestClient(app) as c:
        app.state.bundle=None;assert c.get('/health').status_code==503 and c.post('/predict',json=sample).status_code==503
