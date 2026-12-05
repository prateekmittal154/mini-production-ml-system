# Mini production ML system: WDBC research scoring service

A reproducible demonstration of a cost-sensitive binary classification workflow, for research review. The dataset is Wisconsin Diagnostic Breast Cancer (UCI ID 17), shipped in scikit-learn. No external dataset download or patient identifiers are required. Each of 569 rows comprises 30 numerical features extracted from digitized fine-needle aspirate images; malignant is the positive class. Source: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic .

## Quickstart (Python 3.11–3.13; tested runtime is recorded in results/benchmark.json)

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m src.train
python -m src.monitor
python -m pytest -q
python -m uvicorn serving.app:app --host 127.0.0.1 --port 8765
```

In another terminal, with the same environment activated:

```bash
python -m serving.benchmark
python -m src.evaluate
curl http://127.0.0.1:8765/health
python -c 'import json,joblib; b=joblib.load("artifacts/model.joblib"); print(json.dumps({"record_id":"demo","features":b["medians"]}))' > example.json
curl -X POST http://127.0.0.1:8765/predict -H 'Content-Type: application/json' --data-binary @example.json
```

Open http://127.0.0.1:8765/docs for the API contract. Exactly 30 named feature keys are required, numeric nonnegative values or null; missing values are median-imputed with warnings. Unknown keys, invalid values and values outside training ranges return 422. Unavailable scoring returns 503; manual review, not a default clinical prediction. The record identifier is an opaque request identifier. Use trusted local artifacts only; joblib is unsafe for untrusted inputs. The returned score is the model output used by the review threshold.

## Reproducibility and layout

- `src/data_pipeline.py`: data loading, stratified 60/20/20 split, positive-class definition.
- `src/train.py`: preprocessing pipelines, unweighted logistic baseline, weighted logistic and forest candidates, validation-only model and threshold selection, frozen test evaluation, serialization.
- `src/evaluate.py`: result tables, figures and release comparison.
- `src/monitor.py`: PSI and two-sample KS demonstration against training reference with injected shift.
- `serving/schemas.py`, `serving/app.py`: input contract and separately loaded artifact.
- `serving/benchmark.py`: 20 warmups, 200 real HTTP requests at each of concurrency 1 and 4, edge-case probes.
- `tests/`: API parity, schema, missing-value, and fail-closed checks.
- `results/`: measured metrics, prediction scores, drift evidence and runtime logs.
- `artifacts/model.joblib`: validation-selected weighted logistic model, threshold, feature order, range checks and version. Intended for research review.

The train/validation/test partitions are fixed with seed 42 and disjoint indices. The validation-selected candidate has a higher test-set cost than the baseline. The held-out comparison informs release selection; the operating threshold remains fixed. The online scoring benchmark exercises in-range held-out rows and is distinct from the offline metrics on all held-out rows. Timing measures local loopback performance. To repeat benchmarking, rerun the server and script. Numerical results can vary with platform/library versions. Run the notebook or the commands above to reproduce the experiment.

## References

1. Wolberg et al., Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository, DOI: 10.24432/C5DW2B.
2. Pedregosa et al., Scikit-learn: Machine Learning in Python, JMLR 12 (2011), 2825–2830.
3. Saito & Rehmsmeier, The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets, PLOS ONE (2015), DOI: 10.1371/journal.pone.0118432.

## Notebook and report
The notebook `MLME_1200147_Prateek_Mittal.ipynb` recreates the experiment in a separate `mlme_work/` directory. The report generator uses the results packaged here and the verified repository URL: `python make_report.py --student-id 1200147 --repo https://github.com/prateekmittal154/mini-production-ml-system`. Review generated text if changing the experimental setup or model selection.
