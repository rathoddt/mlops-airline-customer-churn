# Airline churn – local MLOps (batch)

Notebook → reproducible pipeline. Everything runs locally with open-source tools.

| Lifecycle stage | Tool | Where |
|---|---|---|
| Code quality | Ruff, pytest, pre-commit | `pyproject.toml`, `tests/`, `.pre-commit-config.yaml` |
| Data versioning | DVC (local remote) | `dvc.yaml`, `data/raw/` |
| Data validation | Pandera | `src/churn/schema.py` |
| Pipeline | DVC stages + `params.yaml` | `dvc.yaml` |
| Tracking + registry + promotion gate | MLflow | `src/churn/tracking.py` |
| CI | GitHub Actions | `.github/workflows/ci.yml` |
| Containers | Docker / compose | `Dockerfile`, `docker-compose.yml` |
| Monitoring | scipy drift tests (+ Evidently HTML if installed), Prometheus/Grafana | `src/churn/monitor.py` |
| Retraining trigger | drift check → `dvc repro` | `scripts/retrain_if_drift.py` |

## First-time setup
```bash
python -m venv .venv && source .venv/bin/activate
make install
git add . && git commit -m "scaffold"
dvc init && git commit -m "dvc init"
cp /path/to/train.csv /path/to/test.csv data/raw/
dvc add data/raw/train.csv data/raw/test.csv          # versions the data, git tracks the .dvc pointers
dvc remote add -d localstore ~/dvc-store               # local "remote"; swap for S3/GCS later
pre-commit install
```

## Daily use
```bash
make test            # unit tests (no data needed)
make smoke           # whole pipeline on synthetic data (use a scratch clone: writes data/raw)
make repro           # validate -> prepare -> clean -> train -> evaluate -> predict -> monitor
make ui              # MLflow UI: runs, metrics, registered model, 'champion' alias
dvc metrics show     # F1 etc. across git commits (dvc metrics diff)
dvc push             # push data/artifacts to the local remote
```
`dvc repro` only re-runs stages whose code, params or data changed. Change a hyperparameter in
`params.yaml` → only `train` onward re-runs.

## Key design points
- **`clean()` is inside the sklearn pipeline** (`features.py`), so `models/model.joblib` and the
  registered MLflow model accept *raw* rows. No train/serve skew.
- **Target:** `satisfaction` → `cust_churn` (`satisfied`=0, `neutral or dissatisfied`=1), as in the notebook.
- **Promotion gate:** every run is registered; the `champion` alias only moves if hold-out F1 beats
  the current champion by more than `mlflow.min_delta`. Score with the champion via
  `python -m churn.predict --registry`.
- **Drift policy:** `monitor.drift_share_threshold` (5 %) of features drifted ⇒ `drift_detected`.
- Seeds, folds and hyperparameters live only in `params.yaml`.

## Batch scoring
```bash
python -m churn.predict data/raw/test.csv submissions.csv
docker build -t churn-batch .
docker compose --profile batch run --rm batch
```

## Monitoring stack (optional, local)
```bash
make up   # MLflow :5000, Prometheus :9090, Pushgateway :9091, Grafana :3000
```
Set `monitor.push_gateway: http://localhost:9091` in `params.yaml`; `make monitor` then pushes
`churn_drift_share` and `churn_drift_detected`. In Grafana (admin/admin) the Prometheus datasource
is pre-provisioned; build a panel on those two metrics. To use the compose MLflow server for
runs, set `mlflow.tracking_uri: http://localhost:5000`.

## Scheduled retraining (local cron)
```
0 6 * * 1  cd /path/to/churn-mlops && .venv/bin/python scripts/retrain_if_drift.py
```
Drift → `dvc repro train evaluate predict` → MLflow gate decides promotion.

## Moving to cloud later
Swap: DVC remote (S3/GCS), MLflow backend (Postgres + object store), CI runner, Prometheus/Grafana
hosts. No code changes beyond `params.yaml` and remote config.

## Not done yet
- Online serving (FastAPI) – deferred, batch-only v1.
- Evidently's API differs between versions; `monitor.py` targets the 0.4–0.6 `Report` API and
  silently skips the HTML if it can't import it. The JSON drift report always works.
