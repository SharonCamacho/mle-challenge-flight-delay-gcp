# Challenge: Flight Delay Prediction

A machine learning solution for predicting flight delays, featuring a modular architecture, configurable execution environments, and integrated support for local and GCP-based workflows.

## Project Overview

This project productionizes a Data Scientist's flight-delay notebook (SCL airport) into a
cloud-native ML system on GCP: raw CSV data, automated training and batch inference
pipelines, and an API that orchestrates both, deployed continuously with GitHub Actions.

### Architecture

```
                    ┌────────────────────────── GitHub Actions ──────────────────────────┐
                    │  CI: lint + tests + image builds     CD (on main): build + deploy  │
                    └──────────────────────────────────┬──────────────────────────────────┘
                                                       │ keyless (Workload Identity Federation)
                                                       ▼
 ┌──────────────┐  POST /pipeline/train    ┌─────────────────────┐   reads    ┌────────────────────┐
 │  API client  │ ───────────────────────▶ │ Cloud Run Service   │ ─────────▶ │ BigQuery           │
 │              │  POST /pipeline/predict  │ (FastAPI, control   │            │  raw_flights       │
 │              │  GET  .../results        │  plane)             │ ◀───────── │  predictions       │
 └──────────────┘                          └─────────┬───────────┘   reads    └────────────────────┘
                                                     │ runs and waits               ▲        ▲
                                    ┌────────────────┴───────────────┐              │        │
                                    ▼                                ▼         writes│        │reads
                          ┌──────────────────┐             ┌──────────────────┐      │        │
                          │ Cloud Run Job    │             │ Cloud Run Job    │──────┘        │
                          │ training         │             │ serving          │               │
                          └───────┬──────────┘             └─────────┬────────┘               │
                      saves model │ + metadata.json      loads latest│ model     ┌────────────┴───┐
                                  ▼                                  ▼           │ Cloud Storage  │
                          ┌─────────────────────────────────────────────┐        │ input CSVs     │
                          │ Cloud Storage: <run_id>/model.joblib        │        └────────────────┘
                          │ latest.txt, <run_id>/metadata.json          │
                          └─────────────────────────────────────────────┘
```

One service account runs everything. Each pipeline is a Cloud Run **Job** (finite tasks,
billed only while they run); only the control API is a **Service**.

### Repository map

| Path | Purpose |
|---|---|
| `challenge/model.py`, `config.py` | `DelayModel` and environment-based configuration (Part I) |
| `challenge/connectors/` | Local, GCS and BigQuery implementations of the reader and artifact store |
| `challenge/training.py`, `serving.py` | The two pipelines (Parts III and IV) |
| `challenge/api/` | Control API (Part V) |
| `infra/` | `bootstrap.sh`, `deploy_jobs.sh`, `deploy_api.sh`, `cloudbuild.yaml` (Parts II and VI) |
| `.github/workflows/` | CI and CD (Part VI) |
| `Dockerfile.{training,serving,api}` | One image per component |

The same code runs locally (no credentials) and on GCP; `DEPLOYMENT_MODE` selects the
backends.

## Setup

Requirements: Python 3.12 (managed by `uv`) and [`uv`](https://docs.astral.sh/uv/).

```bash
make install          # uv sync --all-extras
make model-test       # Part I tests
make pipelines-test   # pipeline tests
make api-test         # API tests

# Whole system locally, no GCP credentials needed:
make training-local   # trains and writes artifacts/
make serving-local    # scores data/serving_input.csv -> artifacts/predictions.csv
make run-api-local    # API on http://127.0.0.1:8000
```

Runtime configuration is read from environment variables (`challenge/config.py`).
With no variables set the project runs in `local` mode and needs no GCP credentials.

| Variable | Default | Notes |
|---|---|---|
| `DEPLOYMENT_MODE` | `local` | `local` or `gcp` |
| `DATA_DIR` / `ARTIFACTS_DIR` | `data` / `artifacts` | local mode only |
| `GCP_PROJECT_ID` | – | required in `gcp` mode |
| `GCP_REGION` | `us-central1` | |
| `GCP_BUCKET_ARTIFACTS` | – | required in `gcp` mode (model artifacts) |
| `GCP_BUCKET_INPUT` | – | bucket with the input CSVs |
| `BQ_DATASET` | `mle_challenge` | required in `gcp` mode |
| `BQ_RAW_TABLE` | `raw_flights` | training data |
| `BQ_PREDICTIONS_TABLE` | `predictions` | written by the serving pipeline |

## Part I: Model Implementation

### Model selection

Four candidates were compared on the same split used by the tests
(`test_size=0.33`, `random_state=42`), all with the top 10 features.
Metrics are for the delayed class ("1"), the dataset has ~18.5% delays:

| Model | Class balancing | Recall "1" | F1 "1" |
|---|---|---|---|
| **XGBoost** | **`scale_pos_weight`** | **0.69** | **0.37** |
| XGBoost | none | 0.01 | 0.01 |
| Logistic Regression | `class_weight="balanced"` | 0.69 | 0.36 |
| Logistic Regression | none | 0.01 | 0.03 |

**Chosen: XGBoost with `scale_pos_weight = n_negative / n_positive`.**

- Class balancing is what matters. Without it both models predict almost
  only "no delay" and recall on the delayed class collapses to ~0.01, far below
  the 0.60 required by the tests.
- With balancing, XGBoost and Logistic Regression perform practically the same.
  XGBoost was kept because it exposes native feature importance, which is how the
  top 10 features were selected, and it can capture feature interactions if more
  features are added later.
- Restricting to the top 10 features does not hurt performance and keeps the
  serving schema small and fixed.

### Implementation notes

- `preprocess` one-hot encodes `OPERA`, `TIPOVUELO` and `MES` and reindexes to the
  fixed list of 10 features. Columns missing from the input (for example an airline
  that is not present in a small serving batch) are filled with 0, so training and
  serving always share the same schema. Output is cast to `int`.
- The target (`delay = 1` when `Fecha-O - Fecha-I` is above 15 minutes) is computed
  with vectorised `pandas` operations instead of a row-by-row `apply`, and the input
  DataFrame is **not mutated** (the first transcription added `min_diff`/`delay`
  to the caller's data).
- `fit` raises a clear `ValueError` if the target has no delayed samples, instead of
  failing with a division by zero.
- `predict` raises a `RuntimeError` when no model is available, instead of an opaque
  `AttributeError` on `None`.
- Model artifacts are saved with `joblib` under `<run_id>/model.joblib`, plus a
  `latest.txt` pointer, both locally and in GCS (same layout).
- I/O is decoupled from the model through the `DataReader` and `ArtifactStore`
  protocols (`challenge/connectors/`). `DelayModel` receives them by injection, so
  the same code runs locally, against GCS, or against BigQuery, and unit tests use
  mocks.

### Model Lifecycle and Persistence Strategy

`test_model_predict` calls `predict` on a brand-new `DelayModel` that was never
trained or loaded. To support this, in **local mode** `fit` also writes a
checkpoint (`local-checkpoint`) and `predict` loads the latest stored artifact when
there is no model in memory. In GCP mode nothing extra is written: the training
pipeline persists the model explicitly with `save()`.

Consequence: that test depends on `test_model_fit` having run before it in the same
checkout (pytest runs them alphabetically, so it does).

### Tests

```bash
make model-test
```

Result: 40 passed (model, config, local/GCS/BigQuery connectors and the GCP mixin).

## Part II: Data Infrastructure

All GCP resources are created by `infra/bootstrap.sh` (`gcloud`/`bq` CLI only, no web
console). The script is **idempotent** (safe to run repeatedly) and works in a fresh
project. The project ID is never hardcoded: it comes from `PROJECT_ID` or from
`gcloud config`, and every resource name is derived from it.

```bash
./infra/bootstrap.sh
```

### What it creates

| Resource | Name | Purpose |
|---|---|---|
| APIs | run, bigquery, storage, artifactregistry, iam, iamcredentials, cloudresourcemanager, cloudbuild | Needed by the pipelines and the build |
| Service account | `mle-challenge-sa` | The **single** identity used for deployment, jobs and builds |
| Bucket | `<project>-mle-input` | Holds `data.csv` and `serving_input.csv` |
| Bucket | `<project>-mle-artifacts` | Trained models and their `metadata.json` |
| BigQuery dataset | `mle_challenge` | Same region as the buckets |
| BigQuery table | `raw_flights` | Training data (68,206 rows), loaded from `data.csv` |
| BigQuery table | `serving_input` | Serving data (100 rows), loaded from `serving_input.csv` |
| Artifact Registry | `mle-challenge` | Docker images of the jobs and the API |

The `predictions` table is not created here: the serving pipeline creates it on each
run (`WRITE_TRUNCATE`).

### Service account roles

`run.admin`, `bigquery.dataEditor`, `bigquery.jobUser`, `storage.objectAdmin`,
`artifactregistry.writer`, `cloudbuild.builds.builder`, `logging.logWriter` and
`iam.serviceAccountUser`. No JSON key is ever created.

### Decision: explicit BigQuery schema

`bq load --autodetect` fails on `data.csv`: `Vlo-I` and `Vlo-O` (flight numbers) hold
mixed values such as `"166.0"` or letters, so BigQuery infers `INT64` and rejects the
file. The script declares the schema explicitly (flight numbers as `STRING`, dates as
`DATETIME`, `DIA/MES/AÑO` as `INTEGER`) and keeps the original column names
(`Fecha-I`, `AÑO`, ...), which the model expects.

## Part III: Training Pipeline

`challenge/training.py` is the entry point of a Cloud Run Job. It reads the raw
flights, trains the `DelayModel`, evaluates it and stores the artifact.

### Steps

| Step | What it does |
|---|---|
| `step_load_data` | `model.load_data()` through the injected reader: BigQuery (`raw_flights`) in `gcp` mode, `data/data.csv` in `local` mode |
| `step_preprocess` | `model.preprocess(..., target_column="delay")` |
| `step_train` | Splits the data (67% train / 33% validation, stratified, `random_state=42`), fits the model and returns validation metrics |
| `step_save` | `model.save()` to GCS (or `artifacts/` locally) and writes `metadata.json` next to the model |

`main()` chains the four steps and returns the artifact URI. Each step is a plain
function that receives the model, so each one is unit-tested in isolation, and
`main()` only decides which reader and store to inject based on `DEPLOYMENT_MODE`.

### Artifacts and versioning

Every run gets a 12-character `run_id` that is the model version:

```
gs://<project>-mle-artifacts/
    latest.txt                 <- run_id of the most recent run
    <run_id>/model.joblib
    <run_id>/metadata.json     <- {"version": ..., "metrics": {...}}
```

`metadata.json` is what the control API (Part V) will return from
`POST /pipeline/train`. Old versions are kept, so a previous model can be restored
by loading its `run_id`.

### Evaluation

The model is trained on the training split only, and the metrics come from the
held-out split, so they describe exactly the artifact that is stored. Reference run
(local and Cloud Run Job gave identical numbers):

| Metric (delayed class) | Value |
|---|---|
| Recall | 0.69 |
| Precision | 0.25 |
| F1 | 0.36 |

Precision is low by design: class balancing trades precision for recall, which is
the acceptance criterion of this challenge.

### Deployment

The image is built on **Cloud Build**, so no local Docker is needed, and it runs as
the same single service account used for the rest of the infrastructure.

```bash
./infra/bootstrap.sh                          # once: APIs, service account, buckets, tables
./infra/deploy_jobs.sh training --execute     # build, push, deploy and run the job
```

- `Dockerfile.training`: `python:3.12-slim`, `uv` pinned, dependencies installed
  from `uv.lock` (`--frozen`) in a separate layer so code changes rebuild fast.
- `infra/cloudbuild.yaml`: builds and pushes the image to Artifact Registry.
- `infra/deploy_jobs.sh`: builds, then `gcloud run jobs deploy` with the service
  account and environment variables (project, bucket, dataset). The project ID is
  taken from the environment or `gcloud config`, never hardcoded.

It is a Cloud Run **Job** (not a Service) because training is a finite task: it
needs no HTTP server, runs longer than a typical request and is billed only while
it executes.

### Tests

```bash
make training-local        # full pipeline locally, no GCP credentials
uv run pytest tests/pipelines/test_training.py
```

Note: the provided `tests/pipelines/test_training.py` used `FEATURES_COLS` without
importing it (a `NameError` for any implementation), so the missing
`from challenge.model import FEATURES_COLS` line was added. No test logic was changed.

## Part IV: Serving Pipeline

`challenge/serving.py` is the batch-inference Cloud Run Job. It loads the latest
trained model, scores a set of flights and writes the predictions to BigQuery.

### Steps

| Step | What it does |
|---|---|
| `step_load_model` | Loads the model referenced by `latest.txt` from GCS (`gcp`) or `artifacts/` (`local`) |
| `step_load_data` | Reads `serving_input.csv` through the reader: `GCSCSVClient` in `gcp` mode, `LocalCSVClient` locally |
| `step_preprocess` | `model.preprocess(data)`: same feature schema as training |
| `step_predict` | `model.predict(features)`: one 0/1 prediction per flight |

`main()` then calls `reader.write(predictions, identifiers)`, where the identifiers are
the `OPERA`, `TIPOVUELO` and `MES` columns of each flight. In `gcp` mode that writes
the `predictions` table in BigQuery (`WRITE_TRUNCATE`, explicit schema); locally it
writes `artifacts/predictions.csv`. The job is stateless: every execution loads the
newest model, so a new training run is picked up automatically.

### Output

| Column | Type |
|---|---|
| `OPERA` | STRING |
| `TIPOVUELO` | STRING |
| `MES` | INTEGER |
| `prediction` | INTEGER (0 = on time, 1 = delayed) |

Reference run on the 100 flights of `serving_input.csv`: 48 predicted on time and 52
delayed, identical locally and in the Cloud Run Job.

### Deployment

Same flow as training: the image is built on Cloud Build and runs as the same service
account.

```bash
./infra/deploy_jobs.sh serving --execute
```

`Dockerfile.serving` differs from `Dockerfile.training` only in its entry point
(`python -m challenge.serving`). The job receives the project, both buckets, the
dataset and the table names as environment variables.

### Tests

```bash
make serving-local         # needs a trained model: run `make training-local` first
uv run pytest tests/pipelines
```

Result: 48 passed across `tests/pipelines` and `tests/model`.

## Part V: Pipeline Control API

`challenge/api/api.py` is a FastAPI service (Cloud Run **Service**) that acts as the
control plane of the two pipelines: it triggers the Cloud Run Jobs, waits for them
and exposes the results.

### Endpoints

| Method | Path | Behavior |
|---|---|---|
| `GET` | `/health` | `{"status": "ok"}` |
| `POST` | `/pipeline/train` | Runs the training job synchronously; returns the model version and validation metrics |
| `POST` | `/pipeline/predict` | Runs the serving job synchronously; returns the first 10 predictions |
| `GET` | `/pipeline/predict/results` | Paginated read of the predictions table |

`GET /pipeline/predict/results` accepts `page` (>= 1), `page_size` (1-1000) and the
optional comma-separated filters `opera`, `tipovuelo` and `mes`
(e.g. `?opera=Grupo+LATAM,Sky+Airline&mes=7,12`). It returns
`total_predictions` (rows matching the filters), `predictions`, `page` and
`page_size`. Each prediction has `OPERA`, `TIPOVUELO`, `MES` and `predicted_delay`.

Example `POST /pipeline/train` response:

```json
{
  "model_display_name": "delay-classifier",
  "version": "c3ecad3b5bb8",
  "pipeline_job_id": "mle-training-hvgdq",
  "metrics": {"recall_delayed": 0.69, "precision_delayed": 0.25, "f1_delayed": 0.36,
              "n_train": 45698, "n_validation": 22508}
}
```

`pipeline_job_id` is the short Cloud Run execution name (not the full resource path,
which would expose the project ID through a public endpoint).

### Errors

| Case | Status |
|---|---|
| `train` and `raw_flights` is empty | `422` |
| `predict` and no model has been trained yet | `422` |
| `mes` is not a list of integers between 1 and 12 | `422` |
| A pipeline run fails | `500` with `{"error": ..., "details": ...}` |

### How it works

- **GCP mode:** the API runs the Cloud Run Job through the Cloud Run client library and
  blocks until the execution finishes (up to 840 s; the service request timeout is
  900 s). Version and metrics come from the `metadata.json` written by the training
  job, so the response describes the model that was actually trained. Predictions are
  read from BigQuery with parameterised queries (no string interpolation of filters).
- **Local mode** (`make run-api-local`): the same endpoints run the pipelines
  in-process and read `artifacts/predictions.csv`, so the whole system can be tried
  without GCP.

### Design decisions

- The train and predict endpoints are plain `def`, not `async def`. They block while a
  job runs, so FastAPI executes them in worker threads and `/health` stays responsive.
- Results are cached for 30 seconds (and cleared after every `POST /pipeline/predict`).
  The table only changes when the serving job runs, so repeated identical reads do not
  hit BigQuery.
- Reading results before the first serving run returns an empty page instead of an
  error: the serving job creates the predictions table on its first run.

### Deployment

```bash
./infra/deploy_api.sh            # MIN_INSTANCES=1 keeps one instance warm
```

Builds the image on Cloud Build, deploys the service with the single service account
and public access, and prints the URL. The service receives the project, buckets,
dataset and table names as environment variables; nothing is hardcoded.

### Tests

```bash
make api-test                                          # 14 passed
make stress-test STRESS_URL=<API_URL>                  # against the deployed service
```

Stress test (Locust, 100 users, 60 s, deployed service):

| Metric | Result |
|---|---|
| Requests | 13,633 |
| Failures | 0 (0.00%) |
| Median / P95 / P99 | 110 ms / 220 ms / 510 ms |
| Throughput | ~229 req/s |

The maximum (about 2.1 s) happens while Cloud Run starts and scales instances at the
beginning of the test.

## Part VI: Infrastructure & CI/CD

### Infrastructure from scratch

`infra/bootstrap.sh` provisions everything in a fresh GCP project (APIs, service
account, buckets, BigQuery, Artifact Registry) and, since this part, **Workload
Identity Federation** for GitHub Actions. It is idempotent and takes the project from
`PROJECT_ID` or `gcloud config`; the repository allowed to deploy is read from the
`origin` remote (or `GITHUB_REPOSITORY=owner/repo`).

```bash
./infra/bootstrap.sh       # infrastructure + Workload Identity Federation
./infra/deploy_jobs.sh training && ./infra/deploy_jobs.sh serving
./infra/deploy_api.sh      # the same scripts the CD workflow runs
```

Terraform is not provided: `bootstrap.sh` is the single source of truth for the
infrastructure.

### Continuous Integration (`.github/workflows/ci.yml`)

**Triggers:** push to `develop`, pull requests to `main` and `develop`, and it is also
called by the CD workflow (so a push to `main` is tested once, right before deploying).

| Job | What it does |
|---|---|
| `test` | Installs dependencies with `uv` (cached), runs `ruff` on `challenge/`, then `make model-test`, `make pipelines-test` and `make api-test`; uploads the coverage and JUnit reports as an artifact |
| `docker-build` | Builds `Dockerfile.training`, `Dockerfile.serving` and `Dockerfile.api` in parallel (nothing is pushed), so a broken image is caught before merging |

The notebook is excluded from lint: it is the Data Scientist's exploratory work and is
not part of the deployed code.

### Continuous Delivery (`.github/workflows/cd.yml`)

**Triggers:** push to `main` (and manual `workflow_dispatch`). Runs never overlap.
Changes that only touch `docs/` or Markdown files do not trigger a deployment.

1. `ci`: the CI workflow must pass first; a red build never reaches production.
2. `deploy-jobs`: in parallel for `training` and `serving`, builds the image on Cloud
   Build, pushes it to Artifact Registry and deploys the Cloud Run Job.
3. `deploy-api`: after the jobs, builds and deploys the API service, then smoke-tests
   `GET /health` on the deployed URL.

The workflow runs the same `infra/deploy_*.sh` scripts used by hand, so a deployment
from the pipeline and one from a laptop behave identically.

### Authentication: Workload Identity Federation

No service account key exists. GitHub issues a short-lived OIDC token per run and GCP
exchanges it for credentials of the single challenge service account. The provider has
an attribute condition that accepts tokens **only from this repository**, so no other
repository can impersonate the account.

### GitHub configuration

Repository **variables** (not secrets, there is nothing secret to store), printed at the
end of `bootstrap.sh`:

| Variable | Value |
|---|---|
| `GCP_PROJECT_ID` | GCP project ID |
| `GCP_REGION` | e.g. `us-central1` |
| `GCP_SERVICE_ACCOUNT` | the challenge service account email |
| `GCP_WORKLOAD_IDENTITY_PROVIDER` | full provider resource name |

### Verification of the first deployment

The first run of the CD workflow (merge of `develop` into `main`) completed successfully
and deployed the whole system:

| Job | Result |
|---|---|
| Tests (lint and unit tests) | passed in 40 s |
| Image builds (training, serving, api) | passed, about 3 to 4 minutes each, in parallel |
| Deploy `serving` job / `training` job | passed, deployed in parallel |
| Deploy API service (with `/health` smoke test) | passed |
| Whole run | about 15 minutes |

Checks run afterwards against the service that the CD deployed:

| Check | Result |
|---|---|
| `GET /health` | `200 {"status": "ok"}` |
| `POST /pipeline/train` | `200`, new version with recall 0.69 and F1 0.36 (about 3.5 minutes) |
| `POST /pipeline/predict` | `200`, 100 predictions in total, first 10 returned |
| `GET /pipeline/predict/results?opera=Grupo+LATAM,Sky+Airline&mes=7,12` | `200`, 1 matching row |
| `GET /pipeline/predict/results?mes=abc` | `422` |
| `make stress-test` (100 users, 60 s) | 13,633 requests, 0 failures, exit code 0 |

The CI/CD runs report a few annotations: warnings that the GitHub-provided actions
(`actions/checkout@v4`, `astral-sh/setup-uv@v5`, `docker/*`) still target Node.js 20 and
run on Node.js 24, and that `ubuntu-latest` will move to a newer image. None of them
affects the result.

### Workflow location

GitHub only runs workflows stored in `.github/workflows/`, so the real `ci.yml` and
`cd.yml` live there. The empty `workflows/` folder at the repository root, part of the
original challenge layout, is left untouched.

## Conclusions

### Decisions worth highlighting

- **Class balancing decides model quality.** Without `scale_pos_weight` both candidate
  models predict almost only "no delay" (recall 0.01); with it recall reaches 0.69.
  XGBoost and Logistic Regression perform the same, so XGBoost was kept for its native
  feature importance.
- **I/O is injected, not hardcoded.** `DelayModel` receives a reader and an artifact
  store, so the same code runs locally, on GCS and on BigQuery, and every connector is
  unit-tested with mocks.
- **Jobs for batch work, a service for control.** Training and serving are finite tasks,
  so they are Cloud Run Jobs; the API only orchestrates them and reads results.
- **One service account, no keys.** Deployments, jobs, builds and CD all use the same
  identity; GitHub reaches it through Workload Identity Federation limited to this
  repository.
- **Reproducible infrastructure.** `bootstrap.sh` is idempotent and builds everything in a
  fresh project; the same `deploy_*.sh` scripts are used by hand and by the CD.
- **No secrets or project identifiers in the repository.** Names are derived at run time
  and the CD reads its configuration from repository variables.

### Known limitations

- The API is public and unauthenticated, as the challenge requires for evaluation. In
  production it would sit behind IAM or an API gateway, because `POST /pipeline/train`
  starts a billable job.
- `train` and `predict` are synchronous and take from about 1 to 3.5 minutes (container cold start plus
  the job), which can exceed the timeout of some clients. Starting the job and polling a
  status endpoint would be more robust.
- Concurrent training runs would race on `latest.txt`. A lock or a registry with promotion
  would be needed beyond this scope.
- The model uses only the top 10 features (the brief did not ask for improvements); there
  is no drift monitoring or scheduled retraining.
- Terraform is not provided; `bootstrap.sh` covers the infrastructure.
- `test_model_predict` relies on `test_model_fit` running first (see Part I).
