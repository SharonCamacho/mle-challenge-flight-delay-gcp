# Challenge: Flight Delay Prediction

A machine learning solution for predicting flight delays, featuring a modular architecture, configurable execution environments, and integrated support for local and GCP-based workflows.

## Project Overview

This project implements an end-to-end flight delay prediction workflow, covering data preprocessing, model training, artifact persistence, and prediction.

The solution supports both local execution and GCP integration, with interchangeable data and artifact storage backends.

## Setup

Requirements: Python 3.12 (managed by `uv`) and [`uv`](https://docs.astral.sh/uv/).

```bash
make install       # uv sync --all-extras
make model-test    # Part I tests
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
