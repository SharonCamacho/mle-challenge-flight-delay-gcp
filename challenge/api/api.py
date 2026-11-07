"""Pipeline control FastAPI — triggers Cloud Run Job training/serving pipelines."""

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from google.api_core.exceptions import NotFound
from google.cloud import bigquery, run_v2, storage

from challenge import serving, training
from challenge.api.utils import parse_month_list, parse_str_list
from challenge.config import get_settings
from challenge.connectors.local import LocalCSVClient

logger = logging.getLogger(__name__)

MODEL_DISPLAY_NAME = "delay-classifier"
PREDICT_PREVIEW_SIZE = 10
JOB_TIMEOUT_SECONDS = 840  # below the Cloud Run request timeout set at deploy time
CACHE_TTL_SECONDS = 30

# pipeline name -> (env var with the Cloud Run Job name, default job name)
_JOBS = {
    "training": ("TRAINING_JOB_NAME", "mle-training"),
    "serving": ("SERVING_JOB_NAME", "mle-serving"),
}

# Results only change when the serving job runs, so identical queries are cached
# briefly (protects BigQuery under load); the cache is cleared after each predict.
_cache: dict[tuple, tuple[float, dict]] = {}
_cache_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan — placeholder for startup/shutdown logic."""
    yield


app = FastAPI(lifespan=lifespan)


### Endpoints ###


@app.get("/health", status_code=200)
async def get_health() -> dict:
    """Return liveness status."""
    return {"status": "ok"}


# The pipeline endpoints are plain ``def`` on purpose: they block while a job runs,
# so FastAPI executes them in a worker thread and /health stays responsive.


@app.post("/pipeline/train", status_code=200)
def post_pipeline_train() -> dict:
    """Trigger the training Cloud Run Job and return model metadata."""
    if _check_raw_flights() == 0:
        raise HTTPException(
            status_code=422, detail="raw_flights table is empty: nothing to train on"
        )

    job = _run_pipeline("training")
    metadata = _read_model_metadata()
    return {
        "model_display_name": MODEL_DISPLAY_NAME,
        "version": metadata.get("version"),
        "pipeline_job_id": _execution_id(job),
        "metrics": metadata.get("metrics", {}),
    }


@app.post("/pipeline/predict", status_code=200)
def post_pipeline_predict() -> dict:
    """Trigger the serving Cloud Run Job and return first 10 predictions."""
    if not _check_model_exists():
        raise HTTPException(
            status_code=422,
            detail="no trained model found: call POST /pipeline/train first",
        )

    job = _run_pipeline("serving")
    _clear_cache()
    result = _query_predictions(1, PREDICT_PREVIEW_SIZE, None, None, None)
    return {"pipeline_job_id": _execution_id(job), **result}


@app.get("/pipeline/predict/results", status_code=200)
def get_prediction_results(
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=1000),
    opera: str | None = None,
    tipovuelo: str | None = None,
    mes: str | None = None,
) -> dict:
    """Return a paginated page of predictions, optionally filtered by OPERA/TIPOVUELO/MES."""
    try:
        months = parse_month_list(mes)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    result = _query_predictions(
        page, page_size, parse_str_list(opera), parse_str_list(tipovuelo), months
    )
    return {**result, "page": page, "page_size": page_size}


### Pipeline execution ###


def _run_pipeline(pipeline: str) -> Any:
    """Run a pipeline synchronously, mapping any failure to an HTTP 500."""
    try:
        return _submit_and_wait(pipeline)
    except Exception as error:
        logger.exception("%s pipeline failed", pipeline)
        raise HTTPException(
            status_code=500,
            detail={"error": f"{pipeline} pipeline failed", "details": str(error)},
        ) from error


def _execution_id(job: Any) -> str:
    """Return the short execution name (e.g. ``mle-training-hvgdq``).

    The full Cloud Run resource path embeds the GCP project ID, which this public
    API should not expose.
    """
    return str(job.name).rsplit("/", 1)[-1]


def _submit_and_wait(pipeline: str) -> Any:
    """Run the ``training`` or ``serving`` pipeline and wait until it finishes.

    In ``gcp`` mode this executes the Cloud Run Job and blocks on the operation;
    in ``local`` mode it runs the pipeline in-process.
    """
    settings = get_settings()

    if settings.deployment_mode != "gcp":
        {"training": training, "serving": serving}[pipeline].main()
        return SimpleNamespace(name=f"local-{pipeline}")

    env_var, default = _JOBS[pipeline]
    job_name = os.environ.get(env_var, default)
    path = f"projects/{settings.gcp_project_id}/locations/{settings.gcp_region}/jobs/{job_name}"

    operation = run_v2.JobsClient().run_job(request=run_v2.RunJobRequest(name=path))
    execution = operation.result(timeout=JOB_TIMEOUT_SECONDS)

    if execution.failed_count or execution.succeeded_count < execution.task_count:
        msg = f"Cloud Run Job '{job_name}' did not succeed (execution {execution.name})"
        raise RuntimeError(msg)
    return execution


### Data access ###


def _check_raw_flights() -> int:
    """Return the number of rows available for training."""
    settings = get_settings()
    if settings.deployment_mode == "gcp":
        table = f"{settings.gcp_project_id}.{settings.bq_dataset}.{settings.bq_raw_table}"
        client = bigquery.Client(project=settings.gcp_project_id)
        rows = client.query(f"SELECT COUNT(*) AS n FROM `{table}`").result()
        return int(next(iter(rows))["n"])
    return len(LocalCSVClient("data.csv").read())


def _check_model_exists() -> bool:
    """Return True when a trained model is available for serving."""
    settings = get_settings()
    if settings.deployment_mode == "gcp":
        client = storage.Client(project=settings.gcp_project_id)
        return client.bucket(settings.gcp_bucket_artifacts).blob("latest.txt").exists()
    return (Path(settings.artifacts_dir) / "latest.txt").is_file()


def _read_model_metadata() -> dict:
    """Return ``metadata.json`` (version + metrics) of the latest trained model.

    Strict in ``gcp`` mode (a successful training must leave metadata behind);
    lenient locally, where an empty dict is returned if nothing is stored.
    """
    settings = get_settings()

    if settings.deployment_mode == "gcp":
        bucket = storage.Client(project=settings.gcp_project_id).bucket(
            settings.gcp_bucket_artifacts
        )
        run_id = bucket.blob("latest.txt").download_as_text().strip()
        return json.loads(bucket.blob(f"{run_id}/metadata.json").download_as_text())

    root = Path(settings.artifacts_dir)
    try:
        run_id = (root / "latest.txt").read_text().strip()
        return json.loads((root / run_id / "metadata.json").read_text())
    except FileNotFoundError:
        return {}


def _clear_cache() -> None:
    with _cache_lock:
        _cache.clear()


def _query_predictions(
    page: int,
    page_size: int,
    opera: list[str] | None,
    tipovuelo: list[str] | None,
    mes: list[int] | None,
) -> dict:
    """Return one page of predictions plus the total number of matching rows."""
    key = (page, page_size, tuple(opera or ()), tuple(tipovuelo or ()), tuple(mes or ()))
    now = time.monotonic()
    with _cache_lock:
        cached = _cache.get(key)
    if cached and now - cached[0] < CACHE_TTL_SECONDS:
        return cached[1]

    if get_settings().deployment_mode == "gcp":
        result = _query_bigquery(page, page_size, opera, tipovuelo, mes)
    else:
        result = _query_local(page, page_size, opera, tipovuelo, mes)

    with _cache_lock:
        _cache[key] = (now, result)
    return result


def _query_bigquery(
    page: int,
    page_size: int,
    opera: list[str] | None,
    tipovuelo: list[str] | None,
    mes: list[int] | None,
) -> dict:
    settings = get_settings()
    table = f"`{settings.gcp_project_id}.{settings.bq_dataset}.{settings.bq_predictions_table}`"

    clauses: list[str] = []
    params: list[bigquery.ArrayQueryParameter] = []
    for column, name, values, kind in (
        ("OPERA", "opera", opera, "STRING"),
        ("TIPOVUELO", "tipovuelo", tipovuelo, "STRING"),
        ("MES", "mes", mes, "INT64"),
    ):
        if values:
            clauses.append(f"{column} IN UNNEST(@{name})")
            params.append(bigquery.ArrayQueryParameter(name, kind, values))
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    client = bigquery.Client(project=settings.gcp_project_id)
    try:
        total = next(
            iter(
                client.query(
                    f"SELECT COUNT(*) AS n FROM {table} {where}",
                    job_config=bigquery.QueryJobConfig(query_parameters=params),
                ).result()
            )
        )["n"]

        page_params = [
            *params,
            bigquery.ScalarQueryParameter("limit", "INT64", page_size),
            bigquery.ScalarQueryParameter("offset", "INT64", (page - 1) * page_size),
        ]
        rows = client.query(
            f"SELECT OPERA, TIPOVUELO, MES, prediction AS predicted_delay FROM {table} {where} "
            "ORDER BY OPERA, TIPOVUELO, MES, prediction LIMIT @limit OFFSET @offset",
            job_config=bigquery.QueryJobConfig(query_parameters=page_params),
        ).result()
    except NotFound:
        # No predictions yet: the serving pipeline creates the table on its first run.
        return {"total_predictions": 0, "predictions": []}

    predictions = [
        {
            "OPERA": row["OPERA"],
            "TIPOVUELO": row["TIPOVUELO"],
            "MES": int(row["MES"]),
            "predicted_delay": int(row["predicted_delay"]),
        }
        for row in rows
    ]
    return {"total_predictions": int(total), "predictions": predictions}


def _query_local(
    page: int,
    page_size: int,
    opera: list[str] | None,
    tipovuelo: list[str] | None,
    mes: list[int] | None,
) -> dict:
    path = Path(get_settings().artifacts_dir) / "predictions.csv"
    if not path.is_file():
        return {"total_predictions": 0, "predictions": []}

    frame = pd.read_csv(path).rename(columns={"prediction": "predicted_delay"})
    if opera:
        frame = frame[frame["OPERA"].isin(opera)]
    if tipovuelo:
        frame = frame[frame["TIPOVUELO"].isin(tipovuelo)]
    if mes:
        frame = frame[frame["MES"].isin(mes)]

    start = (page - 1) * page_size
    window = frame.iloc[start : start + page_size]
    return {
        "total_predictions": len(frame),
        "predictions": window.to_dict("records"),
    }
