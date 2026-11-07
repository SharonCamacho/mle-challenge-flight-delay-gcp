"""Artifact-store protocol and local/GCS filesystem implementations."""

from __future__ import annotations

import io
from typing import Any

import joblib
import pandas as pd
from google.cloud import storage

from challenge.config import get_settings
from challenge.connectors import bigquery as bq_connector

_MODEL_FILENAME = "model.joblib"
_LATEST_FILENAME = "latest.txt"


class GCSArtifactStore:
    """Save and load model artifacts on Google Cloud Storage.

    The bucket name is read from ``Settings.gcp_bucket_artifacts`` at call time.

    Layout::

        gs://<bucket>/
            <run_id>/model.joblib
            latest.txt           ← contains the most-recent run_id
    """

    def _bucket_name(self) -> str:
        return get_settings().gcp_bucket_artifacts

    def save(self, model: Any, run_id: str) -> str:
        """Serialize and upload model to GCS; update latest.txt."""
        bucket_name = self._bucket_name()
        bucket = storage.Client().bucket(bucket_name)

        buffer = io.BytesIO()
        joblib.dump(model._model, buffer)
        object_name = f"{run_id}/{_MODEL_FILENAME}"
        bucket.blob(object_name).upload_from_string(buffer.getvalue())
        bucket.blob(_LATEST_FILENAME).upload_from_string(run_id)
        return f"gs://{bucket_name}/{object_name}"

    def load(self, model: Any, run_id: str | None) -> None:
        """Download and deserialize model from GCS into model._model."""
        bucket = storage.Client().bucket(self._bucket_name())

        if run_id is None:
            latest = bucket.blob(_LATEST_FILENAME)
            if not latest.exists():
                msg = f"{_LATEST_FILENAME} not found in gs://{self._bucket_name()}"
                raise FileNotFoundError(msg)
            run_id = latest.download_as_text().strip()

        data = bucket.blob(f"{run_id}/{_MODEL_FILENAME}").download_as_bytes()
        model._model = joblib.load(io.BytesIO(data))


class GCSCSVClient:
    """Read flight data as a CSV object from the GCS input bucket.

    Predictions are written to BigQuery (not GCS) by delegating to an
    internal ``BigQueryClient`` — only the read side bypasses BigQuery.
    """

    def __init__(self, blob_name: str, _bq_writer: Any | None = None) -> None:
        """Initialise with the input-bucket object name and an optional injected writer."""
        self._blob_name = blob_name
        self._bq_writer = _bq_writer

    def read(self) -> pd.DataFrame:
        """Download and parse the CSV object from the configured input bucket."""
        bucket = storage.Client().bucket(get_settings().gcp_bucket_input)
        data = bucket.blob(self._blob_name).download_as_bytes()
        return pd.read_csv(io.BytesIO(data))

    def write(self, predictions: list[int], identifiers: pd.DataFrame) -> None:
        """Write predictions to the configured BigQuery predictions table."""
        writer = self._bq_writer
        if writer is None:
            # Resolved at call time: the BigQuery client is only built when writing.
            writer = bq_connector.BigQueryClient()
        writer.write(predictions, identifiers)
