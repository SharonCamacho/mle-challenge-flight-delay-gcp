"""Cloud Run Job entry point for model training."""

import json
import logging
import sys
import uuid
from pathlib import Path

import pandas as pd
from google.cloud import storage
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from challenge.config import get_settings
from challenge.connectors import gcs as gcs_connector
from challenge.connectors.bigquery import BigQueryClient
from challenge.connectors.local import LocalCSVClient
from challenge.model import DelayModel

logger = logging.getLogger(__name__)

TRAINING_DATA_FILENAME = "data.csv"
METADATA_FILENAME = "metadata.json"
VALIDATION_SIZE = 0.33
RANDOM_STATE = 42


### Pipeline steps ###


def step_load_data(model: DelayModel, project: str, bq_dataset: str) -> pd.DataFrame:
    """Load the raw training flights through the model's configured reader."""
    data = model.load_data(project=project, bq_dataset=bq_dataset)
    logger.info("Loaded %d raw rows", len(data))
    return data


def step_preprocess(
    model: DelayModel, data: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the feature matrix and the ``delay`` target."""
    features, target = model.preprocess(data, target_column="delay")
    logger.info(
        "Preprocessed %d rows, %.1f%% delayed", len(features), 100 * target["delay"].mean()
    )
    return features, target


def step_train(
    model: DelayModel, features: pd.DataFrame, target: pd.DataFrame
) -> dict[str, float | int]:
    """Fit the model on a training split and return metrics on a held-out split.

    The persisted model is the one that was evaluated, so the reported metrics
    describe exactly the artifact that gets saved.
    """
    x_train, x_valid, y_train, y_valid = train_test_split(
        features,
        target,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    model.fit(x_train, y_train)

    expected = y_valid["delay"]
    predicted = model.predict(x_valid)
    metrics = {
        "recall_delayed": float(recall_score(expected, predicted, zero_division=0)),
        "precision_delayed": float(precision_score(expected, predicted, zero_division=0)),
        "f1_delayed": float(f1_score(expected, predicted, zero_division=0)),
        "n_train": len(x_train),
        "n_validation": len(x_valid),
    }
    logger.info("Validation metrics: %s", metrics)
    return metrics


def step_save(
    model: DelayModel,
    bucket: str,
    run_id: str,
    metrics: dict[str, float | int] | None = None,
) -> str:
    """Persist the model and a ``metadata.json`` (version + metrics) next to it."""
    uri = model.save(bucket=bucket, run_id=run_id)
    _write_metadata(uri, {"version": run_id, "metrics": metrics or {}})
    logger.info("Model saved to %s", uri)
    return uri


def _write_metadata(model_uri: str, metadata: dict) -> None:
    """Write ``metadata.json`` in the same location as the model artifact."""
    metadata_uri = model_uri.rsplit("/", 1)[0] + "/" + METADATA_FILENAME
    payload = json.dumps(metadata, indent=2)

    if metadata_uri.startswith("gs://"):
        bucket_name, _, blob_name = metadata_uri.removeprefix("gs://").partition("/")
        storage.Client().bucket(bucket_name).blob(blob_name).upload_from_string(
            payload, content_type="application/json"
        )
    else:
        Path(metadata_uri).write_text(payload)


def main() -> str:
    """Orchestrate the full training pipeline."""
    settings = get_settings()
    run_id = uuid.uuid4().hex[:12]
    logger.info("Starting training run %s (mode=%s)", run_id, settings.deployment_mode)

    if settings.deployment_mode == "gcp":
        model = DelayModel(
            reader=BigQueryClient(), store=gcs_connector.GCSArtifactStore()
        )
    else:
        model = DelayModel(reader=LocalCSVClient(TRAINING_DATA_FILENAME))

    data = step_load_data(model, settings.gcp_project_id, settings.bq_dataset)
    features, target = step_preprocess(model, data)
    metrics = step_train(model, features, target)
    return step_save(model, settings.gcp_bucket_artifacts, run_id, metrics)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    try:
        main()
    except Exception:
        logger.exception("Training job failed")
        sys.exit(1)
