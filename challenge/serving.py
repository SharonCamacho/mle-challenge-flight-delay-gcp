"""Cloud Run Job entry point for model serving."""

import logging
import sys

import pandas as pd

from challenge.config import Settings, get_settings
from challenge.connectors import gcs as gcs_connector
from challenge.connectors.local import LocalArtifactStore, LocalCSVClient
from challenge.model import DelayModel

logger = logging.getLogger(__name__)

SERVING_DATA_FILENAME = "serving_input.csv"
IDENTIFIER_COLUMNS = ["OPERA", "TIPOVUELO", "MES"]


### Pipeline steps ###


def step_load_model(settings: Settings) -> DelayModel:
    """Load the most recent trained model from the artifact store."""
    store = (
        gcs_connector.GCSArtifactStore()
        if settings.deployment_mode == "gcp"
        else LocalArtifactStore()
    )
    model = DelayModel(store=store)
    model.load(bucket=settings.gcp_bucket_artifacts)
    logger.info("Model loaded (mode=%s)", settings.deployment_mode)
    return model


def step_load_data(reader: LocalCSVClient | gcs_connector.GCSCSVClient) -> pd.DataFrame:
    """Read the flights to score."""
    data = reader.read()
    logger.info("Loaded %d flights to score", len(data))
    return data


def step_preprocess(model: DelayModel, data: pd.DataFrame) -> pd.DataFrame:
    """Build the feature matrix (no target at serving time)."""
    return model.preprocess(data)


def step_predict(model: DelayModel, features: pd.DataFrame) -> list[int]:
    """Return one 0/1 delay prediction per row of ``features``."""
    predictions = list(model.predict(features))
    logger.info(
        "Predicted %d flights (%d delayed)", len(predictions), sum(predictions)
    )
    return predictions


def main() -> str:
    """Orchestrate the full serving pipeline."""
    settings = get_settings()
    logger.info("Starting serving run (mode=%s)", settings.deployment_mode)

    if settings.deployment_mode == "gcp":
        reader = gcs_connector.GCSCSVClient(SERVING_DATA_FILENAME)
        destination = (
            f"{settings.gcp_project_id}.{settings.bq_dataset}"
            f".{settings.bq_predictions_table}"
        )
    else:
        reader = LocalCSVClient(SERVING_DATA_FILENAME)
        destination = f"{settings.artifacts_dir}/predictions.csv"

    model = step_load_model(settings)
    data = step_load_data(reader)
    features = step_preprocess(model, data)
    predictions = step_predict(model, features)

    reader.write(predictions, data[IDENTIFIER_COLUMNS])
    logger.info("Predictions written to %s", destination)
    return destination


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    try:
        main()
    except Exception:
        logger.exception("Serving job failed")
        sys.exit(1)
