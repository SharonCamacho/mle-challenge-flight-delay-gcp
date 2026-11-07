"""Centralised, lazily-loaded configuration for the challenge package."""

import os
from dataclasses import dataclass
from functools import lru_cache

_LOCAL = "local"
_GCP = "gcp"


@dataclass(frozen=True)
class Settings:
    """All environment-variable configuration in one place."""

    deployment_mode: str
    data_dir: str
    artifacts_dir: str
    gcp_project_id: str
    gcp_region: str
    gcp_bucket_artifacts: str
    gcp_bucket_input: str
    bq_dataset: str
    bq_raw_table: str
    bq_predictions_table: str

    def __post_init__(self) -> None:
        """Validate required GCP vars when deployment_mode is 'gcp'."""
        if self.deployment_mode not in (_LOCAL, _GCP):
            msg = (
                f"DEPLOYMENT_MODE must be '{_LOCAL}' or '{_GCP}', "
                f"got '{self.deployment_mode}'"
            )
            raise ValueError(msg)

        if self.deployment_mode == _GCP:
            required = {
                "GCP_PROJECT_ID": self.gcp_project_id,
                "GCP_BUCKET_ARTIFACTS": self.gcp_bucket_artifacts,
                "BQ_DATASET": self.bq_dataset,
            }
            missing = [name for name, value in required.items() if not value]
            if missing:
                msg = (
                    "Missing required environment variables for "
                    f"DEPLOYMENT_MODE=gcp: {', '.join(missing)}"
                )
                raise ValueError(msg)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings read from environment variables."""
    env = os.environ.get
    return Settings(
        deployment_mode=env("DEPLOYMENT_MODE", _LOCAL),
        data_dir=env("DATA_DIR", "data"),
        artifacts_dir=env("ARTIFACTS_DIR", "artifacts"),
        gcp_project_id=env("GCP_PROJECT_ID", ""),
        gcp_region=env("GCP_REGION", "us-central1"),
        gcp_bucket_artifacts=env("GCP_BUCKET_ARTIFACTS", ""),
        gcp_bucket_input=env("GCP_BUCKET_INPUT", ""),
        bq_dataset=env("BQ_DATASET", "mle_challenge"),
        bq_raw_table=env("BQ_RAW_TABLE", "raw_flights"),
        bq_predictions_table=env("BQ_PREDICTIONS_TABLE", "predictions"),
    )


def clear_settings_cache() -> None:
    """Invalidate the cached settings — call in test teardown after patching env vars."""
    get_settings.cache_clear()
