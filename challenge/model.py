from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import xgboost as xgb

from challenge.connectors.local import LocalArtifactStore, LocalCSVClient
from challenge.connectors.protocols import (
    ArtifactStore,
    DataReader,
)

# Top 10 features by importance (XGBoost feature importance from the DS notebook).
# Reducing to these does not hurt model quality, and it fixes the serving schema.
TOP_10_FEATURES = [
    "OPERA_Latin American Wings",
    "MES_7",
    "MES_10",
    "OPERA_Grupo LATAM",
    "MES_12",
    "TIPOVUELO_I",
    "MES_4",
    "MES_11",
    "OPERA_Sky Airline",
    "OPERA_Copa Air",
]

# A flight is delayed when it departs more than this many minutes after schedule.
DELAY_THRESHOLD_MINUTES = 15
TARGET_COLUMN = "delay"
_LOCAL_CHECKPOINT_RUN_ID = "local-checkpoint"


class BaseDelayModel(ABC):
    """Abstract interface — defines the obligatory ML contract.

    Subclasses must implement preprocess, fit, and predict.
    Attempting to instantiate DelayModel without all three raises TypeError.
    """

    def __init__(self) -> None:
        self._model = None  # fitted XGBClassifier, populated by fit()

    @abstractmethod
    def preprocess(
        self,
        data: pd.DataFrame,
        target_column: str | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame] | pd.DataFrame:
        """Prepare raw data for training or inference.

        Parameters
        ----------
        data : pd.DataFrame
            Raw flight records with columns needed for training and/or inference.
        target_column : str, optional
            Name of the target column to return (e.g. "delay").

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            Features and target DataFrames when target_column is provided.
        pd.DataFrame
            Features DataFrame only when target_column is None.
        """

    @abstractmethod
    def fit(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        """Train the selected model.

        Parameters
        ----------
        features : pd.DataFrame
            Preprocessed feature matrix (columns = FEATURES_COLS).
        target : pd.DataFrame
            Binary delay labels (column = "delay").
        """

    @abstractmethod
    def predict(self, features: pd.DataFrame) -> list[int]:
        """Return binary delay predictions for each row in features.

        Parameters
        ----------
        features : pd.DataFrame
            Preprocessed feature matrix (columns = FEATURES_COLS).

        Returns
        -------
        list[int]
            0 (no delay) or 1 (delayed) for each input row.
        """


class GCPModelMixin:
    """Optional GCP I/O operations with injectable client support.

    Accepts ``reader`` and ``store`` keyword arguments so local and GCP
    implementations can be swapped without changing the step-function signatures.
    Defaults to ``LocalCSVReader`` and ``LocalArtifactStore`` for zero-credential
    local operation.
    """

    def __init__(
        self,
        reader: DataReader | None = None,
        store: ArtifactStore | None = None,
    ) -> None:
        """Initialise with optional injectable clients.

        Parameters
        ----------
        reader : DataReader, optional
            Data-loading client; defaults to ``LocalCSVReader()``.
        store : ArtifactStore, optional
            Artifact-persistence client; defaults to ``LocalArtifactStore()``.
        """
        super().__init__()
        self._reader = reader if reader is not None else LocalCSVClient()
        self._store = store if store is not None else LocalArtifactStore()

    def load_data(self, project: str = "", bq_dataset: str = "") -> pd.DataFrame:
        """Load raw flight data via the injected DataReader.

        Parameters
        ----------
        project : str
            GCP project ID (unused in local mode; accepted for API compatibility).
        bq_dataset : str
            BigQuery dataset name (unused in local mode; accepted for API compatibility).

        Returns
        -------
        pd.DataFrame
            Raw flight records ready to pass to preprocess().
        """
        return self._reader.read()

    def save(self, bucket: str = "", run_id: str = "") -> str:
        """Persist the fitted model via the injected ArtifactStore.

        Parameters
        ----------
        bucket : str
            GCS bucket name (unused in local mode; accepted for API compatibility).
        run_id : str
            Unique identifier for this training run.

        Returns
        -------
        str
            Path or URI of the saved artifact.
        """
        return self._store.save(self, run_id)

    def load(self, bucket: str = "", run_id: str | None = None) -> None:
        """Restore a model via the injected ArtifactStore.

        Parameters
        ----------
        bucket : str
            GCS bucket name (unused in local mode; accepted for API compatibility).
        run_id : str, optional
            Specific run to load; latest artifact when omitted.
        """
        self._store.load(self, run_id)


class DelayModel(GCPModelMixin, BaseDelayModel):
    """Concrete class to implement for the challenge.

    Required ML methods are declared abstract in BaseDelayModel — omitting
    any of them raises TypeError at instantiation time.

    GCP I/O methods from GCPModelMixin are optional: implement them to
    connect preprocess/fit/predict to BigQuery and Cloud Storage.
    """

    def preprocess(
        self,
        data: pd.DataFrame,
        target_column: str | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame] | pd.DataFrame:
        """Prepare raw data for training or inference.

        One-hot encodes ``OPERA``, ``TIPOVUELO`` and ``MES`` and keeps only the
        top 10 features, in a fixed order. Columns absent from ``data`` (e.g. an
        airline that is not in a small serving batch) are filled with 0, so
        training and serving always share the same feature schema.

        The input DataFrame is never modified.
        """
        features = pd.concat(
            [
                pd.get_dummies(data["OPERA"], prefix="OPERA"),
                pd.get_dummies(data["TIPOVUELO"], prefix="TIPOVUELO"),
                pd.get_dummies(data["MES"], prefix="MES"),
            ],
            axis=1,
        )
        features = features.reindex(columns=TOP_10_FEATURES, fill_value=0).astype(int)

        if target_column is None:
            return features

        if target_column not in data.columns:
            if target_column != TARGET_COLUMN:
                msg = f"Cannot derive target column '{target_column}'"
                raise ValueError(msg)
            data = data.assign(delay=self._compute_delay(data))
        return features, data[[target_column]]

    def fit(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        """Train model with class-imbalance weighting.

        ``scale_pos_weight`` (negatives / positives) compensates for the ~81/19
        class imbalance, which is what lets the model reach the minimum recall
        on the delayed class.
        """
        labels = target.iloc[:, 0]
        n_negative = int((labels == 0).sum())
        n_positive = int((labels == 1).sum())
        if n_positive == 0:
            msg = "Target has no delayed (1) samples; cannot train the model"
            raise ValueError(msg)

        self._model = xgb.XGBClassifier(
            random_state=1,
            learning_rate=0.01,
            scale_pos_weight=n_negative / n_positive,
        )
        self._model.fit(features, labels)

        # Local runs checkpoint the model so a fresh process can call predict()
        # without retraining. With a remote store (GCS) the training pipeline
        # persists explicitly through save(), so nothing extra is written here.
        if isinstance(self._store, LocalArtifactStore):
            self._store.save(self, _LOCAL_CHECKPOINT_RUN_ID)

    def predict(self, features: pd.DataFrame) -> list[int]:
        """Return binary delay predictions.

        If no model is in memory, the latest stored artifact is loaded first.
        Raises ``RuntimeError`` when there is nothing to load (untrained model).
        """
        if self._model is None:
            try:
                self.load()
            except FileNotFoundError as error:
                msg = "Model is not trained: call fit() or load() before predict()"
                raise RuntimeError(msg) from error
        return [int(prediction) for prediction in self._model.predict(features)]

    @staticmethod
    def _compute_delay(data: pd.DataFrame) -> np.ndarray:
        """Return 1 where the operated time exceeds the scheduled one by >15 min."""
        scheduled = pd.to_datetime(data["Fecha-I"])
        operated = pd.to_datetime(data["Fecha-O"])
        min_diff = (operated - scheduled).dt.total_seconds() / 60
        return np.where(min_diff > DELAY_THRESHOLD_MINUTES, 1, 0)
