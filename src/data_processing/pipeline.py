"""End-to-end Data Processing Layer pipeline (Loader -> Cleaning -> Validation -> Storage)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.storage import StorageManager

from .cleaner import clean_nndss_data
from .loader import CsvSource, load_nndss_csv
from .validator import ValidationReport, validate_nndss_data


class DataProcessingPipeline:
    """Orchestrates Layer 1: Data Loader -> Data Cleaning -> Data Validation -> Processed Dataset."""

    def __init__(self, storage_manager: StorageManager | None = None) -> None:
        self.storage = storage_manager or StorageManager()

    def run(
        self,
        source: CsvSource,
        persist_csv: bool = True,
        dataset_label: str = "nndss_processed",
    ) -> tuple[pd.DataFrame, ValidationReport, Path | None]:
        """Execute the full Data Processing Layer pipeline.

        Args:
            source: Path or uploaded file buffer containing the NNDSS Weekly CSV.
            persist_csv: Whether to persist the processed dataset to the Storage Layer.
            dataset_label: Filename prefix for the saved processed CSV.

        Returns:
            Tuple of (processed_df, validation_report, saved_csv_path).
        """
        raw_df = load_nndss_csv(source)
        cleaned_df = clean_nndss_data(raw_df)
        processed_df, validation_report = validate_nndss_data(cleaned_df)

        saved_path: Path | None = None
        if persist_csv and validation_report.is_valid:
            saved_path = self.storage.save_processed_csv(processed_df, prefix=dataset_label)

        return processed_df, validation_report, saved_path
