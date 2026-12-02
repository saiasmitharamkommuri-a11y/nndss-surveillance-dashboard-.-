"""Unit and integration tests for the 4-layer NNDSS Multi-Agent Disease Surveillance system."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.generate_sample_data import generate_nndss_dataset
from src.agents import SurveillanceOrchestrator
from src.data_processing import DataProcessingPipeline, clean_nndss_data, validate_nndss_data
from src.storage import StorageManager


class TestNNDSSSurveillancePipeline(unittest.TestCase):
    """Tests covering Data Processing Layer, 5-Agent Intelligence Layer, and Storage Layer."""

    def test_data_cleaning_and_validation_handles_nndss_flags(self) -> None:
        raw = pd.DataFrame(
            {
                "Reporting Area": ["TEXAS", "TEXAS", "CALIFORNIA", "BAD_ROW"],
                "MMWR Year": ["2025", "2025", "2025", "not_a_year"],
                "MMWR Week": ["1", "2", "1", "99"],
                "Label": ["Pertussis", "Pertussis", "Pertussis", ""],
                "Current week": ["1,250", "-", "U", "10"],
                "Current week, flag": ["", "-", "U", ""],
                "Previous 52 weeks Max": ["900", "900", "50", "10"],
                "Cum 2025": ["1,250", "1,250", "0", "10"],
            }
        )
        cleaned = clean_nndss_data(raw)
        validated, report = validate_nndss_data(cleaned)

        self.assertTrue(report.is_valid)
        self.assertEqual(report.valid_rows, 3)
        self.assertEqual(report.dropped_rows, 1)
        self.assertEqual(
            validated.loc[validated["reporting_area"] == "TEXAS", "current_week"].tolist(),
            [1250.0, 0.0],
        )
        self.assertTrue(
            bool(validated.loc[validated["reporting_area"] == "CALIFORNIA", "is_suppressed"].iloc[0])
        )

    def test_cdc_data_portal_schema_with_current_mmwr_year(self) -> None:
        raw = pd.DataFrame(
            {
                "Reporting Area": ["US RESIDENTS", "CALIFORNIA", "TEXAS"],
                "Current MMWR Year": ["2025", "2025", "2025"],
                "MMWR WEEK": ["12", "12", "12"],
                "Label": ["Measles", "Measles", "Measles"],
                "Current week": ["15", "5", "10"],
                "Current week, flag": ["", "", ""],
                "Previous 52 weeks Max": ["20", "8", "12"],
                "Cum 2024": ["-", "-", "-"],
                "Cum 2025": ["80", "30", "50"],
            }
        )
        cleaned = clean_nndss_data(raw)
        validated, report = validate_nndss_data(cleaned)

        self.assertTrue(report.is_valid)
        self.assertEqual(report.valid_rows, 3)
        self.assertEqual(validated["mmwr_year"].unique().tolist(), [2025])
        self.assertEqual(validated["mmwr_week"].unique().tolist(), [12])
        self.assertEqual(
            validated.loc[validated["reporting_area"] == "TEXAS", "cum_ytd"].iloc[0],
            50.0,
        )
        self.assertTrue(
            bool(validated.loc[validated["reporting_area"] == "US RESIDENTS", "is_aggregate_area"].iloc[0])
        )
        self.assertFalse(
            bool(validated.loc[validated["reporting_area"] == "CALIFORNIA", "is_aggregate_area"].iloc[0])
        )

    def test_end_to_end_pipeline_and_storage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = generate_nndss_dataset(output_path=tmp_path / "nndss_test.csv", seed=7)
            storage = StorageManager(
                processed_csv_dir=tmp_path / "processed_csv",
                reports_dir=tmp_path / "reports",
            )

            dp_pipeline = DataProcessingPipeline(storage_manager=storage)
            processed_df, val_report, saved_csv = dp_pipeline.run(
                csv_path, persist_csv=True, dataset_label="test_nndss"
            )

            self.assertTrue(val_report.is_valid)
            self.assertIsNotNone(saved_csv)
            self.assertTrue(saved_csv.exists())
            self.assertEqual(len(storage.list_processed_csvs()), 1)

            orchestrator = SurveillanceOrchestrator(storage_manager=storage)
            result = orchestrator.run(
                processed_df=processed_df,
                disease="Pertussis",
                reporting_year=2025,
                zscore_threshold=2.0,
                save_report=True,
            )

            # Verify exact 13-step sequence execution
            self.assertEqual(len(result.sequence_log), 13)
            self.assertEqual(result.sequence_log[0].sender, "User")
            self.assertEqual(result.sequence_log[-1].receiver, "User")

            # Verify Pertussis surge in 2025 was flagged & investigated
            self.assertGreaterEqual(len(result.anomalies.flagged_weeks), 1)
            self.assertTrue(
                any(fw.mmwr_week in (38, 39, 40) for fw in result.anomalies.flagged_weeks)
            )
            self.assertEqual(len(result.investigation.findings), len(result.anomalies.flagged_weeks))
            self.assertEqual(result.statistics.prior_year, 2024)
            self.assertIsNotNone(result.statistics.yoy_pct_change)

            # Verify report persistence in Layer 4
            self.assertIsNotNone(result.report.markdown_path)
            self.assertTrue(Path(result.report.markdown_path).exists())
            self.assertIsNotNone(result.report.json_path)
            self.assertTrue(Path(result.report.json_path).exists())
            self.assertEqual(len(storage.list_reports()), 1)

    def test_localized_cluster_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = generate_nndss_dataset(output_path=tmp_path / "nndss_cluster.csv", seed=42)
            storage = StorageManager(
                processed_csv_dir=tmp_path / "processed_csv",
                reports_dir=tmp_path / "reports",
            )
            processed_df, _, _ = DataProcessingPipeline(storage_manager=storage).run(
                csv_path, persist_csv=False
            )
            result = SurveillanceOrchestrator(storage_manager=storage).run(
                processed_df=processed_df,
                disease="Measles",
                reporting_year=2025,
                zscore_threshold=2.0,
                save_report=False,
            )

            self.assertGreaterEqual(len(result.anomalies.flagged_weeks), 1)
            self.assertGreaterEqual(result.investigation.localized_clusters_count, 1)


if __name__ == "__main__":
    unittest.main()
