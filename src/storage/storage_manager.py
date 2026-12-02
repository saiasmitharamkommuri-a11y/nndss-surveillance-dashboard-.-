"""Storage Layer for persisting Processed CSV Files and Generated Reports."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import GENERATED_REPORTS_DIR, PROCESSED_CSV_DIR


def _slugify(value: str) -> str:
    """Create a filesystem-safe slug."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return slug[:60] or "report"


class StorageManager:
    """Manages Layer 4 (Storage Layer) artifacts: Processed CSV Files & Generated Reports."""

    def __init__(
        self,
        processed_csv_dir: Path | None = None,
        reports_dir: Path | None = None,
    ) -> None:
        self.processed_csv_dir = processed_csv_dir or PROCESSED_CSV_DIR
        self.reports_dir = reports_dir or GENERATED_REPORTS_DIR
        self.processed_csv_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def save_processed_csv(self, df: pd.DataFrame, prefix: str = "nndss_processed") -> Path:
        """Persist a processed DataFrame as a CSV file in the Storage Layer."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{_slugify(prefix)}_{timestamp}.csv"
        out_path = self.processed_csv_dir / filename
        df.to_csv(out_path, index=False)
        return out_path

    def list_processed_csvs(self) -> list[dict[str, Any]]:
        """List stored processed CSV files sorted newest first."""
        files = sorted(
            self.processed_csv_dir.glob("*.csv"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return [
            {
                "filename": f.name,
                "path": str(f),
                "size_kb": round(f.stat().st_size / 1024, 2),
                "modified_at": datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            }
            for f in files
        ]

    def save_report(
        self,
        report_markdown: str,
        report_payload: dict[str, Any],
        disease: str,
        reporting_year: int,
    ) -> dict[str, Path]:
        """Persist generated Markdown and JSON reports in the Storage Layer."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"{_slugify(disease)}_{reporting_year}_{timestamp}"
        md_path = self.reports_dir / f"{base_name}.md"
        json_path = self.reports_dir / f"{base_name}.json"

        md_path.write_text(report_markdown, encoding="utf-8")
        json_path.write_text(json.dumps(report_payload, indent=2, default=str), encoding="utf-8")
        return {"markdown": md_path, "json": json_path}

    def list_reports(self) -> list[dict[str, Any]]:
        """List generated Markdown reports sorted newest first."""
        files = sorted(
            self.reports_dir.glob("*.md"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        items: list[dict[str, Any]] = []
        for f in files:
            json_sibling = f.with_suffix(".json")
            items.append(
                {
                    "filename": f.name,
                    "path": str(f),
                    "json_path": str(json_sibling) if json_sibling.exists() else None,
                    "size_kb": round(f.stat().st_size / 1024, 2),
                    "modified_at": datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
        return items

    def load_report_markdown(self, path: str | Path) -> str:
        """Read a stored Markdown report."""
        return Path(path).read_text(encoding="utf-8")
