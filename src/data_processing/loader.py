"""Data Loader component for reading NNDSS Weekly CSV datasets."""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Union

import pandas as pd

CsvSource = Union[str, Path, BinaryIO]


def load_nndss_csv(source: CsvSource) -> pd.DataFrame:
    """Load an NNDSS weekly surveillance CSV from a path or file-like buffer.

    Args:
        source: File path or binary stream (e.g., Streamlit UploadedFile).

    Returns:
        Raw DataFrame loaded from the CSV.

    Raises:
        FileNotFoundError: If a path source does not exist.
        ValueError: If the CSV is empty or cannot be parsed.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        raw_bytes = path.read_bytes()
    else:
        if hasattr(source, "seek"):
            source.seek(0)
        raw_bytes = source.read()
        if isinstance(raw_bytes, str):
            raw_bytes = raw_bytes.encode("utf-8")

    if not raw_bytes or not raw_bytes.strip():
        raise ValueError("The provided CSV file is empty.")

    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding, dtype=str)
            if df.empty or len(df.columns) == 0:
                raise ValueError("Loaded CSV contains no rows or columns.")
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The provided CSV file contains no data.") from exc

    raise ValueError(f"Unable to decode CSV file: {last_error}")
