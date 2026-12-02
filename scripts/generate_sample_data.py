"""Generate a realistic CDC NNDSS Weekly Dataset CSV for local testing and demo."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import DEFAULT_DATASET_PATH

REPORTING_AREAS = [
    "CALIFORNIA",
    "TEXAS",
    "NEW YORK",
    "FLORIDA",
    "ILLINOIS",
    "PENNSYLVANIA",
    "OHIO",
    "GEORGIA",
    "NORTH CAROLINA",
    "MICHIGAN",
    "WASHINGTON",
    "MASSACHUSETTS",
]

DISEASES = {
    "Pertussis": {"base": 14, "season_amp": 6, "peak_week": 36},
    "Salmonellosis": {"base": 32, "season_amp": 18, "peak_week": 30},
    "Campylobacteriosis": {"base": 26, "season_amp": 12, "peak_week": 28},
    "Lyme disease": {"base": 20, "season_amp": 22, "peak_week": 26},
    "Measles": {"base": 1, "season_amp": 1, "peak_week": 15},
}

AREA_WEIGHTS = {
    "CALIFORNIA": 1.6,
    "TEXAS": 1.45,
    "NEW YORK": 1.3,
    "FLORIDA": 1.25,
    "ILLINOIS": 1.0,
    "PENNSYLVANIA": 0.95,
    "OHIO": 0.9,
    "GEORGIA": 0.85,
    "NORTH CAROLINA": 0.8,
    "MICHIGAN": 0.75,
    "WASHINGTON": 0.7,
    "MASSACHUSETTS": 0.65,
}


def generate_nndss_dataset(output_path: Path = DEFAULT_DATASET_PATH, seed: int = 42) -> Path:
    """Create a realistic NNDSS Weekly Dataset CSV with surges, clusters, and NNDSS flags."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    for disease, params in DISEASES.items():
        for year in (2024, 2025):
            cum_by_area = {area: 0 for area in REPORTING_AREAS}
            history_by_area: dict[str, list[int]] = {area: [] for area in REPORTING_AREAS}

            for week in range(1, 53):
                seasonal = params["season_amp"] * np.cos(2 * np.pi * (week - params["peak_week"]) / 52.0)
                year_factor = 1.12 if year == 2025 else 1.0

                for area in REPORTING_AREAS:
                    lam = max(0.3, (params["base"] + seasonal) * AREA_WEIGHTS[area] * year_factor)
                    val = int(rng.poisson(lam))

                    # Inject epidemiological scenarios in 2025 for rich multi-agent detection
                    if year == 2025:
                        # 1. Multi-area sustained surge for Pertussis in weeks 38-40
                        if disease == "Pertussis" and week in (38, 39, 40) and area in (
                            "CALIFORNIA", "TEXAS", "NEW YORK", "WASHINGTON", "OHIO"
                        ):
                            val = int(val * rng.uniform(2.8, 3.8))

                        # 2. Isolated backfill artifact for Salmonellosis in week 18
                        if disease == "Salmonellosis" and week == 17:
                            val = max(1, val // 3)
                        elif disease == "Salmonellosis" and week == 18 and area == "FLORIDA":
                            val = int(val * 4.2)
                        elif disease == "Salmonellosis" and week == 19:
                            val = max(2, int(val * 0.45))

                        # 3. Localized outbreak cluster for Measles in Texas/Ohio weeks 22-23
                        if disease == "Measles" and week in (22, 23) and area == "TEXAS":
                            val += int(rng.integers(24, 38))

                    prev_52_max = max(history_by_area[area][-52:]) if history_by_area[area] else max(val, int(lam * 1.6))
                    history_by_area[area].append(val)
                    cum_by_area[area] += val

                    # Realistic CDC NNDSS flag formatting
                    flag = ""
                    cw_str: str | int = val
                    if disease == "Lyme disease" and area == "CALIFORNIA" and week % 13 == 0:
                        cw_str = "U"
                        flag = "U"
                    elif val == 0:
                        cw_str = "-"
                        flag = "-"

                    rows.append(
                        {
                            "Reporting Area": area,
                            "MMWR Year": year,
                            "MMWR Week": week,
                            "Label": disease,
                            "Current week": cw_str,
                            "Current week, flag": flag,
                            "Previous 52 weeks Max": prev_52_max if prev_52_max > 0 else "-",
                            "Previous 52 weeks Max, flag": "-" if prev_52_max == 0 else "",
                            "Cum YTD": cum_by_area[area] if cum_by_area[area] > 0 else "-",
                        }
                    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    path = generate_nndss_dataset()
    print(f"Generated NNDSS sample dataset at: {path}")
