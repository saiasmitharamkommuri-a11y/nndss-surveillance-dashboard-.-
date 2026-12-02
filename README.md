# NNDSS Multi-Agent Disease Surveillance & Anomaly Detection System

A 4-layer, 5-agent epidemiological surveillance application built for **CDC NNDSS Weekly Datasets**.

## Architecture

1. **Data Processing Layer (`src/data_processing/`)**
   - `loader.py` (**Data Loader**): Reads uploaded or local NNDSS Weekly CSV files.
   - `cleaner.py` (**Data Cleaning**): Normalizes CDC NNDSS headers, parses numbers & suppression flags (`-`, `N`, `U`, `NP`), deduplicates records, and computes MMWR week dates.
   - `validator.py` (**Data Validation**): Enforces schema, week bounds (`1–53`), non-negative counts, and builds a `ValidationReport`.
   - `pipeline.py` (**Processed Dataset**): Outputs clean validated data and persists processed CSVs to the Storage Layer.

2. **Intelligence and Analysis Layer (`src/agents/`)**
   - `surveillance_agent.py` (**Disease Surveillance Agent**): Filters by disease and reporting year, monitors weekly cases, rolling baselines, and week-over-week trends.
   - `anomaly_agent.py` (**Anomaly Detection Agent**): Detects unusual increases via Rolling Z-score, Modified Z-score (MAD), and 52-week maximum exceedance checks.
   - `investigation_agent.py` (**Investigation Agent**): Examines reporting patterns to classify Confirmed Multi-Area Surges, Localized Outbreak Clusters, and Potential Reporting Backfill Artifacts.
   - `statistical_agent.py` (**Statistical Analysis Agent**): Computes descriptive metrics, linear regression & Spearman trend tests, geographic concentration, and Year-over-Year comparisons.
   - `report_agent.py` (**Report Generation Agent**): Produces Markdown & JSON surveillance reports with actionable public health recommendations.
   - `orchestrator.py` (**SurveillanceOrchestrator**): Executes the 13-step agent sequence log.

3. **Application Layer (`app.py`, `src/ui/`)**
   - **Streamlit Dashboard** featuring **Disease Selection**, **Anomaly Alerts**, **Trend Visualizations**, **Generated Reports**, and an interactive **Agent Sequence Trace**.

4. **Storage Layer (`src/storage/`, `storage/`)**
   - Persists **Processed CSV Files** (`storage/processed_csv/`) and **Generated Reports** (`storage/reports/`).

## Quickstart

```bash
# 1. Install dependencies (if needed)
pip install -r requirements.txt

# 2. Generate the sample NNDSS Weekly Dataset CSV
python scripts/generate_sample_data.py

# 3. Run automated tests
python -m unittest discover -s tests -v

# 4. Launch the Streamlit Dashboard
streamlit run app.py
```
