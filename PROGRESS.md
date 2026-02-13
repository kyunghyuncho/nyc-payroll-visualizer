# Project Progress & Resumption Guide

**Date:** 2026-02-13
**Status:** Paused (Migrating to GPU machine)

## Completed Steps
1.  **Environment Setup:**
    -   Directory structure created.
    -   `requirements.txt` created (includes `pyarrow`, `einops`).
2.  **Data Acquisition & Cleaning:**
    -   `data/etl.py` implemented and executed.
    -   Raw data: `data/nyc-jobs.csv` (Downloaded).
    -   Processed data: `data/processed_jobs.parquet` (Ready for modeling).

## Current Blocker
-   **Embedding Generation (`models/train.py`)** is too slow on CPU.
-   The script uses `nomic-ai/nomic-embed-text-v1.5` which benefits significantly from CUDA acceleration.

## How to Resume on GPU Machine

1.  **Clone/Open Project** on the new machine.
2.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *Note: Ensure you have `torch` with CUDA support installed. The `requirements.txt` will install standard torch, which usually includes CUDA if available, but you might need to verify with `nvidia-smi` and `torch.cuda.is_available()`.*

3.  **Verify Data:**
    Ensure `data/processed_jobs.parquet` exists. If not, run:
    ```bash
    python data/etl.py
    ```

4.  **Run Training (The Heavy Lifting):**
    ```bash
    python models/train.py
    ```
    -   This script will:
        -   Generate embeddings for ~2000 job descriptions.
        -   Train the PCA reducer.
        -   Train the Ridge Regression model.
        -   Save artifacts to `models/` (`salary_regressor.pkl`, `reducer_model.pkl`, `job_database.parquet`).

5.  **Next Steps (after training completes):**
    -   Implement FastAPI Backend (`app/main.py`).
    -   Implement Frontend (`frontend/index.html`).

## Key Files
-   `data/etl.py`: Data download and cleaning logic.
-   `models/train.py`: Embedding generation and model training logic.
-   `PLAN.md`: Original architecture plan.
