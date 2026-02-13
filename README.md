# NYC Job Pay Predictor & Visualizer

An AI-powered application that predicts salaries for NYC jobs based on their descriptions and visualizes them in a semantic map alongside existing job postings.

## Features

-   **Salary Prediction:** Uses a Ridge Regression model trained on Nomic embeddings of job descriptions to predict annual salary.
-   **Semantic Search:** Finds the top 5 most similar existing jobs using cosine similarity on embeddings.
-   **Interactive Visualization:** Displays a 2D semantic map of the job market using PCA, updated in real-time with user input.
-   **FastAPI Backend:** Efficiently serves the model and static frontend.

## Tech Stack

-   **Backend:** Python, FastAPI, Uvicorn
-   **Frontend:** HTML5, JavaScript, Plotly.js
-   **Machine Learning:**
    -   `sentence-transformers` (Nomic Embeddings v1.5)
    -   `scikit-learn` (PCA, Ridge Regression, Nearest Neighbors)
    -   `pandas`, `numpy`

## Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/yourusername/nyc-payroll-visualizer.git
    cd nyc-payroll-visualizer
    ```

2.  **Install dependencies:**
    It is recommended to use a virtual environment.
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    ```

    *Note: This project uses `nomic-ai/nomic-embed-text-v1.5` which benefits from GPU acceleration. Ensure you have a CUDA-enabled PyTorch installation if possible.*

## Usage

1.  **Run the Application:**
    The provided script handles model training (if needed) and server startup.
    ```bash
    chmod +x run_app.sh
    ./run_app.sh
    ```

    Alternatively, run manually:
    ```bash
    # Train models (first run only)
    python models/train.py

    # Start server
    uvicorn app.main:app --reload
    ```

2.  **Access the UI:**
    Open your browser to: [http://localhost:8000](http://localhost:8000)

## Project Structure

-   `app/main.py`: FastAPI backend application.
-   `data/etl.py`: ETL script to download and clean NYC Jobs dataset.
-   `models/train.py`: Script to generate embeddings and train ML models.
-   `frontend/index.html`: Simple frontend interface.
-   `requirements.txt`: Python package dependencies.
