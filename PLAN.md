# Project: NYC Job Pay Predictor & Visualizer

## 1. System Architecture Overview

The system consists of two main distinct phases:

1. **Offline Data Pipeline (ETL & Modeling):** Ingests NYC Open Data, generates embeddings using `nomic-embed-text-v1.5`, reduces dimensionality (PCA/t-SNE), and trains a regression model.
2. **Online Web Application (FastAPI + UI):** Serves the pre-trained models, handles new job description inputs, performs vector retrieval, and manages persistence for future assessment.

### Tech Stack

* **Language:** Python 3.10+
* **Data Processing:** Pandas, NumPy
* **ML/Embeddings:**
* `transformers` / `sentence-transformers` (Hugging Face) for Nomic v1.5
* `scikit-learn` (PCA, t-SNE, Regression, Nearest Neighbors)
* `joblib` (Model serialization)


* **Backend:** FastAPI, Pydantic
* **Frontend:** React (recommended) or simple HTML/Jinja2 templates with **Plotly.js** for scatter plots.
* **Data Source:** [NYC Citywide Payroll Data](https://data.cityofnewyork.us/City-Government/Citywide-Payroll-Data-Fiscal-Year-/k397-673e/about_data) (or the *Job Vacancies* dataset if descriptions are needed, see Data Note below).

---

## 2. Phase I: Offline Data Pipeline

**Goal:** Create the static artifacts (models, embeddings, coordinate maps) required for the web UI.

### Step 2.1: Data Acquisition & Cleaning

* **Data Source Note:** The "Citywide Payroll Data" typically contains titles and pay, but *not* full text descriptions. You likely need to join this with the **[NYC Jobs (Open Data)](https://www.google.com/search?q=https://data.cityofnewyork.us/City-Government/NYC-Jobs/kpav-sd4t)** dataset, which contains the full `Job Description` and `Salary Range`.
* **Tasks:**
1. Download the **NYC Jobs** dataset (CSV/JSON).
2. Filter for valid annual salaries (Frequency = "Annual").
3. Target Variable (): Calculate `(Salary Range Low + Salary Range High) / 2`.
4. Feature Text (): Concatenate `Business Title` + `Job Description` + `Civil Service Title`.
5. Clean text (remove HTML tags, standardization).



### Step 2.2: Embedding Generation (Nomic v1.5)

* **Model:** `nomic-ai/nomic-embed-text-v1.5`
* **Configuration:** Use the `search_document` prefix for the corpus (existing jobs).
* **Action:**
* Load model via `sentence-transformers` (ensure `trust_remote_code=True`).
* Batch process all cleaned job descriptions to generate dense vectors ().
* Save the embedding matrix (`X_embeddings.npy`).



### Step 2.3: Dimensionality Reduction (Visualization)

* **PCA (Global Structure):** Fit PCA on `X_embeddings` to reduce to 50 dimensions (optional, for noise reduction).
* **t-SNE / UMAP (Local Structure):**
* Fit t-SNE (2 components) on the embeddings to get  coordinates for the scatter plot.
* **Crucial:** Store the t-SNE object (or train a parametric UMAP) to project *new* points later. *Note: Standard t-SNE doesn't support transforming new data easily. For a stable production pipeline, **PCA (2 components)** is safer for "landing" new points, or use **Parametric UMAP**.*
* **Recommendation:** Use PCA for the projection of *new* points to ensure determinstic behavior in the UI.



### Step 2.4: Regression Modeling

* **Input:** `X_embeddings` (768-dim vectors).
* **Output:** Predicted Salary ().
* **Model:** Ridge Regression (linear) or MLP Regressor (non-linear). Given the high dimensionality, a regularized linear model often works well, but a lightweight Neural Network (MLP) might capture complex semantic interactions better.
* **Evaluation:** Split Train/Test, calculate MAE/RMSE.

### Step 2.5: Artifact Serialization

Save the following to a `./models/` directory:

1. `embedding_model` (cache path)
2. `regression_model.pkl` (The trained salary predictor)
3. `reducer_model.pkl` (The PCA/UMAP model for 2D vis)
4. `job_database.parquet` (DataFrame containing: Job ID, Title, Cleaned Desc, True Salary, 2D Coords, Embedding Vector).

---

## 3. Phase II: Backend Development (FastAPI)

**Goal:** API to handle inference and state.

### Step 3.1: Setup & Initialization

* Initialize `FastAPI` app.
* **Lifespan Manager:** Load the `.pkl` models and the Parquet database into memory on startup (Global State). Initialize the Nomic embedding model.
* **Vector Index:** Build a simple `NearestNeighbors` (sklearn) or `IndexFlatL2` (Faiss) index in memory using the loaded embeddings for fast retrieval.

### Step 3.2: API Endpoints

#### `GET /init-data`

* **Purpose:** Returns the static JSON data for the initial scatter plot.
* **Response:** List of `{id, x, y, title, salary, category}` for all existing jobs.

#### `POST /analyze-job`

* **Input:** `{"description": "User typed job description..."}`
* **Logic:**
1. **Embed:** Run `nomic-embed-text-v1.5` on the input (use `search_query` prefix).
2. **Predict Pay:** Pass vector to `regression_model`.
3. **Project Vis:** Pass vector to `reducer_model` (PCA) to get  coordinates.
4. **Retrieve:** Query Vector Index to find top  most similar existing jobs.
5. **Log:** Append this new query + predictions to `new_jobs_log.csv` (or database).


* **Response:**
* `predicted_salary`: float
* `coordinates`: `{x: float, y: float}`
* `nearest_neighbors`: List of similar jobs `{title, salary, similarity_score}`.



---

## 4. Phase III: Frontend (Web UI)

**Goal:** Visualization and Interaction.

### Step 4.1: Layout

* **Left Panel:** Input Text Area ("Paste Job Description Here"), "Analyze" Button.
* **Center/Right:** Large Interactive Scatter Plot.
* **Bottom/Sidebar:** Results panel (Predicted Salary vs. Neighbors).

### Step 4.2: Visualization Logic

* **Library:** Plotly.js (via `react-plotly.js` or Python `plotly` output).
* **Base Layer:** Plot all "Existing Jobs" as gray/colored dots (color by Salary Tier or Agency).
* **Overlay:** When a user submits a job, plot a **Large Red X** at the calculated  coordinates.
* **Tooltips:** Hovering over points shows Job Title and True Salary.

---

## 5. Implementation Roadmap (Prompt Sequence)

You can copy-paste these steps to your coding assistant to build this iteratively.

**Prompt 1: Data Prep**

> "Write a Python script to load the NYC Jobs dataset (CSV). Clean the 'Job Description', 'Business Title', and 'Salary Range' columns. Filter for annual salaries. Calculate the average annual salary. Save this cleaned dataframe as a Parquet file."

**Prompt 2: Embeddings & Modeling**

> "Load the cleaned Parquet file. Use `sentence-transformers` with 'nomic-ai/nomic-embed-text-v1.5' to embed the descriptions. Then, train a Ridge Regression model to predict salary from embeddings. Also, fit a PCA model to reduce embeddings to 2 components for visualization. Save the embeddings, the regression model, and the PCA model using joblib."

**Prompt 3: FastAPI Backend**

> "Create a FastAPI application. On startup, load the saved models and dataframe. Create an endpoint `/analyze` that takes a text string, generates its embedding, predicts the salary, calculates 2D PCA coordinates, and finds the 5 nearest neighbors from the dataset using sklearn NearestNeighbors. Also log the input to a CSV file."

**Prompt 4: Frontend Visualization**

> "Create a simple HTML/JS frontend (or Streamlit app) that calls the FastAPI backend. It should display a scatter plot of all existing jobs. When the user inputs text, it should add a distinct point for the new job on the plot and display the predicted salary compared to the retrieved neighbors."

---

## 6. Directory Structure

```text
nyc-pay-predictor/
├── data/
│   ├── nyc-jobs.csv           # Raw Data
│   ├── processed_jobs.parquet # Cleaned Data + Embeddings
│   └── new_jobs_log.csv       # User inputs saved here
├── models/
│   ├── salary_regressor.pkl
│   └── dimension_reducer.pkl
├── app/
│   ├── main.py                # FastAPI app
│   ├── core.py                # Logic for embedding/prediction
│   └── schemas.py             # Pydantic models
├── frontend/                  # React or Static HTML
│   ├── index.html
│   └── app.js
└── requirements.txt

```

## 7. Key Considerations for Nomic Embeddings

* **Prefixes:** Nomic v1.5 requires specific prefixes.
* When indexing the DB: `search_document: <text>`
* When querying (user input): `search_query: <text>`


* **Dimensionality:** The default is 768. Ensure your PCA/Regression input layer matches this.
* **Matryoshka Embeddings:** Nomic supports variable output dimensions. If performance is slow, you can truncate the vectors (e.g., to 256 dims) without significant loss, but 768 is fine for a few thousand NYC job titles.