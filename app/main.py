import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List, Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors

# Configuration
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

# Global state for models and data
models: Dict[str, Any] = {}
data: Dict[str, Any] = {}

class JobAnalysisRequest(BaseModel):
    description: str

class JobMatch(BaseModel):
    id: str
    title: str
    salary: float
    similarity_score: float

class AnalysisResponse(BaseModel):
    predicted_salary: float
    coordinates: Dict[str, float]
    nearest_neighbors: List[JobMatch]

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load resources
    print("Loading models and data...")
    
    # Load Models
    try:
        models["reducer"] = joblib.load(MODELS_DIR / "reducer_model.pkl")
        models["regressor"] = joblib.load(MODELS_DIR / "salary_regressor.pkl")
        models["embedding_model"] = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True)
    except FileNotFoundError as e:
        print(f"Error loading models: {e}. Make sure to run models/train.py first.")
        raise e

    # Load Data
    try:
        data["jobs_df"] = pd.read_parquet(MODELS_DIR / "job_database.parquet")
        # Load embeddings separately if saved, or extract from parquet if capable
        # Assuming we saved 'X_embeddings.npy' separately as per train.py
        data["embeddings"] = np.load(MODELS_DIR / "X_embeddings.npy")
    except FileNotFoundError as e:
        print(f"Error loading data: {e}. Make sure to run models/train.py first.")
        raise e

    # Initialize Nearest Neighbors Index
    print("Building Nearest Neighbors Index...")
    nn_index = NearestNeighbors(n_neighbors=5, metric="cosine")
    nn_index.fit(data["embeddings"])
    models["nn_index"] = nn_index
    
    print("System ready!")
    yield
    # Clean up resources if needed
    models.clear()
    data.clear()

app = FastAPI(lifespan=lifespan)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For development, allow all. Restrict in prod.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files
app.mount("/static", StaticFiles(directory="frontend"), name="static")

@app.get("/")
async def read_index():
    return FileResponse('frontend/index.html')

@app.get("/init-data")
async def get_init_data():
    """Returns the initial dataset for visualization."""
    if "jobs_df" not in data:
        raise HTTPException(status_code=503, detail="Data not loaded")
    
    df = data["jobs_df"]
    # Return a lightweight version for the UI
    # We need: id, x, y, title, salary (for tooltip/color)
    # Assuming the parquet has 'Job ID', 'Business Title', 'avg_salary', 'x', 'y'
    # Adjust column names based on actual parquet schema
    
    # Let's inspect the dataframe columns during dev or assume standard names
    # Based on train.py: 'avg_salary', 'x', 'y' are present. 
    # 'full_text' is there. 'Business Title' might be there from ETL.
    
    # We'll return a list of dicts
    # Limit to needed columns to save bandwidth
    return df[['x', 'y', 'avg_salary', 'Business Title']].to_dict(orient="records")

@app.post("/analyze-job", response_model=AnalysisResponse)
async def analyze_job(request: JobAnalysisRequest):
    if "embedding_model" not in models:
        raise HTTPException(status_code=503, detail="Models not loaded")

    # 1. Embed Input
    # Nomic v1.5 prefix for query
    query_text = "search_query: " + request.description
    embedding = models["embedding_model"].encode([query_text], convert_to_numpy=True)
    
    # 2. Predict Salary
    predicted_salary = models["regressor"].predict(embedding)[0]
    
    # 3. Project to 2D
    coords = models["reducer"].transform(embedding)[0]
    
    # 4. Find Nearest Neighbors
    distances, indices = models["nn_index"].kneighbors(embedding)
    
    neighbors = []
    df = data["jobs_df"]
    for i, idx in enumerate(indices[0]):
        job = df.iloc[idx]
        neighbors.append(JobMatch(
            id=str(idx), # or job['Job ID'] if available
            title=job['Business Title'],
            salary=job['avg_salary'],
            similarity_score=1 - distances[0][i] # Cosine distance to similarity
        ))
        
    return AnalysisResponse(
        predicted_salary=float(predicted_salary),
        coordinates={"x": float(coords[0]), "y": float(coords[1])},
        nearest_neighbors=neighbors
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
