import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# Configuration
DATA_DIR = Path(__file__).parent.parent / "data"
MODELS_DIR = Path(__file__).parent.parent / "models"
PROCESSED_DATA_PATH = DATA_DIR / "processed_jobs.parquet"
DB_OUTPUT_PATH = MODELS_DIR / "job_database.parquet"

MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"
EMBEDDING_PREFIX = "search_document: "

def train_models():
    """Generates embeddings, trains PCA and Regression models."""
    
    # Ensure models dir exists
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading data from {PROCESSED_DATA_PATH}...")
    df = pd.read_parquet(PROCESSED_DATA_PATH)
    
    # 1. Generate Embeddings
    print(f"Loading embedding model: {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME, trust_remote_code=True)
    
    # Nomic v1.5 requires prefix
    texts = [EMBEDDING_PREFIX + t for t in df['full_text'].tolist()]
    
    print(f"Generating embeddings for {len(texts)} documents (this may take a while)...")
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    
    # Matryoshka: Nomic can work with lower dims, but let's keep 768 for now unless we need optimization
    # If we wanted to use Matryoshka, we would just slice: embeddings = embeddings[:, :256]
    # But 768 is fine for ~2k rows.
    
    print(f"Embeddings shape: {embeddings.shape}")
    
    # 2. Dimensionality Reduction (PCA) for Visualization
    print("Training PCA for 2D visualization...")
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(embeddings)
    
    df['x'] = coords[:, 0]
    df['y'] = coords[:, 1]
    
    # Save PCA model
    joblib.dump(pca, MODELS_DIR / "reducer_model.pkl")
    print("Saved reducer_model.pkl")
    
    # 3. Regression Modeling
    print("Training Salary Regressor...")
    X = embeddings
    y = df['avg_salary'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    regressor = Ridge(alpha=1.0)
    regressor.fit(X_train, y_train)
    
    # Evaluation
    y_pred = regressor.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Model Evaluation (Test Set):")
    print(f"  MAE: ${mae:.2f}")
    print(f"  R2: {r2:.3f}")
    
    # Save Regressor
    joblib.dump(regressor, MODELS_DIR / "salary_regressor.pkl")
    print("Saved salary_regressor.pkl")
    
    # 4. Save Final Database with Embeddings and Coords
    # We might not need to save the full embedding matrix in the parquet if we have the model to re-embed queries
    # BUT, for nearest neighbor search, we DO need the embeddings in memory.
    # Let's save them as a separate numpy file or inside the parquet? 
    # Inside parquet is cleaner for distribution.
    
    # Add embeddings as a list column (pandas/parquet supports this usually, or we can use a separate npy)
    # df['embedding'] = list(embeddings) # This can be slow to load/save.
    # Alternative: Save X_embeddings.npy separately.
    
    np.save(MODELS_DIR / "X_embeddings.npy", embeddings)
    print("Saved X_embeddings.npy")
    
    # Save the lookup dataframe (without heavy embeddings to keep it light for UI, 
    # but we need it for the nearest neighbor index. Let's keep it separate or light)
    # Actually, for the backend, we need: ID, Title, Salary, Coords.
    # The embeddings are needed for the Index.
    
    df.to_parquet(DB_OUTPUT_PATH, index=False)
    print(f"Saved job database to {DB_OUTPUT_PATH}")

if __name__ == "__main__":
    train_models()
