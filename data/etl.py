import pandas as pd
import numpy as np
import os
import requests
from pathlib import Path

# Configuration
DATA_DIR = Path(__file__).parent
RAW_DATA_PATH = DATA_DIR / "nyc-jobs.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed_jobs.parquet"
DATA_URL = "https://data.cityofnewyork.us/api/views/kpav-sd4t/rows.csv?accessType=DOWNLOAD"

def download_data():
    """Downloads the NYC Jobs dataset if it doesn't exist."""
    print(f"Checking for data at {RAW_DATA_PATH}...")
    if not RAW_DATA_PATH.exists():
        print("Data not found. Downloading...")
        try:
            response = requests.get(DATA_URL, stream=True)
            response.raise_for_status()
            with open(RAW_DATA_PATH, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            print("Download complete.")
        except Exception as e:
            print(f"Error downloading data: {e}")
            raise
    else:
        print("Data already exists.")

def clean_text(text):
    """Basic text cleaning."""
    if not isinstance(text, str):
        return ""
    # simple cleaning, can be expanded
    return text.strip()

def process_data():
    """Loads, cleans, and saves the data."""
    print("Loading raw data...")
    df = pd.read_csv(RAW_DATA_PATH)
    
    print(f"Raw shape: {df.shape}")
    
    # Filter for Annual Salary
    # Column names might vary slightly, let's standardize them if needed or just use exact matches from inspection
    # Based on standard NYC Open Data: 'Salary Frequency', 'Salary Range From', 'Salary Range To'
    
    if 'Salary Frequency' not in df.columns:
        # Try to find the column if name is slightly different
        print("Columns:", df.columns)
        raise ValueError("Could not find 'Salary Frequency' column")

    df = df[df['Salary Frequency'] == "Annual"].copy()
    print(f"Filtered for Annual salary: {df.shape}")
    
    # Calculate Target Salary
    df['salary_low'] = df['Salary Range From'].astype(float)
    df['salary_high'] = df['Salary Range To'].astype(float)
    df['avg_salary'] = (df['salary_low'] + df['salary_high']) / 2
    
    # Create Feature Text
    # Concatenate: Business Title + Job Description + Civil Service Title
    # Make sure columns exist and fill NAs
    text_cols = ['Business Title', 'Job Description', 'Civil Service Title']
    for col in text_cols:
        df[col] = df[col].astype(str).fillna("")
        
    df['full_text'] = (
        df['Business Title'] + " " + 
        df['Civil Service Title'] + " " + 
        df['Job Description']
    ).apply(clean_text)
    
    # Select relevant columns for downstream
    output_cols = [
        'Job ID', 
        'Business Title', 
        'Civil Service Title', 
        'Job Description', 
        'full_text', 
        'avg_salary',
        'salary_low',
        'salary_high',
        'Posting Date'
    ]
    
    # Ensure Job ID is string or int consistently
    if 'Job ID' in df.columns:
         df = df[output_cols].copy()
    else:
        print("Warning: Job ID not found, using index")
        df = df[output_cols[1:]].copy() # skip job id
        
    # Drop rows with empty text or 0 salary (sanity check)
    df = df[df['full_text'].str.len() > 10]
    df = df[df['avg_salary'] > 0]
    
    print(f"Final shape: {df.shape}")
    
    # Save
    df.to_parquet(PROCESSED_DATA_PATH, index=False)
    print(f"Saved processed data to {PROCESSED_DATA_PATH}")

if __name__ == "__main__":
    download_data()
    process_data()
