#!/bin/bash

# Check if models exist
if [ ! -f "models/salary_regressor.pkl" ] || [ ! -f "models/reducer_model.pkl" ]; then
    echo "Models not found. Running training script..."
    python models/train.py
fi

# Start the app
echo "Starting FastAPI backend..."
uvicorn app.main:app --reload --host 0.0.0.0 --port 8001
