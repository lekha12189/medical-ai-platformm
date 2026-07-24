#!/bin/bash
# Container startup runner launching FastAPI backend and Streamlit frontend

echo "Starting FastAPI REST API server on port 8000..."
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 &

echo "Waiting for FastAPI backend to initialize..."
sleep 3

echo "Starting Streamlit Web Dashboard on port 8501..."
python -m streamlit run frontend/app.py --server.port 8501 --server.address 0.0.0.0

# Keep container running
wait -n
