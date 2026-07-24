"""FastAPI REST API application for Medical AI Platform."""
import os
import sys
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

# Ensure root directory is on Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.model import predict_and_explain
from backend.llm_service import generate_clinical_report
from database.db import save_prediction_record, get_all_records, get_record_by_id, init_db

app = FastAPI(
    title="Medical AI Platform API",
    description="REST API for Multimodal Medical Image Analysis, Grad-CAM Heatmap Explainability, and Gemini Vision Clinical Reports.",
    version="1.0.0",
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def startup_event():
    """Initialize database tables on FastAPI startup."""
    init_db()

@app.get("/")
def read_root():
    """Root status endpoint."""
    return {
        "status": "online",
        "service": "Medical AI Platform REST API",
        "version": "1.0.0",
        "documentation": "/docs"
    }

@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}

@app.post("/api/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    notes: Optional[str] = Form(None)
):
    """Analyze uploaded medical scan: Run ResNet18 model, generate Grad-CAM overlay, draft Multimodal Gemini Vision report, & save to DB."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a valid filename.")
    
    try:
        image_bytes = await file.read()
        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        
        # 1. Deep Learning Model Inference & Grad-CAM Heatmap Generation
        analysis_res = predict_and_explain(image_bytes)
        pred_dict = analysis_res["prediction"]
        predicted_class = pred_dict["predicted_class"]
        confidence = pred_dict["confidence"]
        confidence_percentage = pred_dict["confidence_percentage"]
        probabilities = pred_dict["probabilities"]
        gradcam_overlay_base64 = analysis_res["gradcam_overlay_base64"]
        
        # 2. Multimodal LLM Clinical Report Generation (Google Gemini Vision)
        llm_report = generate_clinical_report(
            prediction=predicted_class,
            confidence=confidence,
            filename=file.filename,
            additional_notes=notes,
            image_bytes=image_bytes,
            mime_type=file.content_type if file.content_type else "image/png"
        )
        
        # 3. Persist record to SQLite database
        db_record = save_prediction_record(
            filename=file.filename,
            prediction=predicted_class,
            confidence=confidence_percentage,
            llm_report=llm_report
        )
        
        return {
            "status": "success",
            "record_id": db_record["id"],
            "filename": file.filename,
            "prediction": predicted_class,
            "confidence": confidence,
            "confidence_percentage": confidence_percentage,
            "probabilities": probabilities,
            "gradcam_overlay_base64": gradcam_overlay_base64,
            "llm_report": llm_report,
            "created_at": db_record["created_at"]
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process image analysis: {str(e)}")

@app.get("/api/history")
def read_history(limit: int = Query(50, ge=1, le=200)):
    """Retrieve history of past medical scan evaluations."""
    try:
        records = get_all_records(limit=limit)
        return {
            "status": "success",
            "count": len(records),
            "records": records
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch history: {str(e)}")

@app.get("/api/history/{record_id}")
def read_record(record_id: int):
    """Retrieve a single evaluation record by ID."""
    record = get_record_by_id(record_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Prediction record #{record_id} not found.")
    return {
        "status": "success",
        "record": record
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
