# Medical AI Platform - Project Brief

## Overview
The **Medical AI Platform** is an intelligent diagnostic and explainable AI system designed to assist healthcare professionals in analyzing medical images (e.g., X-rays, CT scans), visualizing AI decision logic via Grad-CAM heatmaps, generating structured AI report insights powered by Google Gemini (GenAI), and managing patient scan records securely.

---

## System Architecture

```
                                +-------------------+
                                |  Streamlit UI     |
                                |   (frontend/)     |
                                +---------+---------+
                                          |
                                          v  REST API
                                +---------+---------+
                                |  FastAPI Server   |
                                |    (backend/)     |
                                +----+----+----+----+
                                     |    |    |
             +-----------------------+    |    +-----------------------+
             |                            |                            |
             v                            v                            v
  +----------+----------+      +----------+----------+      +----------+----------+
  |    PyTorch Models   |      | Google Gemini API   |      | SQLite Database     |
  | & Grad-CAM Heatmaps |      | (Report Insights)   |      |  (SQLAlchemy ORM)   |
  |     (models/)       |      | (google-genai)      |      |    (database/)      |
  +---------------------+      +---------------------+      +---------------------+
```

---

## Core Features & Workflow

1. **Medical Image Inference (PyTorch & Torchvision)**:
   - Deep learning computer vision model for classification / feature extraction on medical scans.

2. **Explainable AI (pytorch-grad-cam & OpenCV)**:
   - Visual localization heatmaps (Grad-CAM) overlaid on medical images to highlight regions of interest for diagnostic interpretability.

3. **AI Medical Report Insights (Google GenAI / Gemini)**:
   - Automated synthesis of diagnostic findings, preliminary risk assessments, and recommendations.

4. **REST API Backend (FastAPI & Uvicorn)**:
   - High-performance endpoints for image upload, inference, heatmap generation, report generation, and database queries.

5. **Interactive Medical Dashboard (Streamlit)**:
   - Doctor & radiologist UI for image upload, interactive heatmap overlay slider, AI summary view, and scan history.

6. **Patient Data & Scan Storage (SQLite & SQLAlchemy)**:
   - Relational database schema storing patient details, scan metadata, diagnosis confidence scores, and report history.

---

## Tech Stack
- **Deep Learning**: PyTorch (`torch`), Torchvision (`torchvision`), PyTorch-Grad-CAM (`pytorch-grad-cam`)
- **Computer Vision**: OpenCV (`opencv-python`), Pillow (`pillow`)
- **GenAI**: Google GenAI SDK (`google-genai`)
- **Backend**: FastAPI (`fastapi`), Uvicorn (`uvicorn`), Python-Multipart (`python-multipart`)
- **Frontend**: Streamlit (`streamlit`)
- **Database**: SQLite (Python standard library `sqlite3`), SQLAlchemy ORM (`sqlalchemy`)
