"""Streamlit Web Dashboard for Medical AI Platform."""
import io
import base64
import requests
import pandas as pd
from PIL import Image
import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="Medical AI Diagnostic & Explainability Platform",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border-radius: 10px;
        padding: 1.2rem;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .badge-normal {
        background-color: #DCFCE7;
        color: #15803D;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.95rem;
    }
    .badge-pneumonia {
        background-color: #FEE2E2;
        color: #B91C1C;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.95rem;
    }
    .report-box {
        background-color: #F8FAFC;
        border-left: 5px solid #2563EB;
        padding: 1.2rem;
        border-radius: 6px;
        font-family: monospace;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar Configuration
st.sidebar.title("🩺 Medical AI Setup")
st.sidebar.markdown("---")

api_url = st.sidebar.text_input("Backend REST API URL", value="http://127.0.0.1:8000")

# API Health Check
api_online = False
try:
    health_resp = requests.get(f"{api_url}/health", timeout=3)
    if health_resp.status_code == 200:
        st.sidebar.success("🟢 API Server Online")
        api_online = True
    else:
        st.sidebar.error(f"🔴 API Warning (HTTP {health_resp.status_code})")
except Exception:
    st.sidebar.error("🔴 API Backend Unreachable")
    st.sidebar.info("Ensure FastAPI server is running (`uvicorn backend.main:app`).")

st.sidebar.markdown("---")
st.sidebar.subheader("System Architecture")
st.sidebar.markdown("""
- **Model**: PyTorch ResNet18 Binary Classifier
- **Explainability**: PyTorch-Grad-CAM (Layer4)
- **AI Synthesis**: Google Gemini LLM (GenAI)
- **Database**: SQLite / SQLAlchemy ORM
""")

# Main Header
st.markdown('<div class="main-header">🩺 Medical AI Diagnostic Platform</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Deep Learning Medical Scan Classification, Grad-CAM Heatmaps & Clinical Report Insights</div>', unsafe_allow_html=True)

# Navigation Tabs
tab1, tab2 = st.tabs(["🔍 Analyze Scan", "📜 Evaluation History"])

# ----------------------------------------------------
# TAB 1: ANALYZE SCAN
# ----------------------------------------------------
with tab1:
    st.subheader("Medical Image Classification & Heatmap Explainability")
    
    col_upload, col_notes = st.columns([1, 1])
    
    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload Chest X-Ray / Medical Scan Image",
            type=["png", "jpg", "jpeg"],
            help="Select a high-resolution chest radiograph or scan."
        )
        
    with col_notes:
        patient_notes = st.text_area(
            "Optional Clinical Notes / Symptoms",
            placeholder="e.g. 52 y/o patient with fever, persistent productive cough, and shortness of breath.",
            height=100
        )
    
    analyze_button = st.button("🚀 Run AI Diagnostic Analysis", type="primary", use_container_width=True, disabled=not api_online or uploaded_file is None)
    
    if uploaded_file is None:
        st.info("👆 Please upload a medical scan image above to proceed with analysis.")
    elif not api_online:
        st.warning("⚠️ Cannot run analysis while API server is unreachable. Please verify FastAPI backend status.")
    
    if analyze_button and uploaded_file and api_online:
        with st.spinner("Processing deep learning model inference & generating Grad-CAM heatmaps..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                data = {"notes": patient_notes} if patient_notes else {}
                
                response = requests.post(f"{api_url}/api/analyze", files=files, data=data, timeout=60)
                
                if response.status_code == 200:
                    res = response.json()
                    st.success("✅ Analysis Complete!")
                    
                    st.markdown("---")
                    
                    # Diagnostics Summary Cards
                    pred_class = res["prediction"]
                    confidence_pct = res["confidence_percentage"]
                    rec_id = res["record_id"]
                    
                    m_col1, m_col2, m_col3 = st.columns(3)
                    
                    with m_col1:
                        st.markdown("**Diagnostic Classification**")
                        if pred_class.lower() == "pneumonia":
                            st.markdown(f'<span class="badge-pneumonia">🚨 {pred_class.upper()}</span>', unsafe_allow_html=True)
                        else:
                            st.markdown(f'<span class="badge-normal">✅ {pred_class.upper()}</span>', unsafe_allow_html=True)
                            
                    with m_col2:
                        st.metric("Model Confidence", f"{confidence_pct:.2f}%")
                        
                    with m_col3:
                        st.metric("Database Record ID", f"#{rec_id}")
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # Side-by-Side Image Comparison
                    st.subheader("Visual Comparison: Original Scan vs. Grad-CAM Heatmap")
                    img_col1, img_col2 = st.columns(2)
                    
                    with img_col1:
                        st.image(uploaded_file, caption="1. Original Uploaded Radiograph", use_container_width=True)
                        
                    with img_col2:
                        # Decode Base64 Grad-CAM Overlay
                        overlay_b64 = res["gradcam_overlay_base64"]
                        overlay_bytes = base64.b64decode(overlay_b64)
                        overlay_img = Image.open(io.BytesIO(overlay_bytes))
                        st.image(overlay_img, caption="2. Grad-CAM Visual Explainability Overlay (layer4)", use_container_width=True)
                    
                    st.markdown("---")
                    
                    # Probability Distribution
                    st.subheader("Class Probability Distribution")
                    probs = res.get("probabilities", {})
                    for cls_name, prob_val in probs.items():
                        st.write(f"**{cls_name}**: {prob_val * 100:.2f}%")
                        st.progress(float(prob_val))
                    
                    st.markdown("---")
                    
                    # LLM Clinical Report Section
                    st.subheader("📋 AI-Generated Clinical Report & Insights")
                    st.markdown(res["llm_report"])
                    
                else:
                    st.error(f"Analysis failed (HTTP {response.status_code}): {response.text}")
            except Exception as err:
                st.error(f"An error occurred during API communication: {str(err)}")

# ----------------------------------------------------
# TAB 2: EVALUATION HISTORY
# ----------------------------------------------------
with tab2:
    st.subheader("Historical Scan Evaluation Records")
    
    if not api_online:
        st.warning("⚠️ API server is offline. Historical data cannot be fetched.")
    else:
        if st.button("🔄 Refresh History"):
            st.rerun()
            
        try:
            hist_resp = requests.get(f"{api_url}/api/history", timeout=10)
            if hist_resp.status_code == 200:
                hist_data = hist_resp.json()
                records = hist_data.get("records", [])
                
                if not records:
                    st.info("No past scan evaluations found in database.")
                else:
                    df = pd.DataFrame(records)
                    
                    # Summary Table
                    st.markdown(f"Displaying **{len(records)}** historical evaluation logs stored in SQLite:")
                    st.dataframe(
                        df[["id", "filename", "prediction", "confidence", "created_at"]],
                        use_container_width=True
                    )
                    
                    st.markdown("---")
                    st.subheader("Inspect Detailed Clinical Report")
                    
                    selected_id = st.selectbox(
                        "Select Record ID to view report details:",
                        options=[r["id"] for r in records],
                        format_func=lambda x: f"Record #{x} - {next((r['filename'] for r in records if r['id'] == x), '')} ({next((r['prediction'] for r in records if r['id'] == x), '')})"
                    )
                    
                    selected_record = next((r for r in records if r["id"] == selected_id), None)
                    if selected_record:
                        st.markdown(f"### Record #{selected_record['id']} - {selected_record['filename']}")
                        r_col1, r_col2, r_col3 = st.columns(3)
                        r_col1.write(f"**Prediction:** {selected_record['prediction']}")
                        r_col2.write(f"**Confidence:** {selected_record['confidence']:.2f}%")
                        r_col3.write(f"**Timestamp:** {selected_record['created_at']}")
                        
                        st.markdown("#### Clinical Report Payload")
                        st.info(selected_record.get("llm_report", "No report text available."))
            else:
                st.error(f"Failed to fetch history (HTTP {hist_resp.status_code})")
        except Exception as e:
            st.error(f"Error communicating with history API: {str(e)}")
