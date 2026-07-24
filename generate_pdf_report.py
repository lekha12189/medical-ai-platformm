"""Script to convert model_report.md into a PDF report (project_report.pdf)."""
import os
import sys

def build_pdf_report():
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors
    except ImportError:
        print("Installing reportlab for PDF generation...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "reportlab"])
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors

    pdf_filename = os.path.join(os.path.dirname(__file__), "project_report.pdf")
    doc = SimpleDocTemplate(
        pdf_filename,
        pagesize=letter,
        rightMargin=54,
        leftMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Title'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=colors.HexColor('#1E3A8A'),
        alignment=0,
        spaceAfter=8
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#4B5563'),
        spaceAfter=15
    )

    h1_style = ParagraphStyle(
        'H1',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=16,
        textColor=colors.HexColor('#1E3A8A'),
        spaceBefore=14,
        spaceAfter=6
    )

    body_style = ParagraphStyle(
        'Body',
        parent=styles['BodyText'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor('#1F2937'),
        spaceAfter=6
    )

    code_style = ParagraphStyle(
        'Code',
        parent=styles['Code'],
        fontName='Courier',
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor('#1E293B'),
        backColor=colors.HexColor('#F1F5F9'),
        borderColor=colors.HexColor('#CBD5E1'),
        borderWidth=0.5,
        borderPadding=6,
        spaceBefore=4,
        spaceAfter=6
    )

    disclaimer_style = ParagraphStyle(
        'Disclaimer',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor('#991B1B'),
        backColor=colors.HexColor('#FEE2E2'),
        borderColor=colors.HexColor('#FCA5A5'),
        borderWidth=0.5,
        borderPadding=8,
        spaceBefore=10,
        spaceAfter=10
    )

    story = []

    # Title & Metadata
    story.append(Paragraph("Advanced AI Medical Intelligence Platform", title_style))
    story.append(Paragraph("<b>Technical Architecture, XAI & Evaluation Report</b> | Version 1.0.0 | July 2026", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#2563EB'), spaceAfter=12))

    # Executive Summary
    story.append(Paragraph("1. Executive Summary", h1_style))
    story.append(Paragraph(
        "The <b>Advanced AI Medical Intelligence Platform</b> is an end-to-end multi-modal artificial intelligence system "
        "designed for medical image classification, explainable visual localization, and automated clinical report generation. "
        "The system incorporates a pre-trained PyTorch <b>ResNet18</b> deep learning model for chest radiograph classification (Normal vs Pneumonia), "
        "<b>PyTorch-Grad-CAM</b> for gradient-weighted visual activation heatmaps, <b>Google Gemini (GenAI)</b> for automated clinical report synthesis, "
        "a <b>FastAPI</b> REST backend, an interactive <b>Streamlit</b> web dashboard, and a persistent <b>SQLite / SQLAlchemy</b> relational database.",
        body_style
    ))

    # Model Architecture
    story.append(Paragraph("2. Deep Learning Model Architecture", h1_style))
    story.append(Paragraph(
        "• <b>Backbone Network</b>: ResNet18 (Residual Neural Network with 18 layers)<br/>"
        "• <b>Transfer Learning</b>: Initialized with ImageNet pre-trained weights (`ResNet18_Weights.DEFAULT`).<br/>"
        "• <b>Classification Head</b>: Linear output layer (`model.fc`) modified from 1,000 classes to 2 target classes (`Normal` vs `Pneumonia`).<br/>"
        "• <b>Preprocessing Pipeline</b>: Bilinear resize to 224x224 RGB, normalized with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.",
        body_style
    ))

    # Grad-CAM XAI Engine
    story.append(Paragraph("3. Explainable AI (Grad-CAM) Engine", h1_style))
    story.append(Paragraph(
        "To provide visual interpretability, the platform implements Gradient-weighted Class Activation Mapping (Grad-CAM). "
        "Grad-CAM computes gradients of target diagnostic class logits with respect to feature maps of the final convolutional layer "
        "(<code>model.layer4[-1]</code>). The activation map is colormapped using OpenCV <code>COLORMAP_JET</code> and alpha-blended "
        "with the original radiograph to produce intuitive red-to-blue visual heatmaps highlighting suspicious pulmonary regions.",
        body_style
    ))

    # LLM & REST API
    story.append(Paragraph("4. LLM Report Generator & REST API Architecture", h1_style))
    story.append(Paragraph(
        "• <b>Google Gemini LLM Integration</b>: Utilizes the <code>google-genai</code> SDK (<code>gemini-2.5-flash</code>) to draft structured clinical reports containing <b>Findings</b>, <b>Impression</b>, <b>Recommended Next Steps</b>, and a mandatory <b>Safety Disclaimer</b>.<br/>"
        "• <b>FastAPI REST API</b>: Exposes <code>POST /api/analyze</code> for scan uploads and <code>GET /api/history</code> for persistent database logs.<br/>"
        "• <b>Interactive Dashboard</b>: Streamlit web UI featuring side-by-side original radiograph vs Grad-CAM heatmap overlay rendering.",
        body_style
    ))

    # Database Schema Table
    story.append(Paragraph("5. Relational Database Schema (`prediction_history`)", h1_style))
    
    table_data = [
        [Paragraph("<b>Column</b>", body_style), Paragraph("<b>Type</b>", body_style), Paragraph("<b>Description</b>", body_style)],
        [Paragraph("id", body_style), Paragraph("Integer (PK)", body_style), Paragraph("Autoincrement primary key", body_style)],
        [Paragraph("filename", body_style), Paragraph("String(255)", body_style), Paragraph("Name of uploaded radiograph file", body_style)],
        [Paragraph("prediction", body_style), Paragraph("String(50)", body_style), Paragraph("Diagnosis class ('Normal' / 'Pneumonia')", body_style)],
        [Paragraph("confidence", body_style), Paragraph("Float", body_style), Paragraph("Model confidence score percentage", body_style)],
        [Paragraph("llm_report", body_style), Paragraph("Text", body_style), Paragraph("Full Markdown AI clinical report payload", body_style)],
        [Paragraph("created_at", body_style), Paragraph("DateTime", body_style), Paragraph("UTC timestamp of evaluation", body_style)]
    ]
    
    t = Table(table_data, colWidths=[80, 80, 340])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#F1F5F9')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(t)
    story.append(Spacer(1, 10))

    # Regulatory Disclaimer
    story.append(Paragraph(
        "<b>REGULATORY SAFETY DISCLAIMER</b><br/>"
        "This software is designed for educational, research, and technical evaluation purposes only. "
        "It is not a certified medical device and must not be used as a standalone diagnostic tool. "
        "All predictions, Grad-CAM visual heatmaps, and AI clinical reports must be reviewed by a licensed healthcare professional.",
        disclaimer_style
    ))

    doc.build(story)
    print(f"SUCCESS: Generated PDF report at {pdf_filename}")
    return pdf_filename

if __name__ == "__main__":
    build_pdf_report()
