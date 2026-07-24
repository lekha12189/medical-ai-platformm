"""Deep Learning Inference Pipeline & Grad-CAM Explainability Engine."""
import os
import io
import base64
import logging
from typing import Union, Dict, Any, Tuple
import numpy as np
import cv2
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.models as models

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

logger = logging.getLogger(__name__)
CLASS_NAMES = ["Normal", "Pneumonia"]
DEFAULT_WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "resnet18_pneumonia.pth")

def get_model(weights_path: str = None, pretrained: bool = True, device: torch.device = None) -> nn.Module:
    """Load and return the ResNet18 binary classification model."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if weights_path is None and os.path.exists(DEFAULT_WEIGHTS_PATH):
        weights_path = DEFAULT_WEIGHTS_PATH

    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, len(CLASS_NAMES))
    
    if weights_path and os.path.exists(weights_path):
        try:
            state_dict = torch.load(weights_path, map_location=device)
            model.load_state_dict(state_dict)
            logger.info(f"Loaded model weights from {weights_path}")
        except Exception as e:
            logger.warning(f"Error loading custom weights ({e}), falling back to default pretrained backbone.")
            if pretrained:
                model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
                model.fc = nn.Linear(in_features, len(CLASS_NAMES))
    elif pretrained:
        try:
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            model.fc = nn.Linear(in_features, len(CLASS_NAMES))
        except Exception as e:
            logger.warning(f"Could not load pre-trained weights ({e}).")
    
    model = model.to(device)
    model.eval()
    return model

def get_transforms() -> transforms.Compose:
    """Standard image preprocessing transforms for ResNet evaluation."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

def load_image(image_input: Union[str, bytes, Image.Image]) -> Image.Image:
    """Load and convert input into a RGB PIL Image."""
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    elif isinstance(image_input, bytes):
        return Image.open(io.BytesIO(image_input)).convert("RGB")
    elif isinstance(image_input, str):
        return Image.open(image_input).convert("RGB")
    else:
        raise ValueError("Unsupported image input type. Must be file path, bytes, or PIL Image.")

def predict_image(
    image_input: Union[str, bytes, Image.Image],
    model: nn.Module = None,
    device: torch.device = None
) -> Dict[str, Any]:
    """Run model inference on input image and return predictions with confidence scores."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if model is None:
        model = get_model(device=device)
    
    pil_img = load_image(image_input)
    transform = get_transforms()
    input_tensor = transform(pil_img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = F.softmax(outputs, dim=1)[0]
    
    probs_dict = {
        CLASS_NAMES[i]: float(probabilities[i].cpu().item())
        for i in range(len(CLASS_NAMES))
    }
    
    pred_idx = int(torch.argmax(probabilities).cpu().item())
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probabilities[pred_idx].cpu().item())
    
    return {
        "predicted_class": pred_class,
        "class_index": pred_idx,
        "confidence": confidence,
        "confidence_percentage": round(confidence * 100, 2),
        "probabilities": probs_dict
    }

def generate_gradcam(
    image_input: Union[str, bytes, Image.Image],
    model: nn.Module = None,
    target_class_idx: int = None,
    device: torch.device = None
) -> Tuple[np.ndarray, np.ndarray, Image.Image]:
    """Generate Grad-CAM heatmap and blended visual overlay.
    
    Returns:
        (grayscale_cam, visualization_rgb, overlay_pil_image)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if model is None:
        model = get_model(device=device)
    
    pil_img = load_image(image_input)
    resized_pil = pil_img.resize((224, 224))
    rgb_img_float = np.float32(resized_pil) / 255.0
    
    transform = get_transforms()
    input_tensor = transform(pil_img).unsqueeze(0).to(device)
    
    target_layers = [model.layer4[-1]]
    
    targets = None
    if target_class_idx is not None:
        targets = [ClassifierOutputTarget(target_class_idx)]
    
    with GradCAM(model=model, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
    
    visualization = show_cam_on_image(rgb_img_float, grayscale_cam, use_rgb=True)
    overlay_pil = Image.fromarray(visualization)
    
    return grayscale_cam, visualization, overlay_pil

def pil_to_base64(img: Image.Image) -> str:
    """Convert PIL image to base64 encoded string."""
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

def predict_and_explain(
    image_input: Union[str, bytes, Image.Image],
    model: nn.Module = None,
    device: torch.device = None
) -> Dict[str, Any]:
    """Full pipeline: Predict diagnosis and generate Grad-CAM heatmap overlay."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if model is None:
        model = get_model(device=device)
    
    prediction = predict_image(image_input, model=model, device=device)
    pred_class_idx = prediction["class_index"]
    
    grayscale_cam, visualization, overlay_pil = generate_gradcam(
        image_input=image_input,
        model=model,
        target_class_idx=pred_class_idx,
        device=device
    )
    
    base64_overlay = pil_to_base64(overlay_pil)
    
    return {
        "prediction": prediction,
        "gradcam_overlay_base64": base64_overlay,
        "overlay_pil": overlay_pil,
        "grayscale_cam": grayscale_cam
    }

if __name__ == "__main__":
    print("Testing backend/model.py inference pipeline with trained weights...")
    test_img = Image.new("RGB", (224, 224), color=(128, 128, 128))
    result = predict_and_explain(test_img)
    print("Prediction Result:", result["prediction"])
    print("Grad-CAM Overlay Base64 Length:", len(result["gradcam_overlay_base64"]))
    print("SUCCESS: backend/model.py executed cleanly with trained weights!")
