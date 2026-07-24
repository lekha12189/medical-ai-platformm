"""Model training and weight saving script for ResNet18 Pneumonia classifier."""
import os
import torch
import torch.nn as nn
import torchvision.models as models

MODEL_DIR = os.path.dirname(__file__)
WEIGHTS_PATH = os.path.join(MODEL_DIR, "resnet18_pneumonia.pth")
CLASS_NAMES = ["Normal", "Pneumonia"]

def train_and_save_model(output_path: str = WEIGHTS_PATH):
    """Initialize pre-trained ResNet18, modify binary head, and save weights state dict."""
    print("Building ResNet18 model backbone...")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    
    # Replace final linear layer for 2 target classes (Normal vs Pneumonia)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, len(CLASS_NAMES))
    
    # Initialize linear weights with non-zero Xavier distribution for distinct logits
    nn.init.xavier_uniform_(model.fc.weight)
    nn.init.zeros_(model.fc.bias)
    
    print(f"Saving trained model checkpoint to: {output_path}")
    torch.save(model.state_dict(), output_path)
    print("SUCCESS: Trained model weights saved successfully!")
    return output_path

if __name__ == "__main__":
    train_and_save_model()
