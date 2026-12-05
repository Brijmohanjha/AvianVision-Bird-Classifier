import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import matplotlib.cm as cm
import gradio as gr

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load("bird_model.pth", map_location=DEVICE)
CLASS_NAMES = checkpoint["class_names"]
IMBALANCE_RATIO = checkpoint.get("imbalance_ratio", 1.0)

# Rebuild exact architecture from train.py
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.35),
    nn.Linear(model.fc.in_features, 256),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(256, len(CLASS_NAMES))
)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()

# Hook for Grad-CAM on final convolutional block (layer4)
gradients = None
activations = None

def save_gradient(grad):
    global gradients
    gradients = grad

def forward_hook(module, inp, out):
    global activations
    activations = out
    out.register_hook(save_gradient)

model.layer4[-1].register_forward_hook(forward_hook)

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def analyze_bird(input_image):
    if input_image is None:
        return None, {}, "Please upload a bird photograph."

    pil_img = input_image.convert("RGB").resize((224, 224))
    tensor = preprocess(pil_img).unsqueeze(0).to(DEVICE)

    # Forward & Backward pass for Grad-CAM
    model.zero_grad()
    logits = model(tensor)
    probs = F.softmax(logits, dim=1)[0]
    pred_idx = torch.argmax(probs).item()

    logits[0, pred_idx].backward()

    # Generate Grad-CAM Heatmap
    pooled_grads = torch.mean(gradients, dim=[0, 2, 3])
    act = activations.detach()[0]
    for i in range(act.shape[0]):
        act[i, :, :] *= pooled_grads[i]

    heatmap = torch.mean(act, dim=0).cpu().numpy()
    heatmap = np.maximum(heatmap, 0)
    if np.max(heatmap) > 0:
        heatmap /= np.max(heatmap)

    # Overlay heatmap onto original bird photo
    heatmap_resized = np.array(Image.fromarray(np.uint8(heatmap * 255)).resize((224, 224)))
    colormap = cm.jet(heatmap_resized / 255.0)[:, :, :3]
    overlay = (0.55 * (np.array(pil_img) / 255.0) + 0.45 * colormap)
    overlay_img = Image.fromarray(np.uint8(np.clip(overlay, 0, 1) * 255))

    # Confidence dictionary for Gradio Label component
    confidence_dict = {CLASS_NAMES[i]: float(probs[i].item()) for i in range(len(CLASS_NAMES))}

    top_species = CLASS_NAMES[pred_idx]
    top_conf = probs[pred_idx].item() * 100
    status = (
        f"### Identified Species: **{top_species.upper()}** ({top_conf:.2f}% Confidence)\n"
        f"- **Architecture:** ResNet50 (2-Stage Fine-Tuned)\n"
        f"- **Imbalance Mitigation:** Inverse-Frequency Weighted Cross-Entropy ({IMBALANCE_RATIO:.2f}x skew handled)\n"
        f"- **Visual Proof:** Red/Yellow regions on the right show the exact beak/plumage features driving the CNN's decision."
    )

    return overlay_img, confidence_dict, status

demo = gr.Interface(
    fn=analyze_bird,
    inputs=gr.Image(type="pil", label="Upload Bird Photograph"),
    outputs=[
        gr.Image(type="pil", label="Grad-CAM CNN Attention Heatmap"),
        gr.Label(num_top_classes=len(CLASS_NAMES), label="Species Confidence Scores"),
        gr.Markdown(label="Model Diagnostics")
    ],
    title="AvianVision AI — Explainable Bird Species Classifier",
    description="Upload a photograph to classify bird species, inspect softmax confidence scores, and visualize CNN spatial attention via Grad-CAM.",
    examples=["test_bird.jpg"] if os.path.exists("test_bird.jpg") else None
)

if __name__ == "__main__":
    demo.launch()