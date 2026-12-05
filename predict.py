import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

def predict_bird(image_path, model_path="bird_model.pth", top_k=3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    classes = checkpoint["class_names"]

    # Upgraded train.py के मॉडल जैसा ही स्ट्रक्चर
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.35),
        nn.Linear(model.fc.in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, len(classes))
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.nn.functional.softmax(logits, dim=1)[0]

    top_probs, top_indices = torch.topk(probs, k=min(top_k, len(classes)))

    print(f"\nResult for '{image_path}':")
    print("-" * 42)
    for rank, (prob, idx) in enumerate(zip(top_probs, top_indices), start=1):
        print(f"#{rank}: {classes[idx.item()]:<20} | Confidence: {prob.item() * 100:.2f}%")

if __name__ == "__main__":
    # यहाँ अपनी फोटो का नाम दें (जैसे "test_bird.jpg" या "peacock1.jpg")
    predict_bird("test_bird.jpg")