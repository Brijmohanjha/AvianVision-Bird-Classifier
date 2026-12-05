import os
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import classification_report, balanced_accuracy_score, confusion_matrix

def main():
    DATA_DIR = "."
    BATCH_SIZE = 4
    WARMUP_EPOCHS = 6
    FINETUNE_EPOCHS = 6
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on Device: {DEVICE}")

    # 1. Transforms with Strong Augmentation for Minority Classes
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_transforms)
    val_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "val"), transform=val_transforms)

    class_names = train_dataset.classes
    num_classes = len(class_names)

    # 2. Class Imbalance Analysis & Visualization
    class_counts = Counter(train_dataset.targets)
    counts_list = [class_counts[i] for i in range(num_classes)]
    imbalance_ratio = max(counts_list) / max(1, min(counts_list))

    print("\n--- Class Imbalance Diagnostics ---")
    for name, count in zip(class_names, counts_list):
        print(f"  {name:<15}: {count} samples")
    print(f"  Imbalance Ratio (Max/Min): {imbalance_ratio:.2f}x\n")

    # Save Class Distribution Chart for Judges
    plt.figure(figsize=(7, 4))
    bars = plt.bar(class_names, counts_list, color=["#2b5c8f", "#388e3c", "#d95f02"][:num_classes])
    plt.title(f"Training Class Distribution (Imbalance Ratio: {imbalance_ratio:.2f}x)", fontweight="bold")
    plt.ylabel("Number of Images")
    for bar in bars:
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 str(int(bar.get_height())), ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig("class_distribution.png", dpi=200)
    plt.close()

    # Inverse Frequency Class Weights
    total_samples = len(train_dataset)
    class_weights = [total_samples / (num_classes * class_counts[i]) for i in range(num_classes)]
    class_weights_tensor = torch.FloatTensor(class_weights).to(DEVICE)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 3. Build ResNet50 Backbone
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False

    model.fc = nn.Sequential(
        nn.Dropout(0.35),
        nn.Linear(model.fc.in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes)
    )
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=1e-4)

    history = {"train_loss": [], "bal_acc": []}
    total_epochs = WARMUP_EPOCHS + FINETUNE_EPOCHS

    # 4. Two-Stage Training Loop
    for epoch in range(total_epochs):
        # Stage 2: Unfreeze top convolutional block (layer4) for fine-grained bird features
        if epoch == WARMUP_EPOCHS:
            print("\n>>> Stage 2: Unfreezing ResNet50 'layer4' for fine-grained plumage tuning <<<")
            for param in model.layer4.parameters():
                param.requires_grad = True
            optimizer = optim.AdamW([
                {"params": model.layer4.parameters(), "lr": 1e-4},
                {"params": model.fc.parameters(), "lr": 5e-4}
            ], weight_decay=1e-4)

        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)

        epoch_loss = running_loss / len(train_dataset)

        # Validation
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        bal_acc = balanced_accuracy_score(all_labels, all_preds)
        history["train_loss"].append(epoch_loss)
        history["bal_acc"].append(bal_acc)

        stage = "Stage 1 (Head)" if epoch < WARMUP_EPOCHS else "Stage 2 (Fine-Tune)"
        print(f"Epoch {epoch+1:02d}/{total_epochs} [{stage}] | Loss: {epoch_loss:.4f} | Balanced Acc: {bal_acc*100:.2f}%")

    # Save Checkpoint
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "imbalance_ratio": imbalance_ratio
    }, "bird_model.pth")

    # 5. Save Training Curves & Confusion Matrix
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(range(1, total_epochs + 1), history["train_loss"], "o-", color="#d95f02", label="Weighted Train Loss")
    ax1.axvline(WARMUP_EPOCHS + 0.5, color="gray", linestyle="--", label="Layer4 Unfrozen")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss", color="#d95f02")
    ax2 = ax1.twinx()
    ax2.plot(range(1, total_epochs + 1), [a * 100 for a in history["bal_acc"]], "s-", color="#1b9e77", label="Balanced Accuracy (%)")
    ax2.set_ylabel("Balanced Accuracy (%)", color="#1b9e77")
    plt.title("Two-Stage Transfer Learning Performance", fontweight="bold")
    fig.tight_layout()
    plt.savefig("training_curves.png", dpi=200)
    plt.close()

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Validation Confusion Matrix", fontweight="bold")
    plt.xlabel("Predicted Species")
    plt.ylabel("Actual Species")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=200)
    plt.close()

    print("\n--- Final Classification Report ---")
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4, zero_division=0))
    print("Saved charts: 'class_distribution.png', 'training_curves.png', 'confusion_matrix.png'")

if __name__ == "__main__":
    main()