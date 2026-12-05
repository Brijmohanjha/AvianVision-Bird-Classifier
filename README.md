# AvianVision AI — Explainable Bird Species Classification

An end-to-end deep learning system for fine-grained bird species classification featuring **Two-Stage Transfer Learning (ResNet50)**, **Class Imbalance Mitigation**, and **Grad-CAM Visual Explainability** via an interactive Gradio web interface.

## Key Engineering Highlights
- **Two-Stage Fine-Tuning (`train.py`):** Warmup training of the custom classifier head followed by unfreezing `layer4` of ResNet50 for fine-grained plumage and beak feature adaptation.
- **Class Imbalance Handling:** Applies inverse-frequency class weights in `CrossEntropyLoss` and evaluates performance using **Balanced Accuracy** alongside macro F1-scores.
- **Visual Explainability (`app.py`):** Uses **Grad-CAM (Gradient-weighted Class Activation Mapping)** to generate spatial attention heatmaps proving the model focuses on avian anatomy rather than background noise.
- **Automated Diagnostics:** Generates `class_distribution.png`, `training_curves.png`, and `confusion_matrix.png` during training.

## Project Structure
├── train.py               # Two-stage training pipeline & diagnostic chart generation
├── app.py                 # Interactive Gradio web app with Grad-CAM heatmaps
├── predict.py             # CLI inference script
├── requirements.txt       # Python dependencies
├── class_distribution.png # Training dataset skew visualization
├── training_curves.png    # Loss and balanced accuracy progression
└── confusion_matrix.png   # Validation confusion matrix

## How to Run Locally
1. Install dependencies:
   pip install -r requirements.txt
2. Train the model and generate evaluation plots:
   python train.py
3. Launch the interactive web UI:
   python app.py
   ## Model Evaluation & Diagnostics
![Class Distribution](class_distribution.png)
![Training Curves](training_curves.png)
![Confusion Matrix](confusion_matrix.png)
