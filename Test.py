# simple_predict.py - Just select file and get prediction
import os
import torch
import torch.nn.functional as F
import kornia.augmentation as K
import tkinter as tk
from tkinter import filedialog, messagebox

# Import your classes from the training script
try:
    from main import ImprovedSkateModel, VideoPreprocessor, SEQUENCE_LENGTH, LABELS
except ImportError:
    print("Error: Could not import from main.py")
    print("Make sure main.py with ImprovedSkateModel is in the same directory")
    exit()

MODEL_PATH = "SkateModel.pt"


def build_transform(device):
    """Same transform used during training"""
    return torch.nn.Sequential(
        K.Resize(size=(224, 224)),
        K.RandomGrayscale(p=0.1),
        K.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.05),
        K.Normalize(
            mean=torch.tensor([0.485, 0.456, 0.406]),
            std=torch.tensor([0.229, 0.224, 0.225])
        )
    ).to(device)


def load_model(device):
    """Load the trained model"""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    print("Loading model...")
    checkpoint = torch.load(MODEL_PATH, map_location=device)

    # Create model
    model = ImprovedSkateModel(
        num_classes=len(LABELS),
        sequence_length=SEQUENCE_LENGTH
    ).to(device)

    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    return model, checkpoint


def predict_video(video_path, model, device, transform):
    """Run prediction on a video file"""
    print(f"Processing video: {os.path.basename(video_path)}")

    # Create preprocessor
    preprocessor = VideoPreprocessor(
        device=device,
        transform=transform,
        cache_dir="prediction_cache"
    )

    # Extract features
    print("Extracting features...")
    features = preprocessor.extract_and_cache_features(video_path)  # [T, 2048]

    # Add batch dimension and move to device
    x = features.unsqueeze(0).to(device)  # [1, T, 2048]

    # Run prediction
    print("Running prediction...")
    with torch.no_grad():
        output = model(x)  # [1, num_classes]
        probabilities = F.softmax(output, dim=1)[0]  # [num_classes]

    # Get top prediction
    pred_idx = torch.argmax(probabilities).item()
    predicted_trick = LABELS[pred_idx]
    confidence = probabilities[pred_idx].item()

    # Get top 3 for additional info
    top3_values, top3_indices = torch.topk(probabilities, 3)
    top3_results = [
        (LABELS[idx.item()], val.item())
        for idx, val in zip(top3_indices, top3_values)
    ]

    return predicted_trick, confidence, top3_results


def main():
    """Main function - select file and predict"""

    # Hide the root tkinter window
    root = tk.Tk()
    root.withdraw()

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    try:
        model, checkpoint = load_model(device)
        transform = build_transform(device)
        print("Model loaded successfully!")
    except Exception as e:
        messagebox.showerror("Error", f"Failed to load model:\n{e}")
        return

    # Select video file
    video_path = filedialog.askopenfilename(
        title="Select a video to classify",
        filetypes=[
            ("Video files", "*.mp4 *.mov *.avi *.mkv *.wmv"),
            ("All files", "*.*")
        ]
    )

    if not video_path:
        print("No file selected. Exiting.")
        return

    # Run prediction
    try:
        predicted_trick, confidence, top3 = predict_video(video_path, model, device, transform)

        # Format results
        result_text = f"🛹 SKATEBOARD TRICK PREDICTION 🛹\n\n"
        result_text += f"Video: {os.path.basename(video_path)}\n\n"
        result_text += f"🎯 PREDICTION: {predicted_trick}\n"
        result_text += f"📊 CONFIDENCE: {confidence:.1%}\n\n"
        result_text += f"🏆 TOP 3 PREDICTIONS:\n"
        for i, (trick, conf) in enumerate(top3, 1):
            result_text += f"{i}. {trick}: {conf:.1%}\n"

        # Show result
        print("\n" + "=" * 50)
        print(result_text)
        print("=" * 50)

        messagebox.showinfo("Prediction Result", result_text)

    except Exception as e:
        error_msg = f"Prediction failed:\n{e}"
        print(f"Error: {error_msg}")
        messagebox.showerror("Prediction Error", error_msg)


if __name__ == "__main__":
    main()