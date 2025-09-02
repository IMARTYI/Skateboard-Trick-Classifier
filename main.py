# Key fixes for the skateboarding trick classification model

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as transforms
import torchvision.models as models
import numpy as np
import cv2
from sklearn.preprocessing import LabelBinarizer
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import kornia.augmentation as K
import torch.nn.functional as F
from torchvision.io import read_video
import argparse
import pickle
from pathlib import Path

SEQUENCE_LENGTH = 30
SOFTMAX = True
best_acc = 0

MODEL_PATH = 'SkateModel.pt'


class VideoPreprocessor:
    """Handles preprocessing of all videos before training"""

    def __init__(self, device='cpu', transform=None, cache_dir='preprocessed_features'):
        self.device = device
        self.transform = transform
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)

        # Initialize CNN feature extractor
        self.cnn = models.resnet50(pretrained=True)
        self.cnn = nn.Sequential(*list(self.cnn.children())[:-1])
        self.cnn.eval()
        self.cnn.to(self.device)

        for param in self.cnn.parameters():
            param.requires_grad = False

    def extract_frames(self, video_path, num_frames=SEQUENCE_LENGTH):
        """Extract frames using torchvision.io.read_video with GPU preprocessing"""
        try:
            video_tensor, audio, info = read_video(video_path, pts_unit='sec')
            total_frames = video_tensor.shape[0]

            if total_frames == 0:
                dummy_frame = torch.zeros((3, 224, 224))
                frames = torch.stack([dummy_frame] * num_frames)
                return frames.to(self.device)

            step = max(1, total_frames // num_frames)
            frame_indices = torch.arange(0, total_frames, step)[:num_frames]
            sampled_frames = video_tensor[frame_indices]
            sampled_frames = sampled_frames.float() / 255.0
            sampled_frames = sampled_frames.permute(0, 3, 1, 2)
            sampled_frames = sampled_frames.to(self.device)

            if sampled_frames.shape[0] < num_frames:
                frames_needed = num_frames - sampled_frames.shape[0]
                if sampled_frames.shape[0] > 0:
                    repeat_indices = torch.arange(frames_needed) % sampled_frames.shape[0]
                    additional_frames = sampled_frames[repeat_indices]
                    sampled_frames = torch.cat([sampled_frames, additional_frames], dim=0)
                else:
                    dummy_frame = torch.zeros((3, 224, 224), device=self.device)
                    sampled_frames = torch.stack([dummy_frame] * num_frames)

            if self.transform:
                sampled_frames = self.transform(sampled_frames)

            return sampled_frames

        except Exception as e:
            print(f"Error processing video {video_path}: {e}")
            dummy_frame = torch.zeros((3, 224, 224), device=self.device)
            frames = torch.stack([dummy_frame] * num_frames)
            return frames

    def get_cache_path(self, video_path):
        """Generate cache file path for a video"""
        video_name = Path(video_path).stem
        return self.cache_dir / f"{video_name}_features.pt"

    def extract_and_cache_features(self, video_path):
        """Extract features from a single video and cache them"""
        cache_path = self.get_cache_path(video_path)

        if cache_path.exists():
            try:
                return torch.load(cache_path, map_location='cpu')
            except:
                print(f"Failed to load cached features for {video_path}, reprocessing...")

        frames = self.extract_frames(video_path)

        with torch.no_grad():
            features = self.cnn(frames).squeeze(-1).squeeze(-1)

        padded_features = torch.zeros(SEQUENCE_LENGTH, 2048)
        padded_features[:features.size(0)] = features.cpu()

        torch.save(padded_features, cache_path)
        return padded_features

    def preprocess_all_videos(self, video_paths, force_recompute=False):
        """Preprocess all videos and return cached features"""
        if force_recompute:
            print("Force recomputing all features...")
            for cache_file in self.cache_dir.glob("*.pt"):
                cache_file.unlink()

        all_features = []

        print(f"Preprocessing {len(video_paths)} videos...")
        for video_path in tqdm(video_paths, desc="Processing videos"):
            features = self.extract_and_cache_features(video_path)
            all_features.append(features)

        print(f"Preprocessing complete! Features cached in {self.cache_dir}")
        return all_features


class PreprocessedFeatureDataset(Dataset):
    def __init__(self, video_paths, labels, preprocessor, device='cpu'):
        self.video_paths = video_paths
        self.labels = labels
        self.device = device
        self.preprocessor = preprocessor
        self.features = self.preprocessor.preprocess_all_videos(video_paths)

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        features = self.features[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return features, label


# FIXED: Simpler and more stable attention mechanism
class ImprovedAttention(nn.Module):
    def __init__(self, feature_dim=512, attention_dim=128):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1, bias=False)
        )

    def forward(self, x):
        # x shape: [batch, sequence, features]
        attention_scores = self.attention(x)  # [batch, sequence, 1]
        attention_weights = F.softmax(attention_scores, dim=1)  # [batch, sequence, 1]
        weighted_features = x * attention_weights  # [batch, sequence, features]
        return weighted_features.sum(dim=1)  # [batch, features]


# FIXED: Completely redesigned model architecture
class ImprovedSkateModel(nn.Module):
    def __init__(self, num_classes, sequence_length=30, feature_dim=2048):
        super().__init__()
        self.sequence_length = sequence_length

        # Feature projection to reduce dimensionality
        self.feature_proj = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # LSTM with proper configuration
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=256,
            num_layers=2,  # Increased layers
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )

        # Improved attention mechanism
        self.attention = ImprovedAttention(feature_dim=512, attention_dim=128)  # 512 = 256*2 (bidirectional)

        # Classification head with proper normalization
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),  # 512 = 256*2 (bidirectional)
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param.data)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param.data)
                    elif 'bias' in name:
                        param.data.fill_(0)

    def forward(self, x):
        batch_size, seq_len, feat_dim = x.shape

        # Project features through all time steps
        x_reshaped = x.view(-1, feat_dim)  # [batch*seq, feat_dim]
        x_proj = self.feature_proj(x_reshaped)  # [batch*seq, 512]
        x_proj = x_proj.view(batch_size, seq_len, -1)  # [batch, seq, 512]

        # LSTM processing
        lstm_out, _ = self.lstm(x_proj)  # [batch, seq, 512]

        # Attention pooling
        attended_features = self.attention(lstm_out)  # [batch, 512]

        # Classification
        output = self.classifier(attended_features)

        return output


LABELS = ['5050grind', '50grind', 'Backside180', 'BacksideAir', 'Benihana', 'Boardslide', 'Boneless180', 'Hardflip',
          'Impossible', 'Kickflip', 'Manual', 'Ollie', 'Shuvit', 'Smithgrind', 'Treflip']

label_to_id = {label: idx for idx, label in enumerate(LABELS)}
id_to_label = {idx: label for idx, label in enumerate(LABELS)}
number_of_classes = len(LABELS)


def calculate_class_weights(labels):
    """Calculate class weights for imbalanced dataset"""
    from collections import Counter
    class_counts = Counter(labels)
    total_samples = len(labels)

    # Calculate inverse frequency weights
    class_weights = []
    for i in range(number_of_classes):
        count = class_counts.get(i, 1)  # avoid division by zero
        weight = total_samples / (number_of_classes * count)
        class_weights.append(weight)

    return torch.FloatTensor(class_weights)


if __name__ == "__main__":
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA GPU")
        print(f"GPU: {torch.cuda.get_device_name()}")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    print("Device: ", device)

    # FIXED: Reduced augmentation intensity
    kornia_transform = torch.nn.Sequential(
        K.Resize(size=(224, 224)),
        K.RandomGrayscale(p=0.1),  # Reduced from 0.2
        K.ColorJitter(
            brightness=0.1,  # Reduced from 0.3
            contrast=0.1,  # Reduced from 0.3
            saturation=0.05,  # Reduced from 0.1
            hue=0.05  # Reduced from 0.1
        ),
        K.Normalize(
            mean=torch.tensor([0.485, 0.456, 0.406]),
            std=torch.tensor([0.229, 0.224, 0.225])
        )
    ).to(device)

    BASE_PATH = os.path.join(os.path.dirname(__file__), 'tricks')


    def create_balanced_sampler(labels):
        class_counts = Counter(labels)

        # Calculate weight for each sample (inverse of class frequency)
        sample_weights = []
        for label in labels:
            # Weight = 1 / (frequency of this class)
            weight = 1.0 / class_counts[label]
            sample_weights.append(weight)

        print(" BALANCED SAMPLING WEIGHTS:")
        for class_id, count in class_counts.items():
            class_name = id_to_label[class_id]
            weight = 1.0 / count
            print(f"  {class_name:<15}: {count} samples, weight: {weight:.4f}")

        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),  # Same number of total samples
            replacement=True  # Allow resampling
        )
        return sampler

    def get_all_video_paths_and_labels(base_path):
        video_paths = []
        labels = []

        for root, _, files in os.walk(base_path):
            for file in files:
                if file.endswith(".mov"):
                    full_path = os.path.join(root, file)
                    video_paths.append(full_path)
                    labels.append(os.path.basename(os.path.dirname(full_path)))

        encoded_labels = [label_to_id[label] for label in labels]
        return video_paths, encoded_labels


    # Get data
    all_video_paths, all_encoded_labels = get_all_video_paths_and_labels(BASE_PATH)
    print(f"Found {len(all_video_paths)} videos")

    # Print class distribution
    from collections import Counter

    class_counts = Counter(all_encoded_labels)
    print("Class distribution:")
    for label_id, count in sorted(class_counts.items()):
        print(f"  {id_to_label[label_id]}: {count} videos")

    # Split data
    train_videos, test_videos, train_labels, test_labels = train_test_split(
        all_video_paths,
        all_encoded_labels,
        test_size=0.2,
        random_state=42,
        stratify=all_encoded_labels
    )

    print(f"Training videos: {len(train_videos)}")
    print(f"Test videos: {len(test_videos)}")

    # Initialize preprocessor
    preprocessor = VideoPreprocessor(device=device, transform=kornia_transform,
                                     cache_dir='preprocessed_features')

    # Create datasets
    print("Creating training dataset...")
    train_dataset = PreprocessedFeatureDataset(train_videos, train_labels, preprocessor, device=device)

    print("Creating test dataset...")
    test_dataset = PreprocessedFeatureDataset(test_videos, test_labels, preprocessor, device=device)

    # FIXED: Increased batch size and adjusted data loading
    BATCH_SIZE = 8  # Increased from 4\

    balanced_sample = create_balanced_sampler(train_labels)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True, sampler=balanced_sample )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # FIXED: Use improved model
    model = ImprovedSkateModel(num_classes=number_of_classes, sequence_length=SEQUENCE_LENGTH).to(device)

    # FIXED: Use weighted loss for class imbalance
    class_weights = calculate_class_weights(train_labels).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # FIXED: Better optimizer settings
    optimizer = optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-4)

    # FIXED: Add learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10)

    # Model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # FIXED: Better training loop with validation
    EPOCHS = 20
    train_losses = []
    test_accuracies = []
    best_acc = 0

    print(f"\nStarting training...")
    for epoch in range(EPOCHS):
        # Training phase
        model.train()
        total_loss = 0
        correct_train = 0
        total_train = 0

        for batch_idx, (X_batch, y_batch) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")):
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            optimizer.zero_grad()
            output = model(X_batch)
            loss = criterion(output, y_batch)
            loss.backward()

            # FIXED: Add gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            total_loss += loss.item()

            # Calculate training accuracy
            pred = torch.argmax(output, dim=1)
            correct_train += (pred == y_batch).sum().item()
            total_train += y_batch.size(0)

        avg_loss = total_loss / len(train_loader)
        train_acc = correct_train / total_train
        train_losses.append(avg_loss)

        # Evaluation phase
        model.eval()
        correct = 0
        total = 0
        test_loss = 0

        with torch.no_grad():
            for X_test, y_test in test_loader:
                X_test = X_test.to(device, non_blocking=True)
                y_test = y_test.to(device, non_blocking=True)
                output = model(X_test)
                test_loss += criterion(output, y_test).item()
                pred = torch.argmax(output, dim=1)
                correct += (pred == y_test).sum().item()
                total += y_test.size(0)

        accuracy = correct / total
        test_accuracies.append(accuracy)
        avg_test_loss = test_loss / len(test_loader)

        # Update learning rate
        scheduler.step(accuracy)

        print(
            f"Epoch {epoch + 1} — Train Loss: {avg_loss:.4f}, Train Acc: {train_acc:.4f}, Test Loss: {avg_test_loss:.4f}, Test Accuracy: {accuracy:.4f}")

        # Save best model
        if accuracy > best_acc:
            print(f"\nBest Accuracy found: {accuracy:.4f}. Saving model...")
            best_acc = accuracy
            torch.save({
                "model_state": model.state_dict(),
                "classes": LABELS,
                "sequence_length": SEQUENCE_LENGTH,
                "applies_softmax": SOFTMAX,
                "model_type": "ImprovedSkateModel"  # Add model type for loading
            }, MODEL_PATH)
            print(f"Saved new best model: acc={best_acc:.4f} → {MODEL_PATH}")

        if torch.cuda.is_available():
            print(f"GPU Memory: {torch.cuda.memory_allocated() / 1024 ** 2:.1f} MB")

    # Plot results
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')

    plt.subplot(1, 2, 2)
    plt.plot(test_accuracies)
    plt.title('Test Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.tight_layout()
    plt.show()

    print(f"\nTraining completed. Best accuracy: {best_acc:.4f}")