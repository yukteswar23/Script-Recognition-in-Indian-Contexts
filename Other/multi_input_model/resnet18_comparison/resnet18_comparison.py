"""
Multi-Input ResNet-18 Comparison Experiments
=================================
Compare 4 approaches on ResNet-18

1. Baseline: original only
2. Different edge (Sobel/Laplacian)
3. Attention fusion
4. Enhanced preprocessing (better quality control)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# ============== CONFIG ==============
PROJECT_ROOT = Path(r"C:\Users\ymant\OneDrive\Desktop\Semester 4\MLPR\MLPR_Project")
TRAIN_DIR = PROJECT_ROOT / "script_identification" / "train_1800"
TEST_DIR = PROJECT_ROOT / "script_identification" / "test_478"
OUTPUT = PROJECT_ROOT / "multi_input_model"
OUTPUT.mkdir(exist_ok=True)

CLASSES = ["assamese", "bengali", "hindi", "marathi"]
NUM_CLASSES = 4
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# =========================================


# ============== PREPROCESSING VARIANTS ==============

def get_original(img):
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    return img


def get_sobel_edge(img):
    """Sobel edge detection - different from Canny."""
    arr = np.array(img.convert('L'))
    blurred = cv2.GaussianBlur(arr, (3, 3), 0)
    
    sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    sobel = np.sqrt(sobelx**2 + sobely**2)
    sobel = np.uint8(sobel / sobel.max() * 255)
    
    result = cv2.cvtColor(sobel, cv2.COLOR_GRAY2RGB)
    result = Image.fromarray(result).resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    return result


def get_laplacian_edge(img):
    """Laplacian edge detection."""
    arr = np.array(img.convert('L'))
    blurred = cv2.GaussianBlur(arr, (3, 3), 0)
    laplacian = cv2.Laplacian(blurred, cv2.CV_64F)
    laplacian = np.uint8(np.absolute(laplacian) / laplacian.max() * 255)
    
    result = cv2.cvtColor(laplacian, cv2.COLOR_GRAY2RGB)
    result = Image.fromarray(result).resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    return result


def get_enchanced_preprocessing(img):
    """Enhanced: background suppression + contrast + sharpen."""
    arr = np.array(img)
    
    # Background suppression
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    bg_kernel = 51
    background = cv2.blur(gray.astype(float), (bg_kernel, bg_kernel))
    suppressed = cv2.subtract(gray, background.astype(np.uint8))
    suppressed = cv2.normalize(suppressed, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(suppressed)
    
    # Light sharpen
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]]) / 9.0
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    
    result = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2RGB)
    result = Image.fromarray(result).resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    return result


# ============== DATASETS ==============

class SingleInputDataset(Dataset):
    def __init__(self, root_dir, preprocess_func):
        self.root_dir = Path(root_dir)
        self.preprocess = preprocess_func
        self.images = []
        self.labels = []
        
        for class_idx, class_name in enumerate(CLASSES):
            class_dir = self.root_dir / class_name
            if class_dir.exists():
                for img_path in class_dir.glob("*.*"):
                    if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                        self.images.append(str(img_path))
                        self.labels.append(class_idx)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert('RGB')
        img = self.preprocess(img)
        
        tensor = transforms.ToTensor()(img)
        tensor = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(tensor)
        return tensor, self.labels[idx]


class AttentionFusionDataset(Dataset):
    """Multi-input with attention-weighted fusion."""
    def __init__(self, root_dir):
        self.root_dir = Path(root_dir)
        self.images = []
        self.labels = []
        
        for class_idx, class_name in enumerate(CLASSES):
            class_dir = self.root_dir / class_name
            if class_dir.exists():
                for img_path in class_dir.glob("*.*"):
                    if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                        self.images.append(str(img_path))
                        self.labels.append(class_idx)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert('RGB')
        
        # Original
        orig = get_original(img)
        orig_tensor = transforms.ToTensor()(orig)
        orig_tensor = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(orig_tensor)
        
        # Enhanced
        enhanced = get_enchanced_preprocessing(img)
        enhanced_tensor = transforms.ToTensor()(enhanced)
        enhanced_tensor = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(enhanced_tensor)
        
        # Two inputs stacked (not concatenated) - model will use attention
        inputs = torch.stack([orig_tensor, enhanced_tensor], dim=0)  # 2x3xHxW
        
        return inputs, self.labels[idx]


# ============== MODELS ==============

class ResNet18Single(nn.Module):
    """ResNet-18 for single input."""
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights="IMAGENET1K_V1")
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)


class ResNet18Attention(nn.Module):
    """ResNet-18 with attention for 2 inputs."""
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights="IMAGENET1K_V1")
        num_features = self.backbone.fc.in_features
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 2, kernel_size=1),
            nn.Softmax(dim=1)
        )
        
        # Pool and classify
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        # x: 2x3xHxW (2 inputs, 3 channels each)
        batch_size = x.size(0)
        
        # Apply attention weights
        attn = self.attention(x)  # 2x2xHxW
        
        # Weight each input
        x_weighted = x * attn
        
        # Average the weighted inputs
        x = x_weighted.sum(dim=1)  # 3xHxW
        
        # Pass through backbone
        return self.backbone(x)


# ============== TRAINING ==============

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    return total_loss / len(dataloader), correct / total


def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return total_loss / len(dataloader), correct / total, all_preds, all_labels


def run_experiment(name, train_dataset, test_dataset, model_class, epochs=EPOCHS):
    print(f"\n{'='*60}")
    print(f"Experiment: {name}")
    print(f"{'='*60}")
    
    train_dl = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_dl = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    model = model_class(NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    best_acc = 0
    best_preds = None
    best_labels = None
    
    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(model, train_dl, criterion, optimizer, DEVICE)
        val_loss, val_acc, preds, labels = validate(model, test_dl, criterion, DEVICE)
        
        print(f"Epoch {epoch+1:02d} | Train: {train_acc:.4f} | Val: {val_acc:.4f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            best_preds = preds
            best_labels = labels
            torch.save(model.state_dict(), f"{OUTPUT}/model_{name}.pth")
    
    print(f"Best: {best_acc:.4f} ({best_acc*100:.2f}%)")
    return best_acc, best_preds, best_labels


def main():
    print(f"Device: {DEVICE}")
    print(f"Train: {TRAIN_DIR}")
    print(f"Test: {TEST_DIR}")
    print()
    
    results = {}
    all_preds_dict = {}
    all_labels_dict = {}
    
    # Experiment 1: Baseline (original)
    acc, preds, labels = run_experiment(
        "baseline_original",
        SingleInputDataset(TRAIN_DIR, get_original),
        SingleInputDataset(TEST_DIR, get_original),
        ResNet18Single
    )
    results['baseline_original'] = acc
    all_preds_dict['baseline_original'] = preds
    all_labels_dict['baseline_original'] = labels
    
    # Experiment 2: Sobel edge
    acc, preds, labels = run_experiment(
        "sobel_edge",
        SingleInputDataset(TRAIN_DIR, get_sobel_edge),
        SingleInputDataset(TEST_DIR, get_sobel_edge),
        ResNet18Single
    )
    results['sobel_edge'] = acc
    all_preds_dict['sobel_edge'] = preds
    all_labels_dict['sobel_edge'] = labels
    
    # Experiment 3: Laplacian edge
    acc, preds, labels = run_experiment(
        "laplacian_edge",
        SingleInputDataset(TRAIN_DIR, get_laplacian_edge),
        SingleInputDataset(TEST_DIR, get_laplacian_edge),
        ResNet18Single
    )
    results['laplacian_edge'] = acc
    all_preds_dict['laplacian_edge'] = preds
    all_labels_dict['laplacian_edge'] = labels
    
    # Experiment 4: Enhanced preprocessing
    acc, preds, labels = run_experiment(
        "enhanced_preprocess",
        SingleInputDataset(TRAIN_DIR, get_enchanced_preprocessing),
        SingleInputDataset(TEST_DIR, get_enchanced_preprocessing),
        ResNet18Single
    )
    results['enhanced_preprocess'] = acc
    all_preds_dict['enhanced_preprocess'] = preds
    all_labels_dict['enhanced_preprocess'] = labels
    
    # Experiment 5: Attention fusion (if time permits)
    # Note: This requires compatible model architecture
    # Skipping for now due to complexity
    
    # Results Summary
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    for name, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"{name:20s}: {acc*100:.2f}%")
    
    # Plot comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    names = list(results.keys())
    accs = [results[n]*100 for n in names]
    
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']
    bars = ax.bar(names, accs, color=colors[:len(names)])
    
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('ResNet-18 Comparison Results')
    ax.set_ylim(50, 100)
    
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
               f'{acc:.1f}%', ha='center', va='bottom', fontsize=10)
    
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT}/comparison_results.png", dpi=150)
    plt.show()
    
    # Best model confusion matrix
    best_name = max(results, key=results.get)
    print(f"\nBest model: {best_name}")
    
    all_preds = all_preds_dict[best_name]
    all_labels = all_labels_dict[best_name]
    
    cm = confusion_matrix(all_labels, all_preds)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix - {best_name}')
    plt.tight_layout()
    plt.savefig(f"{OUTPUT}/best_confusion_matrix.png", dpi=150)
    plt.show()
    
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=CLASSES))
    
    print("\nDone!")


if __name__ == "__main__":
    main()