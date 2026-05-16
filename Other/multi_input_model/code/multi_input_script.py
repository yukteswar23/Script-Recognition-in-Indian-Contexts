"""
Multi-Input Script Classification
================================
Goal: Improve script classification using multi-input (original + edge)

Experiments:
- original: resize + normalize only
- contrast: CLAHE enhancement
- edge: Canny edge detection
- multi-input: concat(original + edge) features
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
OUTPUT_DIR = PROJECT_ROOT / "multi_input_model"

CLASSES = ["assamese", "bengali", "hindi", "marathi"]
NUM_CLASSES = 4
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# =========================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============== PREPROCESSING FUNCTIONS ==============

def get_original(img):
    """Just resize and normalize."""
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    return img


def get_contrast(img):
    """CLAHE contrast enhancement."""
    arr = np.array(img)
    if len(arr.shape) == 3:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    else:
        gray = arr
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    result = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    result = Image.fromarray(result)
    result = result.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    return result


def get_edge(img):
    """Canny edge detection - soft version."""
    arr = np.array(img)
    if len(arr.shape) == 3:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    else:
        gray = arr
    
    # Gaussian blur first
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    
    # Soft Canny
    edges = cv2.Canny(blurred, 30, 100)
    
    # Convert to 3-channel
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    edges = Image.fromarray(edges)
    edges = edges.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    return edges


PREPROCESSORS = {
    'original': get_original,
    'contrast': get_contrast,
    'edge': get_edge,
}


# ============== DATASETS ==============

class SingleInputDataset(Dataset):
    """Dataset for single input (original/contrast/edge)."""
    
    def __init__(self, root_dir, transform_type='original', apply_transforms=True):
        self.root_dir = Path(root_dir)
        self.transform_type = transform_type
        self.images = []
        self.labels = []
        self.apply_transforms = apply_transforms
        
        for class_idx, class_name in enumerate(CLASSES):
            class_dir = self.root_dir / class_name
            if class_dir.exists():
                for img_path in class_dir.glob("*.*"):
                    if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                        self.images.append(str(img_path))
                        self.labels.append(class_idx)
        
        print(f"Loaded {len(self.images)} images for {transform_type}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert('RGB')
        
        # Apply preprocessing
        if self.apply_transforms:
            img = PREPROCESSORS[self.transform_type](img)
        
        # Transform to tensor
        tensor = transforms.ToTensor()(img)
        tensor = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(tensor)
        
        return tensor, self.labels[idx]


class MultiInputDataset(Dataset):
    """Dataset for multi-input (original + edge concatenated)."""
    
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
        
        # Get original
        orig = get_original(img)
        orig_tensor = transforms.ToTensor()(orig)
        orig_tensor = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(orig_tensor)
        
        # Get edge
        edge = get_edge(img)
        edge_tensor = transforms.ToTensor()(edge)
        edge_tensor = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(edge_tensor)
        
        # Concatenate: 6 channels (3 orig + 3 edge)
        combined = torch.cat([orig_tensor, edge_tensor], dim=0)
        
        return combined, self.labels[idx]


# ============== MODELS ==============

class MobileNetV2Single(nn.Module):
    """MobileNetV2 for single input (3 channels)."""
    
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.mobilenet_v2(weights="IMAGENET1K_V1")
        
        # Replace classifier
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)


class MobileNetV2Multi(nn.Module):
    """MobileNetV2 for multi-input (6 channels)."""
    
    def __init__(self, num_classes=4):
        super().__init__()
        
        # Load pretrained backbone
        backbone = models.mobilenet_v2(weights="IMAGENET1K_V1")
        
        # Modify first conv layer to accept 6 channels
        original_conv = backbone.features[0][0]
        new_conv = nn.Conv2d(6, 32, kernel_size=3, stride=2, padding=1, bias=False)
        
        # Copy weights for first 3 channels, duplicate for last 3
        with torch.no_grad():
            new_conv.weight[:, :3] = original_conv.weight
            new_conv.weight[:, 3:] = original_conv.weight
        
        backbone.features[0][0] = new_conv
        self.backbone = backbone
        
        # New classifier
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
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
    """Run a single experiment."""
    
    print(f"\n{'='*60}")
    print(f"Experiment: {name}")
    print(f"{'='*60}")
    
    train_dl = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_dl = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    model = model_class(num_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    best_acc = 0.0
    train_losses = []
    val_accs = []
    
    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(model, train_dl, criterion, optimizer, DEVICE)
        val_loss, val_acc, _, _ = validate(model, test_dl, criterion, DEVICE)
        
        train_losses.append(train_loss)
        val_accs.append(val_acc)
        
        print(f"Epoch {epoch+1:02d}/{epochs} | Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), f"{OUTPUT_DIR}/model_{name}.pth")
    
    # Load best and get final predictions
    model.load_state_dict(torch.load(f"{OUTPUT_DIR}/model_{name}.pth"))
    _, _, all_preds, all_labels = validate(model, test_dl, criterion, DEVICE)
    
    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    print(f"\n{name} Best Accuracy: {best_acc:.4f} ({best_acc*100:.2f}%)")
    
    return best_acc, all_preds, all_labels, train_losses, val_accs


# ============== MAIN ==============

def main():
    print(f"Device: {DEVICE}")
    print(f"Train: {TRAIN_DIR}")
    print(f"Test: {TEST_DIR}")
    print()
    
    # First, show sample preprocessing
    print("Visualizing preprocessing modes...")
    sample_dir = TRAIN_DIR / "hindi"
    samples = list(sample_dir.glob("*.*"))
    samples = [s for s in samples if s.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
    
    if samples:
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        
        img = Image.open(samples[0])
        axes[0].imshow(img)
        axes[0].set_title("Original")
        axes[0].axis('off')
        
        for idx, (name, func) in enumerate(PREPROCESSORS.items()):
            if name != 'original':
                processed = func(img.copy())
                axes[idx+1].imshow(processed)
                axes[idx+1].set_title(name)
                axes[idx+1].axis('off')
        
        plt.suptitle("Preprocessing Modes")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/preprocessing_samples.png", dpi=150)
        plt.show()
        print(f"Saved: {OUTPUT_DIR}/preprocessing_samples.png")
    
    # Run experiments
    results = {}
    
    # 1. Original
    train_orig = SingleInputDataset(TRAIN_DIR, 'original')
    test_orig = SingleInputDataset(TEST_DIR, 'original')
    acc, preds, labels, losses, val_accs = run_experiment(
        "original", train_orig, test_orig, MobileNetV2Single
    )
    results['original'] = {'acc': acc, 'preds': preds, 'labels': labels}
    
    # 2. Contrast
    train_contrast = SingleInputDataset(TRAIN_DIR, 'contrast')
    test_contrast = SingleInputDataset(TEST_DIR, 'contrast')
    acc, preds, labels, losses, val_accs = run_experiment(
        "contrast", train_contrast, test_contrast, MobileNetV2Single
    )
    results['contrast'] = {'acc': acc, 'preds': preds, 'labels': labels}
    
    # 3. Edge
    train_edge = SingleInputDataset(TRAIN_DIR, 'edge')
    test_edge = SingleInputDataset(TEST_DIR, 'edge')
    acc, preds, labels, losses, val_accs = run_experiment(
        "edge", train_edge, test_edge, MobileNetV2Single
    )
    results['edge'] = {'acc': acc, 'preds': preds, 'labels': labels}
    
    # 4. Multi-input
    train_multi = MultiInputDataset(TRAIN_DIR)
    test_multi = MultiInputDataset(TEST_DIR)
    acc, preds, labels, losses, val_accs = run_experiment(
        "multi_input", train_multi, test_multi, MobileNetV2Multi
    )
    results['multi_input'] = {'acc': acc, 'preds': preds, 'labels': labels}
    
    # Summary
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    for name, res in results.items():
        print(f"{name:15s}: {res['acc']*100:.2f}%")
    
    # Plot comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    names = list(results.keys())
    accs = [results[n]['acc']*100 for n in names]
    
    bars = ax.bar(names, accs, color=['#3498db', '#2ecc71', '#e74c3c', '#9b59b6'])
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Experiment Results Comparison')
    ax.set_ylim(0, 100)
    
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
               f'{acc:.1f}%', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/results_comparison.png", dpi=150)
    plt.show()
    
    print("\nDone!")


if __name__ == "__main__":
    main()