"""
Attention-Based Multi-Input Fusion
================================
Let the model learn WHICH input to focus on
"""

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
OUTPUT = PROJECT_ROOT / "resnet18_comparison"
OUTPUT.mkdir(exist_ok=True)

CLASSES = ["assamese", "bengali", "hindi", "marathi"]
NUM_CLASSES = 4
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# =========================================


def get_original(img):
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    return img


def get_enhanced(img):
    """Enhanced preprocessing."""
    arr = np.array(img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    
    # Background suppression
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


class DualInputDataset(Dataset):
    """Dataset returning 2 inputs."""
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
        
        # Input 1: Original
        orig = get_original(img)
        orig_tensor = transforms.ToTensor()(orig)
        orig_tensor = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(orig_tensor)
        
        # Input 2: Enhanced
        enhanced = get_enhanced(img)
        enhanced_tensor = transforms.ToTensor()(enhanced)
        enhanced_tensor = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(enhanced_tensor)
        
        # Stack: 2 x 3 x H x W (2 inputs, 3 channels each)
        inputs = torch.stack([orig_tensor, enhanced_tensor], dim=0)
        
        return inputs, self.labels[idx]


class ResNet18AttentionFusion(nn.Module):
    """
    SIMPLE Attention-based fusion:
    1. Extract features from each input
    2. Compute attention weights
    3. Weighted fusion
    """
    def __init__(self, num_classes=4):
        super().__init__()
        
        # Single backbone - shared
        backbone = models.resnet18(weights="IMAGENET1K_V1")
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        
        # Freeze backbone initially
        for param in self.features.parameters():
            param.requires_grad = False
        
        # Attention: how much to weight each input
        self.attention = nn.Sequential(
            nn.Linear(1024, 64),  # 2*512
            nn.ReLU(),
            nn.Linear(64, 2),
            nn.Softmax(dim=1)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        # x: Batch x 2 x 3 x H x W (2 inputs)
        batch_size = x.size(0)
        
        # Process each input through backbone
        features_list = []
        for i in range(2):
            input_i = x[:, i]  # Batch x 3 x H x W
            feat = self.features(input_i)  # Batch x 512 x 1 x 1
            feat = feat.view(feat.size(0), -1)  # Batch x 512
            features_list.append(feat)
        
        features = torch.stack(features_list, dim=1)  # Batch x 2 x 512
        
        # Compute attention: concatenate both features, then compute weights
        concat_features = torch.cat(features_list, dim=1)  # Batch x 1024 (512+512)
        attn_weights = self.attention(concat_features)  # Batch x 2
        
        # Weighted combination
        weighted = (features * attn_weights.unsqueeze(2)).sum(dim=1)  # Batch x 512
        
        # Classify
        output = self.classifier(weighted)
        
        return output, attn_weights


def train_attention_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        
        outputs, _ = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    return total_loss / len(dataloader), correct / total


def validate_attention(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    attention_stats = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs, attn = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            attention_stats.extend(attn.cpu().numpy())
    
    return total_loss / len(dataloader), correct / total, all_preds, all_labels, attention_stats


print("Running Attention-Based Fusion Experiment...")

# Load data
train_ds = DualInputDataset(TRAIN_DIR)
test_ds = DualInputDataset(TEST_DIR)
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Train: {len(train_ds)} | Test: {len(test_ds)}")

# Model
model = ResNet18AttentionFusion(NUM_CLASSES).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

best_acc = 0
results = []
attention_history = []

for epoch in range(EPOCHS):
    train_loss, train_acc = train_attention_epoch(model, train_dl, criterion, optimizer, DEVICE)
    val_loss, val_acc, preds, labels, attn = validate_attention(model, test_dl, criterion, DEVICE)
    
    results.append(val_acc)
    attention_history.append(attn)
    
    print(f"Epoch {epoch+1:02d} | Train: {train_acc:.4f} | Val: {val_acc:.4f}")
    
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), f"{OUTPUT}/model_attention.pth")

print(f"\nAttention Fusion Best: {best_acc:.4f} ({best_acc*100:.2f}%)")

# Check attention weights
print("\n" + "="*50)
print("ATTENTION WEIGHTS ANALYSIS")
print("="*50)

attn_weights = np.array(attention_history[-1])
print(f"Average weights (input1=original, input2=enhanced):")
print(f"  Original:  {attn_weights[:, 0].mean():.3f}")
print(f"  Enhanced: {attn_weights[:, 1].mean():.3f}")

if attn_weights[:, 0].mean() > 0.6:
    print("\nWARNING: Model heavily favors original input!")
    print("  -> Enhanced input not helpful for this task")
elif attn_weights[:, 1].mean() > 0.6:
    print("\nModel prefers enhanced input!")
else:
    print("\nModel uses BOTH inputs balanced!")

# Compare with baseline
print("\n" + "="*50)
print("COMPARISON")
print("="*50)
baseline_acc = 0.73  # From previous run (approximate)
print(f"Baseline:    ~{baseline_acc*100:.1f}%")
print(f"Attention:  {best_acc*100:.1f}%")
print(f"Diff:       {(best_acc - baseline_acc)*100:+.1f}%")