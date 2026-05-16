"""
Multi-Input Quality Analysis
======================
Debug why processed inputs underperform baseline

Analyze:
1. Representation quality - do processed images preserve details?
2. Information gain - does edge add new signal?
3. Feature balance - is one input dominating?
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import cv2
import torch
from torchvision import transforms

# ============== CONFIG ==============
PROJECT_ROOT = Path(r"C:\Users\ymant\OneDrive\Desktop\Semester 4\MLPR\MLPR_Project")
TRAIN_DIR = PROJECT_ROOT / "script_identification" / "train_1800"
OUTPUT = PROJECT_ROOT / "multi_input_model"
OUTPUT.mkdir(exist_ok=True)

CLASSES = ["assamese", "bengali", "hindi", "marathi"]
IMAGE_SIZE = 224
# =========================================


# ============== PREPROCESSING FUNCTIONS ==============

def get_original(img):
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
    try:
        enhanced = clahe.apply(gray)
    except:
        enhanced = gray
    
    result = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    result = Image.fromarray(result)
    result = result.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    return result


def get_edge(img):
    """Canny edge detection."""
    arr = np.array(img)
    if len(arr.shape) == 3:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    else:
        gray = arr
    
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 30, 100)
    
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    edges = Image.fromarray(edges)
    edges = edges.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    return edges


# ============== QUALITY METRICS ==============

def compute_edge_density(img):
    """How many edge pixels? (0-1 normalized)."""
    arr = np.array(img.convert('L'))
    edges = cv2.Canny(arr, 30, 100)
    return np.mean(edges > 0)


def compute_contrast_ratio(img):
    """Contrast ratio (std / mean)."""
    arr = np.array(img.convert('L')).astype(float)
    return np.std(arr) / (np.mean(arr) + 1e-6)


def compute_sharpness(img):
    """Laplacian variance - higher = sharper."""
    arr = np.array(img.convert('L'))
    laplacian = cv2.Laplacian(arr, cv2.CV_64F)
    return np.var(laplacian)


def compute_unique_pixels(img):
    """How many unique pixel values?"""
    arr = np.array(img)
    return len(np.unique(arr)) / (arr.shape[0] * arr.shape[1] * arr.shape[2])


# ============== ANALYSIS ==============

def analyze_single_image(img_path):
    """Analyze all preprocessing variants for one image."""
    img = Image.open(img_path).convert('RGB')
    
    results = {
        'original': {},
        'contrast': {},
        'edge': {},
    }
    
    # Original
    orig = get_original(img)
    results['original'] = {
        'image': orig,
        'edge_density': compute_edge_density(orig),
        'contrast_ratio': compute_contrast_ratio(orig),
        'sharpness': compute_sharpness(orig),
        'unique_pixels': compute_unique_pixels(orig),
    }
    
    # Contrast
    try:
        contrast = get_contrast(img)
        results['contrast'] = {
            'image': contrast,
            'edge_density': compute_edge_density(contrast),
            'contrast_ratio': compute_contrast_ratio(contrast),
            'sharpness': compute_sharpness(contrast),
            'unique_pixels': compute_unique_pixels(contrast),
        }
    except Exception as e:
        print(f"Contrast error: {e}")
        results['contrast'] = results['original']
    
    # Edge
    edge = get_edge(img)
    results['edge'] = {
        'image': edge,
        'edge_density': compute_edge_density(edge),
        'contrast_ratio': compute_contrast_ratio(edge),
        'sharpness': compute_sharpness(edge),
        'unique_pixels': compute_unique_pixels(edge),
    }
    
    return results


def analyze_dataset(output_path=None):
    """Analyze multiple images per class."""
    print("Analyzing preprocessing quality...")
    print("="*60)
    
    stats = {c: {'original': [], 'contrast': [], 'edge': []} for c in CLASSES}
    
    # Sample 10 images per class
    for class_name in CLASSES:
        class_dir = TRAIN_DIR / class_name
        if not class_dir.exists():
            continue
        
        files = list(class_dir.glob("*.*"))
        files = [f for f in files if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
        files = files[:10]  # Sample 10
        
        for img_path in files:
            result = analyze_single_image(img_path)
            
            for proc in ['original', 'contrast', 'edge']:
                if proc in result:
                    stats[class_name][proc].append({
                        'edge_density': result[proc]['edge_density'],
                        'contrast_ratio': result[proc]['contrast_ratio'],
                        'sharpness': result[proc]['sharpness'],
                        'unique_pixels': result[proc]['unique_pixels'],
                    })
    
    # Print summary
    print("\n" + "="*60)
    print("QUALITY METRICS SUMMARY")
    print("="*60)
    
    metrics = ['edge_density', 'contrast_ratio', 'sharpness', 'unique_pixels']
    
    for metric in metrics:
        print(f"\n{metric}:")
        for proc in ['original', 'contrast', 'edge']:
            values = []
            for class_name in CLASSES:
                for v in stats[class_name][proc]:
                    values.append(v[metric])
            mean_val = np.mean(values) if values else 0
            print(f"  {proc:10s}: {mean_val:.4f}")
    
    return stats


def visualize_samples():
    """Visualize preprocessing for all classes."""
    print("\nVisualizing samples...")
    
    for class_name in CLASSES:
        class_dir = TRAIN_DIR / class_name
        if not class_dir.exists():
            continue
        
        files = list(class_dir.glob("*.*"))
        files = [f for f in files if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
        
        if not files:
            continue
        
        # Show first 3 samples
        fig, axes = plt.subplots(3, 4, figsize=(14, 10))
        
        for i, img_path in enumerate(files[:3]):
            img = Image.open(img_path).convert('RGB')
            result = analyze_single_image(img_path)
            
            # Row: original, contrast, edge
            axes[i, 0].imshow(result['original']['image'])
            axes[i, 0].set_title(f"{class_name} - Original")
            axes[i, 0].axis('off')
            
            if 'contrast' in result and 'image' in result['contrast']:
                axes[i, 1].imshow(result['contrast']['image'])
            else:
                axes[i, 1].imshow(result['original']['image'])
            axes[i, 1].set_title("Contrast")
            axes[i, 1].axis('off')
            
            axes[i, 2].imshow(result['edge']['image'])
            axes[i, 2].set_title("Edge")
            axes[i, 2].axis('off')
            
            # Combined (original + edge) - what multi-input sees
            orig_arr = np.array(result['original']['image'])
            edge_arr = np.array(result['edge']['image'])
            combined = np.concatenate([orig_arr, edge_arr], axis=1)
            axes[i, 3].imshow(Image.fromarray(combined))
            axes[i, 3].set_title("Multi-input preview")
            axes[i, 3].axis('off')
        
        plt.suptitle(f"Class: {class_name}")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT}/quality_check_{class_name}.png", dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Saved: {OUTPUT}/quality_check_{class_name}.png")


def check_information_gain():
    """Check if edge adds new information."""
    print("\n" + "="*60)
    print("INFORMATION GAIN CHECK")
    print("="*60)
    
    # Compare pixel distributions
    all_orig_edges = []
    all_proc_edges = []
    
    for class_name in CLASSES:
        class_dir = TRAIN_DIR / class_name
        if not class_dir.exists():
            continue
        
        files = list(class_dir.glob("*.*"))
        files = [f for f in files if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
        
        for img_path in files[:20]:
            img = Image.open(img_path).convert('RGB')
            
            orig = np.array(get_original(img)).flatten()
            edge = np.array(get_edge(img)).flatten()
            
            all_orig_edges.extend(orig)
            all_proc_edges.extend(edge)
    
    all_orig_edges = np.array(all_orig_edges)
    all_proc_edges = np.array(all_proc_edges)
    
    # Correlation
    correlation = np.corrcoef(all_orig_edges, all_proc_edges)[0, 1]
    print(f"Original-Edge correlation: {correlation:.4f}")
    
    if correlation > 0.9:
        print("⚠️  WARNING: Edge is highly redundant with original!")
        print("   -> Edge doesn't add new information")
    elif correlation > 0.7:
        print("⚠️  Edge is mostly redundant (~70% overlap)")
    else:
        print("✓ Edge provides new information")
    
    return correlation


def main():
    print("Multi-Input Quality Analysis")
    print("="*60)
    
    # 1. Visualize samples
    visualize_samples()
    
    # 2. Quality metrics
    stats = analyze_dataset()
    
    # 3. Information gain
    correlation = check_information_gain()
    
    # 4. Diagnosis
    print("\n" + "="*60)
    print("DIAGNOSIS")
    print("="*60)
    
    if correlation > 0.9:
        print("\nPROBLEM: Edge is too similar to original")
        print("   -> Multi-input = redundant information")
    elif correlation > 0.7:
        print("\nWARNING: Edge is mostly redundant")
    else:
        print("\nOK: Edge provides new information")


if __name__ == "__main__":
    main()