"""
Experiment 2: Different Edge Detection (Sobel/Laplacian)
=================================================
Alternative to Canny edge detection
"""

import numpy as np
from PIL import Image
import cv2


def get_sobel_edge(img):
    """Sobel edge detection."""
    arr = np.array(img.convert('L'))
    blurred = cv2.GaussianBlur(arr, (3, 3), 0)
    
    sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    sobel = np.sqrt(sobelx**2 + sobely**2)
    sobel = np.uint8(sobel / sobel.max() * 255)
    
    result = cv2.cvtColor(sobel, cv2.COLOR_GRAY2RGB)
    result = Image.fromarray(result)
    return result


def get_laplacian_edge(img):
    """Laplacian edge detection."""
    arr = np.array(img.convert('L'))
    blurred = cv2.GaussianBlur(arr, (3, 3), 0)
    laplacian = cv2.Laplacian(blurred, cv2.CV_64F)
    laplacian = np.uint8(np.absolute(laplacian) / laplacian.max() * 255)
    
    result = cv2.cvtColor(laplacian, cv2.COLOR_GRAY2RGB)
    result = Image.fromarray(result)
    return result


if __name__ == "__main__":
    from pathlib import Path
    
    PROJECT_ROOT = Path(r"C:\Users\ymant\OneDrive\Desktop\Semester 4\MLPR\MLPR_Project")
    TRAIN_DIR = PROJECT_ROOT / "script_identification" / "train_1800"
    
    # Test on sample
    sample_dir = TRAIN_DIR / "hindi"
    samples = list(sample_dir.glob("*.jpg"))
    
    if samples:
        img = Image.open(samples[0]).convert('RGB')
        
        sobel = get_sobel_edge(img)
        laplacian = get_laplacian_edge(img)
        
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(img); axes[0].set_title("Original"); axes[0].axis('off')
        axes[1].imshow(sobel); axes[1].set_title("Sobel"); axes[1].axis('off')
        axes[2].imshow(laplacian); axes[2].set_title("Laplacian"); axes[2].axis('off')
        plt.tight_layout()
        plt.show()