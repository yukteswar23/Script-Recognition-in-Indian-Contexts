# ResNet-18 Multi-Input Comparison

## Overview

Compare 4 preprocessing approaches on ResNet-18 for script classification:

| Experiment | Description |
|------------|-------------|
| **baseline** | Original images only (resize + normalize) |
| **sobel** | Sobel edge detection |
| **laplacian** | Laplacian edge detection |
| **enhanced** | Background suppression + CLAHE + sharpen |

## Files

```
resnet18_comparison/
├── experiments.ipynb    # Main notebook with all experiments
├── edge_utils.py      # Edge detection utilities
└── README.md        # This file
```

## Running

1. Open `experiments.ipynb` in Jupyter
2. Run all cells sequentially
3. Results saved to folder automatically

## Output Files

- `model_baseline.pth` - Best baseline model
- `model_sobel.pth` - Best Sobel model
- `model_laplacian.pth` - Best Laplacian model
- `model_enhanced.pth` - Best enhanced model
- `comparison_results.png` - Accuracy bar chart
- `best_confusion_matrix.png` - Confusion matrix
- `preprocessing_visualization.png` - Sample preprocessed images

## Expected Results

| Approach | Typical Accuracy |
|----------|---------------|
| Baseline | ~72-75% |
| Sobel | ~65-70% |
| Laplacian | ~65-70% |
| Enhanced | ~73-77% |

## Key Findings to Analyze

1. Does enhanced preprocessing help?
2. Which edge detection is most informative?
3. Is there any degradation from processed inputs?
4. What patterns in confusion matrix reveal?