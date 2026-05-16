# Deciphering Visually Similar Scripts in the Indian Context

A deep learning research project for recognition and classification of visually similar Indian scripts.

## Authors

- **Anil Aleti**
- **Chandrakant Singh**
- **Yukteswar Mantha**

## Dataset

This project uses the **BharatSceneTextDataset** for training and evaluation.

- **Dataset Link**: [BharatSceneTextDataset](https://drive.google.com/drive/folders/1gjdmyTR_9B7U1-W7hWugewnSowjetXYC)

## Paper Citation

If you use this work in your research, please cite our paper:

```
@misc{aleti2025deciphering,
      title={Deciphering Visually Similar Scripts in the Indian Context}, 
      author={Anil Aleti and Chandrakant Singh and Yukteswar Mantha},
      year={2025},
      eprint={2511.23071},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2511.23071}
}
```

**Paper Link**: [https://arxiv.org/abs/2511.23071](https://arxiv.org/abs/2511.23071)

## Project Overview

This research addresses the challenging problem of distinguishing between visually similar Indian scripts (such as Hindi, Marathi, Bengali, Assamese, etc.) using deep learning techniques. The project progresses through three phases, each building upon the previous one to improve recognition accuracy.

### Approach

1. **Phase 1**: Baseline single models (ResNet50, EfficientNet, MobileNet, Vision Transformer)
2. **Phase 2**: Improved single models with enhanced architectures (ResNet18, MobileNet, CLIP ViT)
3. **Phase 3**: Advanced ensemble techniques (Stacking, Class-aware, Pair-aware, Hierarchical Specialist)

---

## Directory Structure

```
MLPR_Project/
├── README.md
├── MLPR Research Paper.pdf
│
├── Phase_1/
│   ├── codes/
│   │   ├── chechpoint_1_resnet.ipynb       # ResNet baseline model
│   │   └── checkpoint_2_vit.ipynb         # Vision Transformer model
│   │
│   └── paths/
│       ├── best_model.pth                  # Best model checkpoint
│       ├── resnet50_best_model.pth
│       ├── efficientnet_script_model.pth
│       ├── mobilenet_script_model.pth
│       ├── vit_script_model.pth
│       └── best_vit_script_model.pth
│
├── Phase_2/
│   ├── Resnet_18_improved/
│   │   ├── code/
│   │   │   └── resnet18_improved.ipynb     # Improved ResNet18 implementation
│   │   ├── results/
│   │   │   ├── resnet18_summary.txt
│   │   │   ├── resnet18_confusion_matrix.png
│   │   │   └── resnet18_training_curves.png
│   │   └── resnet18_best_model.pth
│   │
│   ├── Mobilenet_Improved/
│   │   ├── mobilenet_improved.ipynb        # Improved MobileNet implementation
│   │   ├── mobilenet_summary.txt
│   │   ├── mobilenet_improved_best.pth
│   │   ├── mobilenet_confusion_matrix.png
│   │   ├── mobilenet_normalized_confusion_matrix.png
│   │   └── mobilenet_training_curves.png
│   │
│   └── CLIP_VIT/
│       ├── clip_12class.ipynb              # CLIP-based Vision Transformer
│       ├── clip_outputs/
│       │   ├── clip_curves.png
│       │   ├── clip_confusion.png
│       │   └── clip_best.pth
│
├── Phase_3/
│   ├── 1_ensemble_final/
│   │   ├── ensemble_fixed.ipynb            # Final ensemble implementation
│   │   └── ensemble_outputs/
│   │       ├── ensemble_confusion_fixed.png
│   │       └── ensemble_sweep_fixed.png
│   │
│   ├── 2_class_aware_ensemble/
│   │   └── class_aware_ensemble.ipynb      # Class-aware ensemble approach
│   │
│   ├── 3_stacking_ensemble/
│   │   └── stacking_ensemble.ipynb         # Stacking ensemble implementation
│   │
│   ├── 4_improved_pair_aware/
│   │   └── improved_pair_aware_routing_grid_search.ipynb  # Pair-aware routing
│   │
│   └── 5_hm_specialist_override/
│       └── hm_specialist_override_ensemble.ipynb  # Hierarchical specialist ensemble
│
└── Other/
    ├── attention_fusion_colab/
    │   ├── attention_fusion_colab.ipynb
    │   └── README.md
    │
    └── multi_input_model/
        ├── code/
        │   ├── multi_input_experiments.ipynb
        │   └── multi_input_quality_check.py
        │
        ├── paths_for_multi_input/
        │   ├── model_original.pth
        │   ├── model_multi.pth
        │   ├── model_edge.pth
        │   └── model_contrast.pth
        │
        ├── resnet18_comparison/
        │   ├── simple_ensemble.ipynb
        │   ├── attention_fusion.py
        │   ├── edge_utils.py
        │   ├── resnet18_comparison.py
        │   ├── README.md
        │   ├── best_confusion_matrix.png
        │   ├── comparison_results.png
        │   ├── preprocessing_visualization.png
        │   ├── model_attention.pth
        │   ├── model_baseline.pth
        │   ├── model_enhanced.pth
        │   ├── model_laplacian.pth
        │   └── model_sobel.pth
        │
        └── Results/
            ├── confusion_matrix.png
            ├── results_comparison.png
            ├── preprocessing_samples.png
            ├── quality_check_assamese.png
            ├── quality_check_bengali.png
            ├── quality_check_hindi.png
            └── quality_check_marathi.png
```

---

## Key Features

- **Multi-script Recognition**: Handles 12 visually similar Indian scripts
- **Deep Learning Models**: Implements CNNs (ResNet, MobileNet, EfficientNet) and Transformers (ViT, CLIP)
- **Ensemble Methods**: Advanced techniques including stacking, class-aware, pair-aware routing, and hierarchical specialist ensembles
- **Edge Detection**: Multi-input fusion with edge-aware preprocessing
- **Comprehensive Evaluation**: Confusion matrices, training curves, and detailed performance metrics

---

## Requirements

```
torch
torchvision
numpy
Pillow
matplotlib
seaborn
scikit-learn
```

## License

Copyright © 2025 Anil Aleti, Chandrakant Singh, Yukteswar Mantha. All rights reserved.
