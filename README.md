# Galaxy Morphology Classification

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-D00000?style=flat&logo=keras&logoColor=white)](https://keras.io/)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)](https://jupyter.org/)

Transfer-learning system that classifies **galaxy morphological types** from the **Galaxy10_DECals** dataset using **ResNet50V2** and **ResNet101V2** convolutional backbones. Built for the **Deep Learning (DSAI 308)** course project, trained on a Kaggle **NVIDIA Tesla T4 GPU**.

## Overview

- **Dataset** — Galaxy10_DECals (Zenodo): 10 galaxy morphology classes (Disturbed, Merging, Round Smooth, Cigar-shaped Smooth, Barred Spiral, Unbarred Tight Spiral, etc.)
- **Approach** — transfer learning with ImageNet-pretrained ResNet50V2 and ResNet101V2, global pooling heads, dropout regularization, and label mapping across the Galaxy10 and Galaxy10_DECals label spaces
- **Training** — GPU-accelerated (T4), ImageDataGenerator augmentation, Adam optimizer, early stopping
- **Evaluation** — accuracy and loss tracking across training runs for both architectures

## Repository Structure

```
Galaxy-Morphology-Classification/
├── notebooks/
│   ├── 01_galaxy10_decals_data_preparation.ipynb   # download, checksum verify, load, map labels, split, augment
│   ├── 02_resnet50v2_training.ipynb                # ResNet50V2 transfer-learning training
│   └── 03_resnet101v2_training.ipynb               # ResNet101V2 transfer-learning training
├── report/
│   └── Galaxy_Morphology_Report.pdf
└── README.md
```

## Getting Started

Run the notebooks in order on **Kaggle** or **Google Colab** (GPU runtime recommended):

1. Open each notebook in Kaggle/Colab with a GPU accelerator
2. The first cell downloads `Galaxy10_DECals.h5` from Zenodo and verifies its SHA-256 checksum
3. Run all cells sequentially

### Dependencies

tensorflow · keras · numpy · matplotlib · h5py · pandas · scikit-learn

The dataset (~2 GB) is fetched automatically by the notebooks.

## Key Techniques

- Transfer learning (ResNet50V2 / ResNet101V2)
- Label-space unification between Galaxy10 and Galaxy10_DECals
- Data augmentation via ImageDataGenerator
- Hyperparameter tuning (learning rate, dropout, dense-layer width)
- Early stopping with model restore

## Author

**Ahmed Mossad** — Data Science & AI, Zewail City

- GitHub: [@ahmedm0ssad](https://github.com/ahmedm0ssad)
- LinkedIn: [Ahmed Mossad](https://linkedin.com/in/ahmed-mossad-4528202b2)