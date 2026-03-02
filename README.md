# Deep Learning Implementation from Scratch

This repository contains various Deep Learning architectures implemented from scratch using PyTorch. The goal of this project is to understand the inner workings of popular models by building them from the ground up and evaluating them on standard benchmarks.

## 🚀 Project Overview

The project is organized into several key areas:

### 1. Image Classification
Implementations of classic and modern CNNs and Transformers, evaluated on the **ImageNet-1k** dataset.
- ResNet, DenseNet, VGG, MobileNetV2, Inception, EfficientNet, Vision Transformer (ViT).
- [Learn more in Classification folder](./Classification)

### 2. Semantic Segmentation
Pixel-wise classification models evaluated on the **Cityscapes** dataset.
- UNet, DeepLabV1, DeepLabV3, DeepLabV3+, SegFormer, PSPNet.
- [Learn more in SemanticSegmentation folder](./SemanticSegmentation)

### 3. Transformers & Translation
Implementation of the original Transformer architecture for **English-to-Vietnamese** machine translation.
- Multi-head Attention, Encoder-Decoder, Positional Encoding.
- [Learn more in Transformers folder](./Transformers)

### 4. BERT
Implementation of the BERT (Bidirectional Encoder Representations from Transformers) architecture.
- Modular design for future pre-training and fine-tuning.
- [Explore BERT implementation](./BERT)

---

## 📦 Getting Started

### 1. Environment Setup
Create a conda environment and install the required dependencies:
```bash
conda create -n scratch_1 python=3.10 -y
conda activate scratch_1
pip install -r requirements.txt
```

### 2. Project Structure
```text
.
├── Classification/         # Image Classification (ImageNet-1k)
├── SemanticSegmentation/   # Semantic Segmentation (Cityscapes)
├── Transformers/           # English-Vietnamese Translation
├── BERT/                   # BERT Implementation (WIP)
├── requirements.txt        # Shared dependencies
└── README.md               # Project overview
```

---

## 🛠️ Usage

Each sub-directory contains its own specialized scripts for training and evaluation. Please refer to the README files within each folder for detailed instructions on:
- Training commands and hyperparameters.
- Accuracy evaluation and performance benchmarking.
- Dataset preparation and visualization.

---

## 📊 Results Summary

The projects include comprehensive benchmarking for both accuracy and inference latency:
- **Classification**: Top-1 and Top-5 accuracy on ImageNet-1k.
- **Segmentation**: mIoU and Pixel Accuracy on Cityscapes.
- **Translation**: Validation/Test Loss and sample translations.

All latency measurements are performed with a batch size of 1 to simulate real-time inference scenarios.