# Semantic Segmentation from Scratch

A comprehensive collection of popular semantic segmentation architectures implemented from scratch using PyTorch and evaluated on the Cityscapes dataset.

## 🚀 Project Overview

This project focuses on implementing and comparing various state-of-the-art semantic segmentation models. All models are trained on the **Cityscapes** dataset, which consists of high-quality pixel-level annotations for 5,000 images of urban street scenes.

### Supported Architectures
- **UNet**: Encoder-decoder architecture with skip connections.
- **DeepLabV1**: VGG16-based network with atrous convolutions.
- **DeepLabV3**: Multi-scale feature extraction using Atrous Spatial Pyramid Pooling (ASPP).
- **DeepLabV3+**: Improved DeepLabV3 with a dedicated decoder module.
- **SegFormer**: Transformer-based framework for efficient semantic segmentation.
- **PSPNet**: Pyramid Scene Parsing Network for global context embedding.

---

## 📦 Getting Started

### 1. Dataset Preparation
The project uses the **Cityscapes** dataset. 
1. Download the dataset from the [official website](https://www.cityscapes-dataset.com/).
2. Organize the data as follows:
   ```text
   cityscapes/
   ├── leftImg8bit/
   │   ├── train/
   │   ├── val/
   │   └── test/
   └── gtFine/
       ├── train/
       ├── val/
       └── test/
   ```

---

## 🏋️ Training Models

To train a specific model (e.g., DeepLabV3+):
```bash
python run_training.py --model deeplabv3plus --batch_size 16 --lr 1e-3 --loss cityscapes
```

### Supported Loss Functions
- **Cross Entropy (ce)**: Standard classification loss.
- **Dice Loss (dice)**: Optimizes for the IoU metric.
- **Focal Loss (focal)**: Handles class imbalance.
- **Combo Loss (combo)**: Weighted combination of CE and Dice.
- **Cityscapes Loss**: Optimized loss for urban scene segmentation.

---

## 📊 Evaluation & Testing

The evaluation is split into specialized scripts for accuracy and performance measurement.

### 1. Accuracy Evaluation (`test.py`)
Measured on the validation set for mIoU, Pixel Accuracy, and Dice Score.
```bash
python test.py --model all --batch_size 8 --checkpoint_dir checkpoints
```

### 2. Latency Benchmarking (`performer.py`)
Measured on single images (BS=1) with a warmup period to reflect real-world performance.
```bash
python performer.py --model all --warmup 100 --iterations 1000
```

---

## 📈 Results Summary

The following benchmarks were obtained on the Cityscapes validation set (512x512 resolution).

| Model | mIoU | Accuracy | Dice | Latency (Avg ms) |
| :--- | :---: | :---: | :---: | :---: |
| **DeepLabV3+** | 0.6702 | 94.22% | 0.5578 | 7.26 |
| **SegFormer** | 0.6598 | 93.67% | 0.5280 | 8.91 |
| **PSPNet** | 0.6392 | 93.21% | 0.5556 | 6.71 |
| **DeepLabV3** | 0.6273 | 93.11% | 0.5325 | 6.02 |
| **DeepLabV1** | 0.6173 | 92.75% | 0.5416 | 7.55 |
| **UNet** | 0.6115 | 0.9356 | 0.5586 | 16.33 |

---

## 🔍 Visualization & Monitoring

### TensorBoard
Monitor training progress, loss curves, and mIoU in real-time:
```bash
tensorboard --logdir tensorboard/
```

---

## 📂 Project Structure
```text
SemanticSegmentation/
├── models/             # Architecture implementations
├── configs/            # Model-specific configurations
├── utils/              # Dataset loaders, metrics, and trainer
├── checkpoints/        # Saved weights (.pth)
├── results/            # Evaluation JSON summaries
├── run_training.py     # Main training entry point
├── test.py             # Accuracy evaluation script
└── performer.py        # Latency benchmarking script
```
