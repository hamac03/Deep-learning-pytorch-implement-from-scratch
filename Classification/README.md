# ImageNet-1k Classification from Scratch

A comprehensive collection of popular Deep Learning architectures implemented from scratch using PyTorch and evaluated on the ImageNet-1k dataset.

## 🚀 Project Overview

This project aims to implement and compare various state-of-the-art image classification models. All models are trained on the ILSVRC-2012 (ImageNet-1k) dataset to ensure a fair comparison of performance and efficiency.

### Supported Architectures
- **ResNet50**: Deep Residual Learning for Image Recognition
- **DenseNet**: Densely Connected Convolutional Networks
- **VGG**: Very Deep Convolutional Networks for Large-Scale Image Recognition
- **MobileNet / MobileNetV2**: Efficient Convolutional Neural Networks for Mobile Vision Applications
- **Inception (GoogLeNet)**: Going Deeper with Convolutions
- **Vision Transformer (ViT)**: An Image is Worth 16x16 Words
- **EfficientNet (B0)**: Rethinking Model Scaling for Convolutional Neural Networks

---

## 📦 Getting Started

### 1. Dataset Preparation
The project uses the `Hugging Face` version of ImageNet-1k. 
1. Create a `.env` file in the root directory:
   ```env
   HF_TOKEN=your_huggingface_token_here
   ```
2. Run the download script:
   ```bash
   python download_imagenet.py
   ```

---

## 🏋️ Training Models

To train a specific model (e.g., ResNet50):
```bash
python train.py --model resnet --batch_size 256 --device cuda
```

### Advanced Training Options
- `--epochs`: Override default number of epochs.
- `--use_mixed_precision`: Enable FP16 training for faster performance.
- `--use_cutmix`: Enable CutMix data augmentation.
- `--resume`: Path to a checkpoint to resume training from.

---

## 📊 Evaluation & Testing

The evaluation is split into two specialized scripts for high accuracy and performance measurement precision.

### 1. Accuracy Evaluation (`test.py`)
Measured on validation batches (default BS=128) for high-throughput testing.
```bash
python test.py --model all --limit 0 --batch_size 128
```
- `--visualize`: Generate a grid of predictions in `results/`.
- `--limit`: Max number of images to test (0 for all).

### 2. Latency Benchmarking (`performer.py`)
Measured on single images (BS=1) with a warmup period to reflect real-world, real-time performance.
```bash
python performer.py --model all --warmup 20 --iterations 100
```
- `--warmup`: Number of iterations to heat up the GPU/CPU.
- `--iterations`: Number of timed runs to average.

---

## 📈 Results Summary

The following benchmarks were obtained on the ImageNet-1k validation set. 
> [!IMPORTANT]
> **Latency** values now represent **Single Image (Batch Size 1)** inference time, which is more accurate for real-time applications than amortized batch latency.

| Model | Top-1 Acc | Top-5 Acc | Latency (Avg ms) |
| :--- | :---: | :---: | :---: |
| **Vision Transformer** | 78.59% | 94.21% | 5.27 |
| **EfficientNet (B0)** | 74.45% | 91.97% | 6.21 |
| **ResNet-50** | 72.36% | 91.04% | 5.43 |
| **DenseNet-121** | 70.34% | 89.97% | 11.98 |
| **MobileNet** | 67.64% | 88.25% | 2.07 |
| **MobileNetV2** | 66.40% | 87.51% | 3.88 |
| **Inception** | 64.76% | 86.63% | 6.60 |
| **VGG-16** | 51.02% | 76.82% | 1.73 |

> [!NOTE]
> Latency was measured on **Single Image (Batch Size 1)** using real ImageNet validation data. Models with fewer, larger layers (like **VGG-16** and **ViT**) exhibit lower latency at BS=1 due to reduced kernel launch overhead, while deeper or more complex models (like **DenseNet**) are impacted by memory operations.

---

## 🔍 Visualization & Monitoring

### Prediction Analysis
The `test.py` script generates a visualization of predictions (saved in `results/vis_<model_name>.png`). Green labels indicate correct predictions, while red labels indicate misclassifications.

### TensorBoard
Monitor training progress, loss curves, and accuracy in real-time:
```bash
tensorboard --logdir tensorboard/
```

---

## 📂 Project Structure
```text
Classification/
├── models/             # Implementation of architectures
├── configs_train/      # Hyperparameters and model configs
├── utils_train/        # Data loader, trainer, and logging utilities
├── checkpoints/        # Saved model weights (.pth)
├── results/            # Evaluation summaries and plots
├── train.py            # Main training script
└── test.py             # Evaluation and visualization script
```
