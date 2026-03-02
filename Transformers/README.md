# Transformer English-Vietnamese Translation

A complete implementation of a Transformer model for English-to-Vietnamese machine translation, trained on the TED Talk parallel corpus.

## 📋 Overview

This project is a simple implement **Attention Is All You Need** from scratch using PyTorch for translating English text to Vietnamese. 


## 🎯 Key Results

- **Best Validation Loss**: 2.4833 ✓ (Epoch 20)
- **Test Loss**: 2.5862
- **Model Parameters**: 22,795,808
- **Training Time**: ~140 minutes (20 epochs)
- **Dataset**: 133,317 training sentences


## 📊 Sample Translations

| English | Vietnamese |
|---------|------------|
| I am computer science student | tôi là sinh viên khoa học máy tính |
| Thank you very much | cảm ơn rất nhiều |
| What is your name ? | tên của bạn là gì ? |
| The weather is beautiful today | thời tiết ngày nay là đẹp đẽ |
| Do you speak english ? | bạn có nói tiếng anh không ? |

## 🏗️ Architecture

### Model Configuration
```
Transformer Encoder-Decoder
├── Embedding Size: 256
├── Attention Heads: 8
├── Encoder Layers: 4
├── Decoder Layers: 4
├── Feed-Forward Expansion: 4
└── Max Sequence Length: 100 tokens
```

### Components
- **Self-Attention**: Multi-head self-attention mechanism
- **Feed-Forward Network**: Position-wise feed-forward networks
- **Layer Normalization**: For stable training
- **Positional Encoding**: Sinusoidal positional embeddings
- **Masking**: Source padding mask and target causal mask

## 📚 Dataset

### Source
- **TED Talk Corpus**: High-quality English-Vietnamese parallel sentences
- **Training**: 133,317 sentences (95%)
- **Validation**: 6,666 sentences (5%)
- **Test**: 1,553 sentences

### Vocabulary
- **English**: 20,000 tokens
- **Vietnamese**: 20,000 tokens
- **Special Tokens**: `<PAD>`, `<UNK>`, `<SOS>`, `<EOS>`

## 🚀 Quick Start

### Training
```bash
python train.py
```

### Inference
```bash
python inference.py
```
