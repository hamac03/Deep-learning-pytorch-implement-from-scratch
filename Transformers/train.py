import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import re
import os
from transformers import Transformer
import math
from datetime import datetime

# ============= DATASET CLASS =============
class EnglishVietnameseDataset(Dataset):
    """English-Vietnamese translation dataset"""
    
    def __init__(self, en_file, vi_file, en_vocab, vi_vocab, max_len=100):
        self.en_lines = []
        self.vi_lines = []
        self.en_vocab = en_vocab
        self.vi_vocab = vi_vocab
        self.max_len = max_len
        self.sos_idx_en = en_vocab.get('<SOS>', 2)
        self.eos_idx_en = en_vocab.get('<EOS>', 3)
        self.pad_idx_en = en_vocab.get('<PAD>', 0)
        self.sos_idx_vi = vi_vocab.get('<SOS>', 2)
        self.eos_idx_vi = vi_vocab.get('<EOS>', 3)
        self.pad_idx_vi = vi_vocab.get('<PAD>', 0)
        
        # Read files
        with open(en_file, 'r', encoding='utf-8') as f:
            self.en_lines = [line.strip() for line in f.readlines()]
        
        with open(vi_file, 'r', encoding='utf-8') as f:
            self.vi_lines = [line.strip() for line in f.readlines()]
        
        print(f"Loaded {len(self.en_lines)} English sentences")
        print(f"Loaded {len(self.vi_lines)} Vietnamese sentences")
        
        # Ensure same length
        min_len = min(len(self.en_lines), len(self.vi_lines))
        self.en_lines = self.en_lines[:min_len]
        self.vi_lines = self.vi_lines[:min_len]
    
    def __len__(self):
        return len(self.en_lines)
    
    def __getitem__(self, idx):
        en_text = self.en_lines[idx]
        vi_text = self.vi_lines[idx]
        
        # Tokenize
        en_tokens = self.tokenize(en_text)[:self.max_len]
        vi_tokens = self.tokenize(vi_text)[:self.max_len]
        
        # Encode
        en_indices = self.encode(en_tokens, self.en_vocab)
        vi_indices = self.encode(vi_tokens, self.vi_vocab)
        
        return {
            'src': torch.tensor(en_indices, dtype=torch.long),
            'tgt': torch.tensor(vi_indices, dtype=torch.long)
        }
    
    def tokenize(self, text):
        """Simple tokenization with lowercasing"""
        text = text.lower()
        # Remove HTML entities
        text = re.sub(r'&[a-z]+;', '', text)
        # Split by spaces
        tokens = text.split()
        return tokens
    
    def encode(self, tokens, vocab):
        """Convert tokens to indices with SOS, EOS, PAD"""
        indices = [self.sos_idx_en if vocab == self.en_vocab else self.sos_idx_vi]
        
        for token in tokens:
            idx = vocab.get(token, 1)  # 1 is UNK
            indices.append(idx)
        
        indices.append(self.eos_idx_en if vocab == self.en_vocab else self.eos_idx_vi)
        
        # Pad
        pad_idx = self.pad_idx_en if vocab == self.en_vocab else self.pad_idx_vi
        while len(indices) < self.max_len + 2:
            indices.append(pad_idx)
        
        return indices[:self.max_len + 2]


def build_vocab(file_path, max_vocab=10000):
    """Build vocabulary from file"""
    vocab = {
        '<PAD>': 0,
        '<UNK>': 1,
        '<SOS>': 2,
        '<EOS>': 3
    }
    word_freq = {}
    
    print(f"Building vocabulary from {file_path}...")
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Reading file"):
            text = line.strip().lower()
            text = re.sub(r'&[a-z]+;', '', text)
            tokens = text.split()
            for token in tokens:
                word_freq[token] = word_freq.get(token, 0) + 1
    
    # Sort by frequency
    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
    
    idx = 4
    for word, freq in sorted_words[:max_vocab]:
        if idx < max_vocab:
            vocab[word] = idx
            idx += 1
        else:
            break
    
    print(f"Vocabulary size: {len(vocab)}")
    return vocab


# ============= MAIN =============
def main():
    print("=" * 70)
    print("TRANSFORMER ENGLISH-VIETNAMESE TRANSLATION (Real Dataset)")
    print("=" * 70)
    
    # Paths
    data_dir = '/home/system/wwwroot/moving/cvuser_training/self/implement_from_scratch/Transformers/data'
    en_train_file = os.path.join(data_dir, 'train.en')
    vi_train_file = os.path.join(data_dir, 'train.vi')
    en_test_file = os.path.join(data_dir, 'tst2012.en')
    vi_test_file = os.path.join(data_dir, 'tst2012.vi')
    
    # Hyperparameters
    embed_size = 256
    heads = 8
    num_layers = 4
    forward_expansion = 4
    dropout = 0.1
    max_len = 100
    batch_size = 32
    num_epochs = 20
    learning_rate = 0.0001
    max_vocab = 20000
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    print(f"Hyperparameters:")
    print(f"  - embed_size: {embed_size}")
    print(f"  - heads: {heads}")
    print(f"  - num_layers: {num_layers}")
    print(f"  - batch_size: {batch_size}")
    print(f"  - max_len: {max_len}")
    print(f"  - epochs: {num_epochs}")
    
    # Build vocabularies
    print("\n[1] Building vocabularies...")
    en_vocab = build_vocab(en_train_file, max_vocab)
    vi_vocab = build_vocab(vi_train_file, max_vocab)
    
    print(f"English vocab size: {len(en_vocab)}")
    print(f"Vietnamese vocab size: {len(vi_vocab)}")
    
    # Create datasets
    print("\n[2] Creating datasets...")
    train_dataset = EnglishVietnameseDataset(en_train_file, vi_train_file, en_vocab, vi_vocab, max_len)
    test_dataset = EnglishVietnameseDataset(en_test_file, vi_test_file, en_vocab, vi_vocab, max_len)
    
    # Split training data
    train_size = int(0.95 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_subset, val_subset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
    
    # DataLoaders
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Training samples: {len(train_subset)}")
    print(f"Validation samples: {len(val_subset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Initialize model
    print("\n[3] Initializing model...")
    model = Transformer(
        src_vocab_size=len(en_vocab),
        trg_vocab_size=len(vi_vocab),
        src_pad_idx=en_vocab['<PAD>'],
        trg_pad_idx=vi_vocab['<PAD>'],
        embed_size=embed_size,
        num_layers=num_layers,
        heads=heads,
        forward_expansion=forward_expansion,
        dropout=dropout,
        device=device,
        max_length=max_len + 2
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=vi_vocab['<PAD>'])
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    # Training loop
    print("\n[4] Training model...")
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        
        for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1} Train")):
            src = batch['src'].to(device)
            tgt = batch['tgt'].to(device)
            
            # Forward pass
            output = model(src, tgt[:, :-1])
            output = output.reshape(-1, len(vi_vocab))
            target = tgt[:, 1:].reshape(-1)
            
            loss = criterion(output, target)
            train_loss += loss.item()
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1} Val"):
                src = batch['src'].to(device)
                tgt = batch['tgt'].to(device)
                
                output = model(src, tgt[:, :-1])
                output = output.reshape(-1, len(vi_vocab))
                target = tgt[:, 1:].reshape(-1)
                
                loss = criterion(output, target)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Val Loss: {avg_val_loss:.4f}")
        
        # Learning rate scheduler
        scheduler.step(avg_val_loss)
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'best_model.pt')
            patience_counter = 0
            print(f"  [✓] Best model saved! Loss: {best_val_loss:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  [!] Early stopping at epoch {epoch+1}")
                break
    
    # Load best model
    print("\n[5] Loading best model...")
    model.load_state_dict(torch.load('best_model.pt', weights_only=True))
    
    # Test on test set
    print("\n[6] Evaluating on test set...")
    model.eval()
    test_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            src = batch['src'].to(device)
            tgt = batch['tgt'].to(device)
            
            output = model(src, tgt[:, :-1])
            output = output.reshape(-1, len(vi_vocab))
            target = tgt[:, 1:].reshape(-1)
            
            loss = criterion(output, target)
            test_loss += loss.item()
    
    avg_test_loss = test_loss / len(test_loader)
    print(f"\nTest Loss: {avg_test_loss:.4f}")
    
    # Save metrics
    with open('training_metrics.txt', 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("TRANSFORMER ENGLISH-VIETNAMESE TRANSLATION\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Timestamp: {datetime.now()}\n")
        f.write(f"Device: {device}\n\n")
        f.write("Hyperparameters:\n")
        f.write(f"  - embed_size: {embed_size}\n")
        f.write(f"  - heads: {heads}\n")
        f.write(f"  - num_layers: {num_layers}\n")
        f.write(f"  - forward_expansion: {forward_expansion}\n")
        f.write(f"  - dropout: {dropout}\n")
        f.write(f"  - batch_size: {batch_size}\n")
        f.write(f"  - learning_rate: {learning_rate}\n")
        f.write(f"  - max_len: {max_len}\n\n")
        f.write("Vocabulary:\n")
        f.write(f"  - English vocab size: {len(en_vocab)}\n")
        f.write(f"  - Vietnamese vocab size: {len(vi_vocab)}\n\n")
        f.write("Model:\n")
        f.write(f"  - Total parameters: {total_params:,}\n\n")
        f.write("Results:\n")
        f.write(f"  - Best validation loss: {best_val_loss:.4f}\n")
        f.write(f"  - Test loss: {avg_test_loss:.4f}\n")
    
    print("\n" + "=" * 70)
    print("[✓] Training completed!")
    print(f"[✓] Best model saved to: best_model.pt")
    print(f"[✓] Metrics saved to: training_metrics.txt")
    print("=" * 70)

if __name__ == "__main__":
    main()
