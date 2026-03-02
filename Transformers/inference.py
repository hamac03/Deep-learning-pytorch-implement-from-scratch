import torch
import torch.nn as nn
from transformers import Transformer
import re
import os
from collections import Counter
from tqdm import tqdm

# ============= LOAD VOCABS =============
def build_vocab(file_path, max_vocab=10000):
    """Build vocabulary from file"""
    vocab = {
        '<PAD>': 0,
        '<UNK>': 1,
        '<SOS>': 2,
        '<EOS>': 3
    }
    word_freq = {}
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc=f"Reading {os.path.basename(file_path)}"):
            text = line.strip().lower()
            text = re.sub(r'&[a-z]+;', '', text)
            tokens = text.split()
            for token in tokens:
                word_freq[token] = word_freq.get(token, 0) + 1
    
    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
    
    idx = 4
    for word, freq in sorted_words[:max_vocab]:
        if idx < max_vocab:
            vocab[word] = idx
            idx += 1
        else:
            break
    
    return vocab


def load_vocabs():
    """Load vocabularies"""
    print("[1] Loading vocabularies...")
    data_dir = '/home/system/wwwroot/moving/cvuser_training/self/implement_from_scratch/Transformers/data'
    en_vocab = build_vocab(os.path.join(data_dir, 'train.en'), max_vocab=20000)
    vi_vocab = build_vocab(os.path.join(data_dir, 'train.vi'), max_vocab=20000)
    
    print(f"English vocab size: {len(en_vocab)}")
    print(f"Vietnamese vocab size: {len(vi_vocab)}")
    
    return en_vocab, vi_vocab


def load_model(en_vocab, vi_vocab, device):
    """Load trained model"""
    print("\n[2] Loading model...")
    
    embed_size = 256
    heads = 8
    num_layers = 4
    forward_expansion = 4
    dropout = 0.1
    max_len = 100
    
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
    
    # Load weights
    if os.path.exists('best_model.pt'):
        model.load_state_dict(torch.load('best_model.pt', weights_only=True))
        print("[✓] Model loaded successfully!")
    else:
        print("[!] best_model.pt not found. Using untrained model.")
    
    return model


def tokenize(text):
    """Simple tokenization"""
    text = text.lower()
    text = re.sub(r'&[a-z]+;', '', text)
    tokens = text.split()
    return tokens


def encode(tokens, vocab, max_len=100):
    """Encode tokens to indices"""
    sos_idx = vocab['<SOS>']
    eos_idx = vocab['<EOS>']
    pad_idx = vocab['<PAD>']
    
    indices = [sos_idx]
    for token in tokens[:max_len]:
        indices.append(vocab.get(token, 1))
    indices.append(eos_idx)
    
    # Pad
    while len(indices) < max_len + 2:
        indices.append(pad_idx)
    
    return indices[:max_len + 2]


def decode(indices, vocab, skip_special=True):
    """Decode indices to text"""
    reverse_vocab = {v: k for k, v in vocab.items()}
    
    tokens = []
    for idx in indices:
        token = reverse_vocab.get(idx, '<UNK>')
        if skip_special:
            if token not in ['<PAD>', '<SOS>', '<EOS>', '<UNK>']:
                tokens.append(token)
        else:
            tokens.append(token)
    
    return ' '.join(tokens)


def translate(model, text, en_vocab, vi_vocab, device, max_len=100):
    """Translate English to Vietnamese"""
    model.eval()
    
    # Encode
    tokens = tokenize(text)
    en_indices = encode(tokens, en_vocab, max_len)
    src = torch.tensor(en_indices).unsqueeze(0).to(device)
    
    with torch.no_grad():
        # Encoder
        src_mask = model.make_src_mask(src)
        encoder_src = model.encoder(src, src_mask)
        
        # Decoder - greedy decoding
        trg_indices = [vi_vocab['<SOS>']]
        
        for _ in range(max_len):
            trg_tensor = torch.tensor(trg_indices).unsqueeze(0).to(device)
            trg_mask = model.make_trg_mask(trg_tensor)
            
            output = model.decoder(trg_tensor, encoder_src, src_mask, trg_mask)
            next_token = output[0, -1, :].argmax(dim=-1).item()
            
            trg_indices.append(next_token)
            
            if next_token == vi_vocab['<EOS>']:
                break
    
    # Decode
    translation = decode(trg_indices, vi_vocab, skip_special=True)
    return translation


# ============= MAIN =============
def main():
    print("=" * 70)
    print("TRANSFORMER ENGLISH-VIETNAMESE INFERENCE")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}\n")
    
    # Load vocabularies
    en_vocab, vi_vocab = load_vocabs()
    
    # Load model
    model = load_model(en_vocab, vi_vocab, device)
    
    # Test sentences
    print("\n[3] Testing translations...")
    print("=" * 70)
    
    test_sentences = [
        "I am computer science student",
        "It's very nice to see you again",
        "Thank you very much",
        "I love machine learning",
        "Deep learning is amazing",
        "What is your name ?",
        "Where are you from",
        "Harry Potter is one of the most popular book",
        "The weather is beautiful today",
        "Do you speak english ?",
    ]
    
    for i, sentence in enumerate(test_sentences, 1):
        translation = translate(model, sentence, en_vocab, vi_vocab, device)
        print(f"\n[{i}] EN: {sentence}")
        print(f"    VI: {translation}")
    
    print("\n" + "=" * 70)
    print("[✓] Inference completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
