import torch
import torch.nn as nn

class BERTEmbedding(nn.Module):
    def __init__(self, vocab_size, max_len, embed_dim, dropout):
        super().__init__()
        self.tok_embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Embedding(max_len, embed_dim)
        self.seg_embedding = nn.Embedding(max_len, embed_dim) 
        self.dropout = nn.Dropout(dropout)

        self.pos_in = torch.arange(0, max_len).unsqueeze(0)

    def forward(self, seq, seg):
        embed_val = self.tok_embedding(seq) + self.seg_embedding(seg) + self.pos_embedding(self.pos_in[:, :seq.size(1)])
        return self.dropout(embed_val)

class BERT(nn.Module):
    def __init__(self, vocab_size, max_len, n_layers, embed_dim, attention_heads, dropout):
        super().__init__()
        self.embedding = BERTEmbedding(vocab_size, max_len, embed_dim, dropout)
        # Additional layers like Transformer blocks would be defined here

    def forward(self, seq, seg):
        embed_val = self.embedding(seq, seg)
        # Forward pass through additional layers would go here
        return embed_val

if __name__=="__main__":
    VOCAB_SIZE = 30000
    MAX_LEN = 512
    N_LAYERS = 12
    EMBED_DIM = 768
    ATTENTION_HEADS = 12
    DROPOUT = 0.1

    sample_seq = torch.randint(0, VOCAB_SIZE, (32, MAX_LEN))
    sample_seg = torch.randint(0, 2, (32, MAX_LEN))

    embedding = BERTEmbedding(VOCAB_SIZE, MAX_LEN, EMBED_DIM, DROPOUT)
    output = embedding(sample_seq, sample_seg)
    print(output.shape)  # Expected output: torch.Size([32, 512, 768])