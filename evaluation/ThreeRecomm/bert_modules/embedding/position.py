import torch.nn as nn
import torch
import math


class PositionalEmbedding(nn.Module):

    def __init__(self, max_len, d_model):
        super().__init__()

        # Compute the positional encodings once in log space.
        self.pe = nn.Embedding(max_len, d_model)
        self.max_len = max_len

    def forward(self, x):
        batch_size = x.size(0)
        seq_len = x.size(1)
        # Only use position embeddings up to sequence length
        return self.pe.weight[:seq_len].unsqueeze(0).repeat(batch_size, 1, 1)
