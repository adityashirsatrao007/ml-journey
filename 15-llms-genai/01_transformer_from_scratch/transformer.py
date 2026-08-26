"""
Transformer Block from Scratch
implementing multi-head attention, feedforward, positional encoding
this took me DAYS to get right. attention is weird at first.

TODO: add layer norm before attention (pre-norm vs post-norm)
TODO: add dropout between layers
TODO: add encoder-decoder attention for seq2seq tasks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    """sinusoidal positional encoding — the original transformer paper approach"""

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        # even indices get sin, odd get cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # shape: (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x shape: (batch, seq_len, d_model)
        # print(f"pos encoding input shape: {x.shape}")  # debug
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]


class MultiHeadAttention(nn.Module):
    """
    multi-head self-attention
    the key insight: split into h heads, compute attention in parallel, concat
    """

    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        # Q, K, V: (batch, n_heads, seq_len, d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        # print(f"attention scores shape: {scores.shape}")  # debug

        if mask is not None:
            # mask: (batch, 1, 1, seq_len) or (batch, 1, seq_len, seq_len)
            scores = scores.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        return torch.matmul(attn_weights, V), attn_weights

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

        # linear projections and reshape to (batch, n_heads, seq_len, d_k)
        Q = self.W_q(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        # compute attention
        attn_output, attn_weights = self.scaled_dot_product_attention(Q, K, V, mask)
        # print(f"attn output shape: {attn_output.shape}")  # (batch, n_heads, seq_len, d_k)

        # concat heads and project
        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(batch_size, -1, self.d_model)
        )
        return self.W_o(attn_output)


class FeedForward(nn.Module):
    """simple 2-layer feedforward with ReLU"""

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        return self.linear2(F.relu(self.linear1(x)))


class TransformerBlock(nn.Module):
    """
    single transformer block: attention + feedforward + residual + layer norm
    TODO: try pre-norm (norm before attention) vs post-norm (norm after)
    """

    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.feedforward = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        # self-attention with residual connection
        attn_out = self.attention(x, x, x, mask)
        x = self.norm1(x + attn_out)  # residual + layer norm

        # feedforward with residual connection
        ff_out = self.feedforward(x)
        x = self.norm2(x + ff_out)
        return x


class MiniTransformer(nn.Module):
    """
    small transformer for testing — just an embedding + N blocks + output head
    """

    def __init__(self, vocab_size, d_model=128, n_heads=4, d_ff=256, n_layers=2, max_len=512):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.output_head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        # x: (batch, seq_len) of token indices
        x = self.embedding(x)
        x = self.pos_encoding(x)
        # print(f"after pos encoding: {x.shape}")  # (batch, seq_len, d_model)

        for i, block in enumerate(self.blocks):
            x = block(x)
            # print(f"after block {i}: {x.shape}")

        logits = self.output_head(x)
        return logits


if __name__ == "__main__":
    # quick sanity check
    batch_size, seq_len, vocab_size = 2, 16, 100
    model = MiniTransformer(vocab_size, d_model=128, n_heads=4, d_ff=256, n_layers=2)

    dummy_input = torch.randint(0, vocab_size, (batch_size, seq_len))
    print(f"input shape: {dummy_input.shape}")

    output = model(dummy_input)
    print(f"output shape: {output.shape}")
    # should be (2, 16, 100) — batch, seq_len, vocab_size

    # count params
    total_params = sum(p.numel() for p in model.parameters())
    print(f"total params: {total_params:,}")

    # TODO: add training loop with some text data
    # TODO: add causal mask for autoregressive generation
    # TODO: try with real data like wikitext or shakespeare
