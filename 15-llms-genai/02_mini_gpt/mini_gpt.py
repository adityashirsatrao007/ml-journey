"""
Character-level GPT
training on a small text corpus to generate Shakespeare-like text
super simple but surprisingly effective for learning how GPT works

TODO: switch to token-level with tiktoken/BPE
TODO: add learning rate scheduler
TODO: add gradient clipping
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CharGPT(nn.Module):
    """character-level GPT model"""

    def __init__(self, vocab_size, d_model=64, n_heads=4, n_layers=2, block_size=128):
        super().__init__()
        self.block_size = block_size

        # token and position embeddings
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)

        # transformer blocks
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(n_layers)
        ])

        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        # idx: (batch, seq_len)
        B, T = idx.shape
        tok_emb = self.token_emb(idx)
        pos_emb = self.pos_emb(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb

        # causal mask — prevent attending to future tokens
        mask = torch.triu(torch.ones(T, T, device=idx.device), diagonal=1).bool()

        for block in self.blocks:
            x = block(x, src_mask=mask)

        x = self.ln(x)
        logits = self.head(x)
        return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8):
        """generate text autoregressively"""
        for _ in range(max_new_tokens):
            # crop to block_size
            idx_cond = idx[:, -self.block_size:]
            logits = self(idx_cond)
            # get last token logits
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, idx_next], dim=1)
        return idx


def prepare_data(text, block_size, batch_size):
    """convert text to tensor and create batches"""
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}

    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: "".join([itos[i] for i in l])

    data = torch.tensor(encode(text), dtype=torch.long)

    # train/val split
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]

    def get_batch(split):
        d = train_data if split == "train" else val_data
        ix = torch.randint(len(d) - block_size, (batch_size,))
        x = torch.stack([d[i : i + block_size] for i in ix])
        y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
        return x, y

    return vocab_size, encode, decode, get_batch


if __name__ == "__main__":
    # TODO: replace with a bigger dataset (shakespeare full, openwebtext)
    sample_text = """
    To be, or not to be, that is the question:
    Whether 'tis nobler in the mind to suffer
    The slings and arrows of outrageous fortune,
    Or to take arms against a sea of troubles
    And by opposing end them. To die: to sleep;
    No more; and by a sleep to say we end
    The heart-ache and the thousand natural shocks
    That flesh is heir to, 'tis a consummation
    Devoutly to be wish'd. To die, to sleep;
    To sleep: perchance to dream: ay, there's the rub;
    For in that sleep of death what dreams may come
    """

    block_size = 64
    batch_size = 8
    vocab_size, encode, decode, get_batch = prepare_data(sample_text, block_size, batch_size)

    print(f"vocab size: {vocab_size}")
    print(f"encoded sample: {encode('To be')}")
    print(f"decoded back: {decode(encode('To be'))}")

    model = CharGPT(vocab_size, d_model=64, n_heads=4, n_layers=2, block_size=block_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {total_params:,}")

    # training loop
    n_epochs = 100
    for step in range(n_epochs):
        xb, yb = get_batch("train")

        logits = model(xb)
        loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))

        if step % 20 == 0:
            print(f"step {step}: loss = {loss.item():.4f}")

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # generate some text
    context = torch.tensor([encode("To ")])
    generated = model.generate(context, max_new_tokens=200, temperature=0.8)
    print("\n--- generated text ---")
    print(decode(generated[0].tolist()))
