"""
LoRA from Scratch
implementing Low-Rank Adaptation concept without any library
showing how low-rank decomposition reduces trainable parameters

this is the key insight behind efficient LLM fine-tuning:
instead of updating all W (d x d), update W + BA where B is (d x r) and A is (r x d)
r << d, so we save a LOT of parameters

TODO: compare rank r=1,4,8,16 performance
TODO: apply to actual model and measure quality
TODO: add LoRA to attention layers (Q, K, V, O)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALayer(nn.Module):
    """
    Low-Rank Adaptation layer
    W' = W + (B @ A) * (alpha / r)

    where:
    - W is frozen pretrained weight (d_out x d_in)
    - A is (r x d_in), initialized with Kaiming uniform
    - B is (d_out x r), initialized to zero
    - r is the rank (much smaller than d)
    - alpha is a scaling factor
    """

    def __init__(self, in_features, out_features, rank=4, alpha=1.0):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # frozen pretrained weight
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features), requires_grad=False
        )

        # LoRA matrices
        self.lora_A = nn.Parameter(torch.randn(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        # initialize A with Kaiming uniform
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

    def forward(self, x):
        # frozen forward pass
        frozen_output = F.linear(x, self.weight)

        # LoRA forward pass: x @ A^T @ B^T * scaling
        lora_output = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling

        return frozen_output + lora_output


class LoRALinear(nn.Module):
    """
    full linear layer with LoRA applied
    easier to use than raw LoRALayer
    """

    def __init__(self, original_linear, rank=4, alpha=1.0):
        super().__init__()
        self.original = original_linear
        self.original.weight.requires_grad_(False)
        if self.original.bias is not None:
            self.original.bias.requires_grad_(False)

        in_features = original_linear.in_features
        out_features = original_linear.out_features

        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.scaling = alpha / rank

    def forward(self, x):
        frozen = self.original(x)
        lora = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return frozen + lora


def demo_low_rank_decomposition():
    """show how low-rank approximation works"""
    print("=" * 60)
    print("LOW-RANK DECOMPOSITION DEMO")
    print("=" * 60)

    # create a "weight matrix" with some structure
    d = 64  # dimension
    original_weight = torch.randn(d, d)

    # full rank would be d x d = 4096 params
    # low rank: B (d x r) + A (r x d) = 2 * d * r params

    for rank in [1, 4, 8, 16]:
        # SVD decomposition
        U, S, V = torch.linalg.svd(original_weight)

        # reconstruct with rank r
        U_r = U[:, :rank]
        S_r = S[:rank]
        V_r = V[:rank, :]

        approx = U_r @ torch.diag(S_r) @ V_r
        error = (original_weight - approx).norm() / original_weight.norm()

        full_params = d * d
        lora_params = 2 * d * rank
        compression = full_params / lora_params

        print(f"\nrank={rank:2d}:")
        print(f"  full params: {full_params}")
        print(f"  lora params: {lora_params}")
        print(f"  compression: {compression:.1f}x")
        print(f"  reconstruction error: {error:.4f}")


def demo_lora_training():
    """show LoRA in a training context"""
    print("\n" + "=" * 60)
    print("LORA TRAINING DEMO")
    print("=" * 60)

    d_in, d_out = 128, 64
    rank = 4

    # original frozen layer
    original = nn.Linear(d_in, d_out, bias=False)
    original.weight.requires_grad_(False)

    # add LoRA
    lora_layer = LoRALinear(original, rank=rank, alpha=1.0)

    # count params
    total = sum(p.numel() for p in lora_layer.parameters())
    trainable = sum(p.numel() for p in lora_layer.parameters() if p.requires_grad)
    frozen = total - trainable

    print(f"total params: {total}")
    print(f"trainable (LoRA): {trainable}")
    print(f"frozen (original): {frozen}")
    print(f"trainable ratio: {trainable/total*100:.1f}%")

    # dummy training
    optimizer = torch.optim.AdamW(
        [p for p in lora_layer.parameters() if p.requires_grad], lr=1e-3
    )

    for step in range(50):
        x = torch.randn(8, d_in)
        target = torch.randn(8, d_out)

        output = lora_layer(x)
        loss = F.mse_loss(output, target)

        if step % 10 == 0:
            print(f"step {step:3d}: loss = {loss.item():.4f}")

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"\nfinal loss: {loss.item():.4f}")


if __name__ == "__main__":
    demo_low_rank_decomposition()
    demo_lora_training()

    # TODO: apply LoRA to a real pretrained model (GPT-2, LLaMA)
    # TODO: compare full fine-tune vs LoRA vs QLoRA
    # TODO: measure quality on benchmark tasks
    # TODO: implement LoRA merging (merge weights back into original)
