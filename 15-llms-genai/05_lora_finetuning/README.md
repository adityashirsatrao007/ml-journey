# 05 - LoRA Fine-Tuning

implementing Low-Rank Adaptation from scratch. the key insight behind parameter-efficient fine-tuning.

## the math

instead of updating full weight matrix W (d x d):
```
W' = W + ΔW
```

LoRA decomposes ΔW into two low-rank matrices:
```
ΔW = B @ A  where B is (d x r), A is (r x d), r << d
```

so instead of d² parameters, we only train 2 * d * r parameters.

## what's in here

- **LoRALayer** — raw LoRA implementation with frozen weight + low-rank update
- **LoRALinear** — wraps any `nn.Linear` with LoRA
- **SVD decomposition demo** — shows how rank affects reconstruction quality
- **Training demo** — shows LoRA training with minimal trainable params

## usage

```bash
python lora_finetuning.py
```

## key observations

- rank=4 gives good compression with low error for most tasks
- LoRA is typically applied to attention layers (Q, K, V, O projections)
- after training, LoRA weights can be merged back into the original model
- QLoRA adds quantization on top — fine-tune 70B models on a single GPU

## TODOs

- [ ] apply LoRA to real pretrained model (GPT-2, LLaMA)
- [ ] compare full fine-tune vs LoRA vs QLoRA
- [ ] implement weight merging (merge LoRA back into base)
- [ ] LoRA on all attention layers vs just Q,K
- [ ] measure quality on benchmarks (MMLU, HellaSwag)
