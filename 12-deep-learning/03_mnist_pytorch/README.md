# MNIST with PyTorch (Feedforward)

simple feedforward neural network on MNIST using PyTorch. after doing everything in numpy, pytorch feels like magic.

## what it does

- loads MNIST via torchvision
- 2-layer feedforward network (784 -> 128 -> 10)
- trains and evaluates on test set
- prints accuracy per epoch

## how to run

```bash
pip install torch torchvision
python mnist_pytorch.py
```

## what i learned

- DataLoader makes batching trivial
- CrossEntropyLoss combines log_softmax + NLLLoss (one less thing to worry about)
- model.eval() vs model.train() matters for dropout/batchnorm
- GPU support is basically just .to(device) everywhere

TODO: add confusion matrix, try different architectures, add learning rate scheduler
