# Autoencoder (PyTorch)

simple autoencoder for MNIST. encode images to a low-dimensional space, then reconstruct them. watching bad reconstructions slowly improve is oddly satisfying.

## what it does

- encoder: 784 -> 128 -> 32 (latent space)
- decoder: 32 -> 128 -> 784
- trains to reconstruct MNIST digits
- saves reconstruction samples for visualization

## how to run

```bash
pip install torch torchvision matplotlib
python autoencoder.py
```

## what i learned

- autoencoders learn compressed representations (like PCA but nonlinear)
- the bottleneck forces the network to learn useful features
- reconstruction loss = MSE between input and output
- latent space can be used for generation, denoising, etc.

TODO: add variational autoencoder (VAE), try denoising autoencoder, generate new digits from latent space
