# CNN from Scratch (PyTorch)

simple convolutional neural network on MNIST. conv layers + pooling + fully connected. the pooling layer shape math broke my brain.

## what it does

- Conv2d -> ReLU -> MaxPool -> Conv2d -> ReLU -> MaxPool -> FC layers
- trains on MNIST
- prints accuracy per epoch
- way better than the feedforward net

## how to run

```bash
pip install torch torchvision
python cnn.py
```

## what i learned

- conv layers preserve spatial structure (that's the whole point, i know)
- MaxPool2d halves your spatial dims but doubles your channels (sort of)
- the transition from conv to FC requires careful flattening
- CNNs absolutely destroy feedforward nets on image data

TODO: try different kernel sizes, add batch normalization, visualize filters
