# 12. Deep Learning

deep learning from basics to PyTorch. started with numpy-only neural network to understand backprop, then moved to PyTorch for CNNs and LSTMs. the backprop from scratch one took the longest to get right.

## what's inside

| folder | what it does |
|--------|-------------|
| `01_neural_network_numpy` | 2-layer NN from scratch, numpy only, XOR |
| `02_backprop_from_scratch` | standalone backprop with gradient checking |
| `03_mnist_pytorch` | feedforward net on MNIST with PyTorch |
| `04_cnn_from_scratch` | simple CNN on MNIST |
| `05_lstm_sentiment` | LSTM for sentiment classification |
| `06_autoencoder` | autoencoder with reconstruction visualization |

## order

go in order. the first two are numpy-only so you actually understand what's happening under the hood. then PyTorch makes everything 10x easier (and 10x more confusing because you don't see the math anymore).

## took me

- `01` and `02` were the hardest. backprop by hand is humbling.
- `03` felt like cheating after doing it in numpy.
- `04` CNNs are where things get cool. pooling layers broke my brain for a bit.
- `05` LSTMs... the gating mechanism took me 3 reads to get.
- `06` autoencoders are fun. watching bad reconstructions slowly get better is satisfying.

TODO: add attention mechanism notebook. maybe transformers from scratch? that's a whole other beast.
