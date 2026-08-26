# Neural Network from Scratch (NumPy)

built a 2-layer neural network using only numpy. no tensorflow, no pytorch, just matrix math and suffering.

## what it does

- forward pass with sigmoid activation
- backpropagation with binary cross-entropy loss
- trains on XOR (the classic)
- prints loss every 100 epochs so you can watch it learn

## how to run

```bash
pip install numpy
python neural_network.py
```

## what i learned

- sigmoid derivatives are annoying but manageable
- weight initialization matters more than you think
- XOR is surprisingly hard for a single neuron (need hidden layer, duh)
- debug prints are your best friend when shapes don't match

TODO: add relu option, batch training, maybe visualization of decision boundary
