import numpy as np

# XOR dataset - the hello world of neural nets
# honestly spent way too long on this before realizing my shapes were wrong
X = np.array([[0,0], [0,1], [1,0], [1,1]])
y = np.array([[0], [1], [1], [0]])

# network architecture
input_size = 2
hidden_size = 4  # tried 8, overkill for XOR honestly
output_size = 1

# weight initialization - random normal, seed for reproducibility
np.random.seed(42)
W1 = np.random.randn(input_size, hidden_size) * 0.5
b1 = np.zeros((1, hidden_size))
W2 = np.random.randn(hidden_size, output_size) * 0.5
b2 = np.zeros((1, output_size))

lr = 1.0  # learning rate, started at 0.1 but was too slow

def sigmoid(z):
    # clip to avoid overflow - learned this the hard way
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(a):
    return a * (1 - a)

def forward(x):
    # hidden layer
    z1 = x @ W1 + b1
    a1 = sigmoid(z1)

    # output layer
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)

    return a1, a2

def backward(x, y, a1, a2):
    global W1, b1, W2, b2

    m = x.shape[0]

    # output error
    dz2 = a2 - y  # shape: (4, 1) - good
    dW2 = a1.T @ dz2 / m
    db2 = np.sum(dz2, axis=0, keepdims=True) / m

    # hidden error
    dz1 = (dz2 @ W2.T) * sigmoid_derivative(a1)  # shape: (4, 4) - good
    dW1 = x.T @ dz1 / m
    db1 = np.sum(dz1, axis=0, keepdims=True) / m

    # update weights
    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2

def binary_cross_entropy(y_true, y_pred):
    eps = 1e-8  # avoid log(0)
    return -np.mean(y_true * np.log(y_pred + eps) + (1 - y_true) * np.log(1 - y_pred + eps))

# training loop
epochs = 5000
for epoch in range(epochs):
    a1, a2 = forward(X)
    backward(X, y, a1, a2)

    if epoch % 1000 == 0:
        loss = binary_cross_entropy(y, a2)
        print(f"epoch {epoch:4d} | loss: {loss:.6f}")

# final predictions
print("\nfinal predictions:")
_, pred = forward(X)
for i in range(len(X)):
    print(f"  {X[i]} -> {pred[i][0]:.4f} (expected {y[i][0]})")

# TODO: add momentum or adam optimizer, vanilla sgd is painfully slow
# TODO: maybe visualize the learned decision boundary
# TODO: add dropout for regularization (overkill here but good practice)
