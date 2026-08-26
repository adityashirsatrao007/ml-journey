import numpy as np

# backprop from scratch - chain rule visualization
# this took me forever to get right. like 3 hours of staring at shapes.

def forward_pass(x, w1, w2, b):
    """forward pass through a simple 2-layer net"""
    # hidden
    z1 = w1 * x
    a1 = np.maximum(0, z1)  # relu

    # output
    z2 = w2 * a1 + b
    a2 = z2  # linear output

    return z1, a1, z2, a2

def compute_loss(y_true, y_pred):
    """simple MSE loss"""
    return np.mean((y_true - y_pred) ** 2)

def backward_pass(x, y_true, z1, a1, z2, a2, w1, w2):
    """backprop with chain rule - every derivative explicit"""
    m = len(x)

    # === output layer gradients ===
    dL_da2 = 2 * (a2 - y_true) / m  # dL/dy
    da2_dz2 = 1.0  # linear activation derivative
    dL_dz2 = dL_da2 * da2_dz2  # chain rule: dL/dz2

    # gradients for w2 and b
    dL_dw2 = np.sum(dL_dz2 * a1)  # dL/dw2
    dL_db = np.sum(dL_dz2)  # dL/db

    # backprop to hidden layer
    dL_da1 = dL_dz2 * w2  # dL/da1
    da1_dz1 = (z1 > 0).astype(float)  # relu derivative
    dL_dz1 = dL_da1 * da1_dz1  # chain rule again

    # gradient for w1
    dL_dw1 = np.sum(dL_dz1 * x)  # dL/dw1

    print(f"  chain rule breakdown:")
    print(f"    dL/da2 = {dL_da2.mean():.4f}")
    print(f"    dL/dz2 = {dL_dz2.mean():.4f}")
    print(f"    dL/dw2 = {dL_dw2:.4f}")
    print(f"    dL/dw1 = {dL_dw1:.4f}")

    return dL_dw1, dL_dw2, dL_db

def gradient_check(x, y_true, w1, w2, b, eps=1e-5):
    """numerical gradient check - compare with analytical"""
    _, _, _, a2 = forward_pass(x, w1, w2, b)
    loss = compute_loss(y_true, a2)

    # numerical gradient for w1
    w1_plus = w1 + eps
    _, _, _, a2_plus = forward_pass(x, w1_plus, w2, b)
    grad_num_w1 = (compute_loss(y_true, a2_plus) - loss) / eps

    # analytical gradient
    z1, a1, z2, a2 = forward_pass(x, w1, w2, b)
    grad_ana_w1, _, _ = backward_pass(x, y_true, z1, a1, z2, a2, w1, w2)

    # compare
    diff = abs(grad_num_w1 - grad_ana_w1) / (abs(grad_num_w1) + abs(grad_ana_w1) + 1e-8)
    print(f"\ngradient check for w1:")
    print(f"  numerical:  {grad_num_w1:.6f}")
    print(f"  analytical: {grad_ana_w1:.6f}")
    print(f"  relative diff: {diff:.2e}")
    print(f"  looks good? {'yes' if diff < 1e-5 else 'NO - something is broken'}")

    return diff < 1e-5

# sample data
np.random.seed(42)
x = np.random.randn(100)
y_true = 2.5 * x + 1.3 + np.random.randn(100) * 0.3  # y = 2.5x + 1.3

# init weights
w1 = np.random.randn() * 0.5
w2 = np.random.randn() * 0.5
b = 0.0

lr = 0.01
epochs = 200

print("=== backprop from scratch ===")
print(f"target: y = 2.5x + 1.3\n")

# first do gradient check before training
print("gradient check (before training):")
gradient_check(x, y_true, w1, w2, b)

print("\n--- training ---")
for epoch in range(epochs):
    z1, a1, z2, a2 = forward_pass(x, w1, w2, b)
    loss = compute_loss(y_true, a2)
    dw1, dw2, db = backward_pass(x, y_true, z1, a1, z2, a2, w1, w2)

    w1 -= lr * dw1
    w2 -= lr * dw2
    b -= lr * db

    if epoch % 50 == 0:
        print(f"  epoch {epoch:3d} | loss: {loss:.4f} | w1: {w1:.4f} | w2: {w2:.4f} | b: {b:.4f}")

print(f"\nfinal: w1={w1:.4f} (target 2.5), w2={w2:.4f} (?), b={b:.4f} (target 1.3)")
print("note: w2 is for the hidden layer so it won't match a simple linear eq.")

# TODO: extend to multiple layers
# TODO: add visualization of the computation graph (maybe with graphviz?)
# TODO: try on XOR to see if it generalizes
