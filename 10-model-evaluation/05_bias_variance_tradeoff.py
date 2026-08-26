# bias-variance tradeoff — THE core concept in ML
# why a 10th degree polynomial isn't necessarily better than a line

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# --- generate noisy data from a simple quadratic ---
np.random.seed(42)
n = 30
X_raw = np.sort(np.random.uniform(0, 1, n))
y_true_func = 3 * X_raw**2 - 2 * X_raw + 1  # true underlying function
noise = np.random.normal(0, 0.3, n)
y = y_true_func + noise

X = X_raw.reshape(-1, 1)

def fit_and_evaluate(degree):
    """fit a polynomial of given degree and return train error + model"""
    poly = PolynomialFeatures(degree)
    X_poly = poly.fit_transform(X)

    model = LinearRegression()
    model.fit(X_poly, y)

    y_pred = model.predict(X_poly)
    train_mse = mean_squared_error(y, y_pred)

    # also predict on a fine grid for plotting
    X_grid = np.linspace(0, 1, 200).reshape(-1, 1)
    y_grid = model.predict(poly.transform(X_grid))

    return train_mse, y_grid, model

# --- fit models of different complexity ---
degrees = [1, 3, 15]
titles = ["Underfitting (degree=1)", "Good fit (degree=3)", "Overfitting (degree=15)"]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

print("=== Bias-Variance Tradeoff Demo ===")
print(f"True function: y = 3x² - 2x + 1 (+ noise)\n")

for ax, degree, title in zip(axes, degrees, titles):
    train_mse, y_grid, model = fit_and_evaluate(degree)

    ax.scatter(X_raw, y, c='red', s=30, zorder=5, label='Training data')
    ax.plot(np.linspace(0, 1, 200), 3*np.linspace(0, 1, 200)**2 - 2*np.linspace(0, 1, 200) + 1,
            'g--', linewidth=1.5, label='True function')
    ax.plot(np.linspace(0, 1, 200), y_grid, 'b-', linewidth=2, label=f'Model (deg={degree})')
    ax.set_title(f"{title}\nTrain MSE: {train_mse:.4f}", fontsize=11)
    ax.set_ylim(-0.5, 3)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    bias = np.mean((y_grid.mean() - (3*np.linspace(0,1,200)**2 - 2*np.linspace(0,1,200) + 1))**2)
    print(f"Degree {degree:2d} — Train MSE: {train_mse:.4f}")

plt.tight_layout()
plt.savefig("bias_variance.png", dpi=100)
print("\nPlot saved to bias_variance.png")

# --- show the concept more explicitly ---
print("\n=== What's happening? ===")
print("Degree 1 (underfitting):")
print("  - HIGH BIAS: model is too simple, can't capture the curve")
print("  - LOW VARIANCE: it'll look similar on different datasets")
print()
print("Degree 3 (good fit):")
print("  - BALANCED: captures the pattern without memorizing noise")
print("  - This is what we want!")
print()
print("Degree 15 (overfitting):")
print("  - LOW BIAS: fits training data almost perfectly")
print("  - HIGH VARIANCE: will go crazy on new data")
print("  - The model is fitting the noise, not the signal")

# TODO: add a simulation that trains multiple models on different random subsets
#       and shows variance by plotting them all
# TODO: add learning curves (train/val error vs dataset size)
