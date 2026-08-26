# ROC curve and AUC — the threshold-independent way to evaluate classifiers
# instead of picking one threshold, we look at ALL thresholds

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def roc_curve_manual(y_true, y_scores):
    """compute ROC curve by varying the threshold from high to low."""
    thresholds = np.sort(np.unique(y_scores))[::-1]
    tpr_list, fpr_list = [], []

    for threshold in thresholds:
        y_pred = (y_scores >= threshold).astype(int)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        tn = np.sum((y_pred == 0) & (y_true == 0))
        tpr_list.append(tp / (tp + fn) if (tp + fn) > 0 else 0)
        fpr_list.append(fp / (fp + tn) if (fp + tn) > 0 else 0)

    return np.array([0.0]+fpr_list+[1.0]), np.array([0.0]+tpr_list+[1.0])

def auc_manual(fpr, tpr):
    """area under ROC curve using the trapezoidal rule."""
    area = 0.0
    for i in range(1, len(fpr)):
        dx = fpr[i] - fpr[i-1]
        area += dx * (tpr[i] + tpr[i-1]) / 2
    return area

# --- create sample data ---
np.random.seed(42)
y_true = np.array([0]*50 + [1]*50)

# good model: positives get higher scores
scores_good = np.concatenate([np.random.beta(2, 5, 50), np.random.beta(5, 2, 50)])
# bad model: basically random
scores_bad = np.random.uniform(0, 1, 100)

fpr_g, tpr_g = roc_curve_manual(y_true, scores_good)
fpr_b, tpr_b = roc_curve_manual(y_true, scores_bad)
auc_g, auc_b = auc_manual(fpr_g, tpr_g), auc_manual(fpr_b, tpr_b)

print("=== ROC Analysis ===")
print(f"Good model AUC: {auc_g:.3f} (closer to 1.0 = better)")
print(f"Bad model AUC:  {auc_b:.3f} (0.5 = random guessing)")

# plot
plt.figure(figsize=(8, 6))
plt.plot(fpr_g, tpr_g, 'b-', lw=2, label=f'Good Model (AUC = {auc_g:.3f})')
plt.plot(fpr_b, tpr_b, 'r--', lw=2, label=f'Bad Model (AUC = {auc_b:.3f})')
plt.plot([0,1], [0,1], 'k:', lw=1, label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate (Recall)')
plt.title('ROC Curve Comparison')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=100)
print("Plot saved to roc_curve.png")

# sklearn comparison
from sklearn.metrics import roc_curve, roc_auc_score
_, tpr_skl, _ = roc_curve(y_true, scores_good)
print(f"\nsklearn AUC: {roc_auc_score(y_true, scores_good):.3f}")
print(f"Our AUC:     {auc_g:.3f}")

# TODO: add precision-recall curve for imbalanced datasets (ROC can be misleading)
# TODO: show how to pick an optimal threshold (e.g. Youden's J statistic)
