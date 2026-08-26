# confusion matrix — the foundation of classification metrics
# nothing fancy, just counting TP/FP/FN/TN

def confusion_matrix_manual(y_true, y_pred):
    """
    builds a 2x2 confusion matrix from scratch.
    assumes binary classification (0 = negative, 1 = positive)
    """
    tp = fp = fn = tn = 0

    for actual, predicted in zip(y_true, y_pred):
        if actual == 1 and predicted == 1:
            tp += 1
        elif actual == 0 and predicted == 1:
            fp += 1
        elif actual == 1 and predicted == 0:
            fn += 1
        elif actual == 0 and predicted == 0:
            tn += 1

    # print(f"TP={tp}, FP={fp}, FN={fn}, TN={tn}")  # debug
    return tp, fp, fn, tn


def pretty_print(tp, fp, fn, tn):
    """prints it in the classic matrix format"""
    print(f"                  Predicted")
    print(f"                  Neg     Pos")
    print(f"  Actual Neg  |  {tn:4d}  |  {fp:4d}  |")
    print(f"  Actual Pos  |  {fn:4d}  |  {tp:4d}  |")


# --- test with sample data ---
# pretend this is a spam classifier
y_true = [1, 0, 1, 1, 0, 1, 0, 0, 1, 0]
y_pred = [1, 0, 1, 0, 0, 1, 1, 0, 1, 0]

print("=== manual confusion matrix ===")
tp, fp, fn, tn = confusion_matrix_manual(y_true, y_pred)
pretty_print(tp, fp, fn, tn)

print(f"\nTotal samples: {len(y_true)}")
print(f"Correct: {tp + tn}  Wrong: {fp + fn}")
print(f"Accuracy: {(tp + tn) / len(y_true):.2%}")

# --- now compare with sklearn ---
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use('Agg')  # no display server needed
import matplotlib.pyplot as plt

print("\n=== sklearn confusion matrix ===")
cm = confusion_matrix(y_true, y_pred)
print(cm)

# TODO: add multiclass support — the manual function only does binary rn
# TODO: maybe add a version that works with labels like "spam"/"not spam"

# optional: plot it
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Spam", "Spam"])
disp.plot(cmap="Blues")
plt.title("Spam Classifier Confusion Matrix")
plt.savefig("confusion_matrix.png", dpi=100)
print("\nPlot saved to confusion_matrix.png")
