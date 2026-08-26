# precision, recall, and F1 — the real story behind accuracy
# accuracy alone is basically useless for imbalanced datasets

def precision_manual(tp, fp):
    if tp + fp == 0:
        return 0.0
    return tp / (tp + fp)

def recall_manual(tp, fn):
    if tp + fn == 0:
        return 0.0
    return tp / (tp + fn)

def f1_manual(prec, rec):
    if prec + rec == 0:
        return 0.0
    return 2 * (prec * rec) / (prec + rec)

# --- scenario: fraud detection (heavily imbalanced) ---
# 1000 transactions, only 10 are actually fraudulent
# Model A: high recall, low precision (flags too much)
# Model B: high precision, low recall (misses fraud)

print("=== Model A: the paranoid fraud detector ===")
tp_a, fp_a, fn_a, tn_a = 10, 30, 0, 960
prec_a = precision_manual(tp_a, fp_a)
rec_a = recall_manual(tp_a, fn_a)
f1_a = f1_manual(prec_a, rec_a)
print(f"Precision: {prec_a:.3f}  (when it says fraud, it's right {prec_a:.0%} of the time)")
print(f"Recall:    {rec_a:.3f}  (catches {rec_a:.0%} of all fraud)")
print(f"F1 Score:  {f1_a:.3f}")

print("\n=== Model B: the careful fraud detector ===")
tp_b, fp_b, fn_b, tn_b = 5, 0, 5, 990
prec_b = precision_manual(tp_b, fp_b)
rec_b = recall_manual(tp_b, fn_b)
f1_b = f1_manual(prec_b, rec_b)
print(f"Precision: {prec_b:.3f}  (when it says fraud, it's right {prec_b:.0%} of the time)")
print(f"Recall:    {rec_b:.3f}  (catches {rec_b:.0%} of all fraud)")
print(f"F1 Score:  {f1_b:.3f}")

print("\n--- which one is better? ---")
print("depends on the cost of false positives vs false negatives!")
print("missed fraud (FN) = money lost. false alarm (FP) = customer annoyed.")
print("usually in fraud detection, recall matters more. model A wins.")

# --- sklearn comparison ---
from sklearn.metrics import precision_score, recall_score, f1_score

y_true_a = [1]*10 + [0]*990              # 10 actual fraud, 990 legit
y_pred_a = [1]*10 + [1]*30 + [0]*960    # flags 40 as fraud, 10 correct (30 FP)

y_true_b = [1]*10 + [0]*990             # same 10 actual fraud
y_pred_b = [1]*5 + [0]*5 + [0]*990      # only flags 5, all correct, misses 5

print("\n=== sklearn verification ===")
print(f"Model A — precision: {precision_score(y_true_a, y_pred_a):.3f}, recall: {recall_score(y_true_a, y_pred_a):.3f}")
print(f"Model B — precision: {precision_score(y_true_b, y_pred_b):.3f}, recall: {recall_score(y_true_b, y_pred_b):.3f}")

# TODO: add F-beta score for when you want to weight precision or recall differently
# TODO: add macro/weighted averages for multiclass
