import numpy as np

# Bayes theorem: P(A|B) = P(B|A) * P(A) / P(B)
# updates prior belief P(A) given new evidence B
# foundation of naive bayes classifier, spam filters, medical diagnosis

def bayes_theorem(prior, likelihood, evidence):
    """
    prior: P(A) - what you believed before evidence
    likelihood: P(B|A) - how likely is evidence given A
    evidence: P(B) - overall probability of evidence
    returns: posterior P(A|B) - updated belief
    """
    return (likelihood * prior) / evidence

# --- classic medical test example ---
print("=== medical test example ===")
# 1% of population has a disease
# test is 99% accurate (sensitivity) - correctly identifies 99% of sick people
# test has 5% false positive rate - 5% of healthy people test positive

disease_prev = 0.01          # P(disease) = 1%
test_sensitivity = 0.99      # P(positive|disease) = 99%
false_positive_rate = 0.05   # P(positive|no disease) = 5%

# what we want: P(disease|positive)
# if you test positive, what's the actual chance you have the disease?

# using bayes directly
# P(disease|positive) = P(positive|disease) * P(disease) / P(positive)
p_positive = (test_sensitivity * disease_prev + 
              false_positive_rate * (1 - disease_prev))

posterior = bayes_theorem(disease_prev, test_sensitivity, p_positive)
print(f"prior P(disease): {disease_prev}")
print(f"P(positive|disease): {test_sensitivity}")
print(f"P(positive|no disease): {false_positive_rate}")
print(f"P(positive) overall: {p_positive:.4f}")
print(f"posterior P(disease|positive): {posterior:.4f}")
print(f"so even with a positive test, only {posterior*100:.1f}% chance of disease!")

# the base rate fallacy - people ignore how rare the disease is
print(f"\n--- base rate fallacy ---")
print(f"intuition says: 99% accurate test, so ~99% chance")
print(f"reality: {posterior*100:.1f}% — because the disease is rare (1%)")
print(f"most positives are false positives from the large healthy population")

# what if disease is more common?
for prev in [0.01, 0.05, 0.10, 0.50]:
    p_pos = test_sensitivity * prev + false_positive_rate * (1 - prev)
    post = bayes_theorem(prev, test_sensitivity, p_pos)
    print(f"  prior={prev:.2f} -> posterior={post:.4f} ({post*100:.1f}%)")

# --- spam filter example ---
print("\n=== spam filter example ===")
p_spam = 0.3  # 30% of emails are spam
p_free_given_spam = 0.8     # P("free" appears | spam)
p_free_given_ham = 0.1      # P("free" appears | not spam)

# P(spam | "free" appears)
p_free = p_free_given_spam * p_spam + p_free_given_ham * (1 - p_spam)
p_spam_given_free = bayes_theorem(p_spam, p_free_given_spam, p_free)
print(f"P(spam): {p_spam}")
print(f"P('free'|spam): {p_free_given_spam}")
print(f"P('free'|ham): {p_free_given_ham}")
print(f"P(spam | 'free'): {p_spam_given_free:.4f}")

# --- simulation to verify ---
print("\n=== simulation ===")
np.random.seed(42)
n = 1000000
disease_status = np.random.random(n) < disease_prev
test_results = np.where(
    disease_status,
    np.random.random(n) < test_sensitivity,  # sick people
    np.random.random(n) < false_positive_rate  # healthy people
)

tested_positive = test_results.sum()
true_positive = (disease_status & test_results).sum()
print(f"simulated P(disease|positive): {true_positive/tested_positive:.4f}")
print(f"analytical P(disease|positive): {posterior:.4f}")

# TODO: extend to multiple independent pieces of evidence
# TODO: implement MAP (maximum a posteriori) estimation
