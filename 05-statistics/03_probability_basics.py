import numpy as np

# probability basics - the foundation of everything in ML
# P(A) = favorable outcomes / total outcomes

# --- basic probability ---
def simple_prob(favorable, total):
    return favorable / total

# rolling a die
print("=== basic probability ===")
prob_even = simple_prob(3, 6)  # {2, 4, 6}
print(f"P(even on die): {prob_even:.4f}")

prob_gt4 = simple_prob(2, 6)  # {5, 6}
print(f"P(>4 on die): {prob_gt4:.4f}")

# --- addition rule ---
# P(A or B) = P(A) + P(B) - P(A and B)
# the subtraction prevents double counting
print("\n=== addition rule ===")
p_a = 3/6  # even: {2,4,6}
p_b = 2/6  # >4: {5,6}
p_a_and_b = 1/6  # even AND >4: {6}
p_a_or_b = p_a + p_b - p_a_and_b
print(f"P(even or >4): {p_a_or_b:.4f}")
print(f"verify: {p_a + p_b - p_a_and_b:.4f}")

# mutually exclusive events: P(A and B) = 0
# then P(A or B) = P(A) + P(B)
print(f"\nmutually exclusive example:")
print(f"P(1 or 2 on die): {simple_prob(1,6) + simple_prob(1,6):.4f}")

# --- multiplication rule ---
# independent events: P(A and B) = P(A) * P(B)
print("\n=== multiplication rule ===")
p_heads = 0.5
p_two_heads = p_heads * p_heads  # independent!
print(f"P(two heads in two flips): {p_two_heads:.4f}")

# dependent events: P(A and B) = P(A) * P(B|A)
# without replacement changes things
print("\n--- dependent events (without replacement) ---")
# drawing 2 aces from a deck of 52 cards
p_first_ace = 4/52
p_second_ace_given_first = 3/51  # one less ace, one less card
p_both_aces = p_first_ace * p_second_ace_given_first
print(f"P(two aces in a row): {p_both_aces:.6f}")

# --- conditional probability ---
# P(A|B) = P(A and B) / P(B)
# "probability of A given that B happened"
print("\n=== conditional probability ===")
# weather example: P(rain | cloudy)
# if it's cloudy, what's the chance it rains?
p_rain = 0.3
p_cloudy = 0.5
p_rain_and_cloudy = 0.25  # observed frequency
p_rain_given_cloudy = p_rain_and_cloudy / p_cloudy
print(f"P(rain): {p_rain}")
print(f"P(cloudy): {p_cloudy}")
print(f"P(rain and cloudy): {p_rain_and_cloudy}")
print(f"P(rain | cloudy): {p_rain_given_cloudy:.4f}")

# bayes connection: P(rain|cloudy) != P(cloudy|rain)
p_cloudy_given_rain = p_rain_and_cloudy / p_rain
print(f"P(cloudy | rain): {p_cloudy_given_rain:.4f}")
print("see? P(A|B) != P(B|A) — this is why Bayes theorem matters")

# --- simulation verification ---
print("\n=== monte carlo simulation ===")
np.random.seed(42)
n_trials = 100000
die_rolls = np.random.randint(1, 7, n_trials)
prob_simulated = np.sum((die_rolls % 2 == 0)) / n_trials
print(f"P(even) simulated: {prob_simulated:.4f} vs analytical: {prob_even:.4f}")

# TODO: implement conditional probability with Bayes
# TODO: add inclusion-exclusion for 3+ events
