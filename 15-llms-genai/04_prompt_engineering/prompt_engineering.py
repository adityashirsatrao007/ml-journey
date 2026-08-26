"""
Prompt Engineering Strategies
demonstrating different prompting techniques with a mock LLM function
in real use, swap mock_completion with openai/anthropic API calls

TODO: add self-consistency prompting
TODO: add tree-of-thought prompting
TODO: add structured output prompting
"""


def mock_completion(prompt, temperature=0.7, max_tokens=500):
    """
    mock LLM — replace with actual API call
    this just returns the prompt structure so we can see the differences
    """
    print(f"\n{'='*60}")
    print(f"[LLM] prompt length: {len(prompt)} chars, temperature: {temperature}")
    print(f"{'='*60}")
    print(prompt)
    print(f"{'='*60}\n")
    return prompt  # in real use: return openai.ChatCompletion.create(...)


# --- Strategy 1: Zero-Shot ---
def zero_shot():
    """just ask the question directly, no examples"""
    prompt = """Classify the sentiment of this review as positive, negative, or neutral.

Review: "The food was amazing but the service was painfully slow."

Sentiment:"""

    print("--- ZERO-SHOT PROMPTING ---")
    return mock_completion(prompt)


# --- Strategy 2: Few-Shot ---
def few_shot():
    """provide examples to guide the model"""
    prompt = """Classify the sentiment of reviews as positive, negative, or neutral.

Review: "I loved this movie!" -> Positive
Review: "Terrible waste of time." -> Negative
Review: "It was okay, nothing special." -> Neutral

Review: "The food was amazing but the service was painfully slow." ->"""

    print("--- FEW-SHOT PROMPTING ---")
    return mock_completion(prompt)


# --- Strategy 3: Chain-of-Thought ---
def chain_of_thought():
    """ask the model to think step by step"""
    prompt = """Solve this step by step.

Question: A store has 3 apples. They buy 2 more boxes with 5 apples each. Then they sell 4 apples. How many apples do they have?

Let's think through this:
1. Start with 3 apples
2. Buy 2 boxes × 5 apples = 10 more apples
3. Total: 3 + 10 = 13 apples
4. Sell 4 apples: 13 - 4 = 9 apples

Answer: 9 apples

Now solve this:
A farmer has 12 chickens. Each chicken lays 2 eggs per day. He sells 15 eggs. How many eggs does he have left after one day?

Let's think through this step by step:"""

    print("--- CHAIN-OF-THOUGHT PROMPTING ---")
    return mock_completion(prompt)


# --- Strategy 4: Role Prompting ---
def role_prompting():
    """assign a role/expertise to the model"""
    prompt = """You are a senior cybersecurity analyst with 15 years of experience in threat intelligence and SOC operations.

A junior analyst reports: "We detected unusual outbound traffic to IP 192.168.1.100 on port 443 at 3 AM. The traffic volume was 50MB."

As the senior analyst, provide:
1. Initial assessment of this finding
2. Recommended investigation steps
3. Potential severity rating

Your response:"""

    print("--- ROLE PROMPTING ---")
    return mock_completion(prompt, temperature=0.3)


# --- Strategy 5: ReAct (Reasoning + Acting) ---
def react_prompting():
    """combine reasoning with tool use"""
    prompt = """Answer the question using the Thought/Action/Observation format.

Question: What is the population of the capital of France?

Thought: I need to find the capital of France first.
Action: search("capital of France")
Observation: Paris is the capital of France.

Thought: Now I need the population of Paris.
Action: search("population of Paris 2024")
Observation: Paris has approximately 2.1 million people in the city proper.

Thought: I have the answer.
Action: finish("Paris, the capital of France, has a population of approximately 2.1 million people.")

---

Question: What is the largest planet in our solar system and how many moons does it have?

Thought:"""

    print("--- ReAct PROMPTING ---")
    return mock_completion(prompt)


if __name__ == "__main__":
    print("PROMPT ENGINEERING STRATEGIES\n")
    print("each strategy has its use case:")
    print("- zero-shot: simple tasks, no examples needed")
    print("- few-shot: complex tasks, need to show the pattern")
    print("- chain-of-thought: math, logic, multi-step reasoning")
    print("- role prompting: domain-specific expertise")
    print("- ReAct: tasks requiring tool use or multi-step actions\n")

    zero_shot()
    few_shot()
    chain_of_thought()
    role_prompting()
    react_prompting()

    # TODO: compare outputs with different temperatures
    # TODO: add self-consistency (sample multiple CoT paths, majority vote)
    # TODO: add structured output (JSON mode)
