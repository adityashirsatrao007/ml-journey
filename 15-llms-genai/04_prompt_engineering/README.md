# 04 - Prompt Engineering

demonstrating different prompting strategies with a mock LLM function. swap `mock_completion` with real API calls.

## strategies covered

| Strategy | Use Case | Example |
|----------|----------|---------|
| **Zero-Shot** | Simple classification, Q&A | Just ask the question |
| **Few-Shot** | Complex patterns, formatting | Show examples first |
| **Chain-of-Thought** | Math, logic, reasoning | "Let's think step by step" |
| **Role Prompting** | Domain expertise | "You are a senior analyst..." |
| **ReAct** | Tool use, multi-step | Thought → Action → Observation |

## usage

```bash
python prompt_engineering.py
```

## how to use with real APIs

replace `mock_completion` with:

```python
import openai

def real_completion(prompt, temperature=0.7):
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return response.choices[0].message.content
```

## TODOs

- [ ] self-consistency prompting (sample multiple paths, majority vote)
- [ ] tree-of-thought prompting
- [ ] structured output / JSON mode
- [ ] automatic prompt optimization (DSPy-style)
