# LLMs and Generative AI

LLMs and generative AI. the transformer from scratch was the hardest thing I've built — attention mechanism took days to understand. the RAG one connects to my rag-knowledge-assistant project.

## structure

```
15-llms-genai/
├── 01_transformer_from_scratch/   # transformer block from scratch (PyTorch)
├── 02_mini_gpt/                   # character-level GPT
├── 03_rag_from_scratch/           # FAISS + sentence-transformers RAG
├── 04_prompt_engineering/         # prompting strategies
└── 05_lora_finetuning/            # LoRA from scratch
```

## what i learned

- **transformers**: self-attention is elegant but hard to grok at first. the scaling factor matters.
- **GPT**: next-token prediction is deceptively simple. the causal mask is everything.
- **RAG**: retrieval quality determines answer quality. embedding model choice matters a lot.
- **LoRA**: low-rank decomposition is a beautiful application of linear algebra to ML.

## connections to my projects

- [rag-knowledge-assistant](https://github.com/adityashirsatrao007/rag-knowledge-assistant) — extends 03_rag with BM25, Chroma, FastAPI
- [SentinelX](https://github.com/adityashirsatrao007/SentinelX) — uses LLMs for threat analysis
- [BERT Multilingual Sentiment](https://github.com/adityashirsatrao007) — transformer fine-tuning
