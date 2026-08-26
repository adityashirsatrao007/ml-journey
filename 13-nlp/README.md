# 13 — NLP

NLP is where I spend most of my time. started with text preprocessing basics, then built TF-IDF and Word2Vec from scratch. the BERT fine-tuning one connects to my SentinelX project.

## What's inside

| # | Topic | What it does |
|---|-------|-------------|
| 01 | Text Preprocessing | tokenization, stopwords, stemming/lemmatization, TF-IDF basics |
| 02 | TF-IDF from Scratch | numpy-only implementation vs sklearn comparison |
| 03 | Word2Vec from Scratch | skip-gram with negative sampling, trains on a tiny corpus |
| 04 | Sentiment LSTM | PyTorch LSTM for binary sentiment, inline sample dataset |
| 05 | BERT Text Classification | HuggingFace fine-tuning, simple text classifier |

## Why this order

preprocessing → TF-IDF → embeddings → deep learning → transformers. each one builds on the last. skipping steps just means debugging later.
