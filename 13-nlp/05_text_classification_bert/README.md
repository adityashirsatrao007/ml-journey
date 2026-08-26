# 05 — BERT Text Classification

fine-tuning a small BERT model using HuggingFace transformers for text classification. connects to my SentinelX project where we classify phishing/scam messages.

## What's covered

- Loading pretrained BERT with HuggingFace
- Tokenization with BERT's tokenizer
- Adding a classification head
- Fine-tuning on a small dataset
- Making predictions

## Dependencies

```bash
pip install transformers torch datasets
```

## Notes

this uses `prajjwal1/bert-tiny` (the smallest BERT variant) so it runs on CPU in minutes. the full `bert-base-uncased` would need a GPU.

fine-tuning pretrained transformers is surprisingly easy with HuggingFace. the hard part is getting your data in the right format and knowing when to stop training (overfitting is real).

connects to SentinelX — we use a similar pipeline but trained on phishing/scam email data instead of these toy examples.
