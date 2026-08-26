"""
text_classification_bert.py — fine-tuning a tiny BERT model for text classification
uses HuggingFace transformers

NOTE: using prajjwal1/bert-tiny because it runs on CPU in ~2 minutes.
the full bert-base-uncased needs a GPU (110M params vs 4.4M).

this is basically what we do in SentinelX but with phishing/scam data.
"""

import torch
import numpy as np
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from datasets import Dataset

# --- toy dataset ---

TRAIN_DATA = [
    # positive
    ("i love this product it is amazing", 1),
    ("great quality and fast shipping highly recommend", 1),
    ("this is the best purchase i have ever made", 1),
    ("excellent service and wonderful experience", 1),
    ("fantastic product works perfectly every time", 1),
    ("so happy with this purchase totally worth it", 1),
    ("outstanding quality and great value for money", 1),
    ("love it will definitely buy again from this seller", 1),
    # negative
    ("this is terrible worst product ever do not buy", 0),
    ("complete waste of money very disappointed with quality", 0),
    ("the product broke after one day of use horrible", 0),
    ("awful experience never ordering from here again", 0),
    ("do not waste your time on this garbage product", 0),
    ("refund please this is not what i paid for at all", 0),
    ("terrible customer service and product arrived damaged", 0),
    ("the worst purchase i have ever made total scam", 0),
]

TEST_SENTENCES = [
    "this product is really good and works well",
    "terrible quality do not buy this at all",
    "i am very happy with my purchase",
    "worst experience ever complete waste of money",
]


def prepare_dataset(tokenizer, texts, labels, max_length=64):
    """tokenize texts and create HuggingFace dataset"""
    encodings = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors=None,  # returns lists, not tensors
    )
    dataset = Dataset.from_dict({
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
        "labels": labels,
    })
    return dataset


def main():
    model_name = "prajjwal1/bert-tiny"
    print(f"loading {model_name}...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  model params: {total_params:,}")
    print(f"  vocab size: {tokenizer.vocab_size}")

    # prepare data
    texts = [t for t, _ in TRAIN_DATA]
    labels = [l for _, l in TRAIN_DATA]

    print(f"\n  training samples: {len(texts)}")
    print(f"  positive: {sum(labels)}, negative: {len(labels) - sum(labels)}")

    train_dataset = prepare_dataset(tokenizer, texts, labels)
    test_dataset = prepare_dataset(tokenizer, TEST_SENTENCES, [0] * len(TEST_SENTENCES))

    print(f"  train dataset columns: {train_dataset.column_names}")

    # training config
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=10,
        per_device_train_batch_size=4,
        learning_rate=5e-5,
        weight_decay=0.01,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )

    # train
    print("\n=== training ===")
    trainer.train()
    print("  training complete!")

    # predict on test sentences
    print("\n=== predictions ===")
    model.eval()
    for sent in TEST_SENTENCES:
        inputs = tokenizer(sent, return_tensors="pt", truncation=True, padding="max_length", max_length=64)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            pred = torch.argmax(probs, dim=-1).item()
            confidence = probs[0][pred].item()

        label = "positive" if pred == 1 else "negative"
        print(f"  '{sent}' -> {label} (conf: {confidence:.4f})")

    # TODO: add proper evaluation metrics (precision, recall, f1)
    # TODO: save and load model: model.save_pretrained("./my_model")
    # TODO: add a validation set and early stopping
    print("\n  done. model saved to ./results/ (last checkpoint)")


if __name__ == "__main__":
    main()
