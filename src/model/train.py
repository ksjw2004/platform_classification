"""
Training module for Military Platform Classification Model.
Fine-tunes XLM-RoBERTa-base for sequence classification.
"""

import os
import json

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from src.data.training_data import CATEGORIES, NUM_LABELS, get_training_data

# Model configuration
MODEL_NAME = "xlm-roberta-base"
SAVED_MODEL_DIR = "./saved_model"
MAX_LENGTH = 64  # Military designations are short


def prepare_dataset(test_size: float = 0.15, random_state: int = 42):
    """
    Prepare and split the training dataset.

    Args:
        test_size: Fraction of data for validation.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (train_dataset, val_dataset) as HuggingFace Datasets.
    """
    data = get_training_data()
    texts = [item[0] for item in data]
    labels = [item[1] for item in data]

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=test_size, random_state=random_state, stratify=labels
    )

    train_dataset = Dataset.from_dict({"text": train_texts, "label": train_labels})
    val_dataset = Dataset.from_dict({"text": val_texts, "label": val_labels})

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    return train_dataset, val_dataset


def tokenize_dataset(dataset: Dataset, tokenizer) -> Dataset:
    """Tokenize a dataset using the given tokenizer."""

    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
        )

    return dataset.map(tokenize_fn, batched=True)


def compute_metrics(eval_pred):
    """Compute accuracy and F1 score for evaluation."""
    predictions, labels = eval_pred
    preds = np.argmax(predictions, axis=-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")
    return {"accuracy": acc, "f1": f1}


def train(
    epochs: int = 35,
    batch_size: int = 32,
    learning_rate: float = 3e-5,
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.1,
    early_stopping_patience: int = 7,
):
    """
    Fine-tune XLM-RoBERTa-base for military platform classification.

    Args:
        epochs: Number of training epochs.
        batch_size: Training and evaluation batch size.
        learning_rate: Peak learning rate.
        warmup_ratio: Warmup ratio for the learning rate scheduler.
        weight_decay: Weight decay for AdamW optimizer.
        early_stopping_patience: Number of evaluation steps with no
            improvement before stopping.
    """
    print("=" * 60)
    print("Military Platform Classification — Model Training")
    print("=" * 60)

    # 1. Prepare dataset
    print("\n[1/5] Preparing dataset...")
    train_dataset, val_dataset = prepare_dataset()

    # 2. Load tokenizer
    print(f"\n[2/5] Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # 3. Tokenize datasets
    print("\n[3/5] Tokenizing datasets...")
    train_tokenized = tokenize_dataset(train_dataset, tokenizer)
    val_tokenized = tokenize_dataset(val_dataset, tokenizer)

    # 4. Load model
    print(f"\n[4/5] Loading model: {MODEL_NAME} (num_labels={NUM_LABELS})")

    # Create id2label and label2id mappings
    id2label = {str(k): v for k, v in CATEGORIES.items()}
    label2id = {v: k for k, v in CATEGORIES.items()}

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=id2label,
        label2id=label2id,
    )

    # 5. Setup training
    print(f"\n[5/5] Starting training ({epochs} epochs)...")

    training_args = TrainingArguments(
        output_dir=SAVED_MODEL_DIR,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=val_tokenized,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)],
    )

    # Train
    train_result = trainer.train()

    # Print training results
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"  Training loss: {train_result.training_loss:.4f}")

    # Evaluate on validation set
    eval_results = trainer.evaluate()
    print(f"  Validation accuracy: {eval_results['eval_accuracy']:.4f}")
    print(f"  Validation F1 (macro): {eval_results['eval_f1']:.4f}")

    # Detailed classification report
    predictions = trainer.predict(val_tokenized)
    preds = np.argmax(predictions.predictions, axis=-1)
    labels = predictions.label_ids

    print("\n" + "=" * 60)
    print("Classification Report")
    print("=" * 60)
    target_names = [CATEGORIES[i] for i in range(NUM_LABELS)]
    report = classification_report(labels, preds, target_names=target_names)
    print(report)

    # 6. Save model and tokenizer for offline use
    print(f"\n Saving model to {SAVED_MODEL_DIR}/ ...")
    trainer.save_model(SAVED_MODEL_DIR)
    tokenizer.save_pretrained(SAVED_MODEL_DIR)

    # Save category mapping
    category_map_path = os.path.join(SAVED_MODEL_DIR, "categories.json")
    with open(category_map_path, "w", encoding="utf-8") as f:
        json.dump(CATEGORIES, f, ensure_ascii=False, indent=2)

    print(f"  Model saved to: {os.path.abspath(SAVED_MODEL_DIR)}")
    print("  Files saved:")
    for fname in os.listdir(SAVED_MODEL_DIR):
        fpath = os.path.join(SAVED_MODEL_DIR, fname)
        if os.path.isfile(fpath):
            size_mb = os.path.getsize(fpath) / (1024 * 1024)
            print(f"    - {fname} ({size_mb:.1f} MB)")

    print("\n[OK] Model is ready for offline inference!")
    print(f"   Use: python main.py predict \"<platform_name>\"")

    return eval_results


if __name__ == "__main__":
    train()
