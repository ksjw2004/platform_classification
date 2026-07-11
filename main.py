"""
Military Platform Classification — CLI Entry Point

Usage:
    python main.py train                  Train the model
    python main.py predict "MQ-9B"        Classify a single platform
    python main.py predict "殲-20"         Classify (Chinese input)
    python main.py interactive            Interactive classification mode
    python main.py evaluate               Evaluate model on validation set
    python main.py stats                  Show training data statistics
"""

import sys

from src.data.training_data import CATEGORIES, get_dataset_stats, get_training_data


def cmd_train():
    """Train the model."""
    from src.model.train import train
    train()


def cmd_predict(name: str):
    """Classify a single platform name."""
    from src.model.predict import PlatformClassifier, format_result

    classifier = PlatformClassifier()
    result = classifier.classify(name)
    print()
    print(format_result(result))


def cmd_interactive():
    """Start interactive classification mode."""
    from src.model.predict import interactive_mode
    interactive_mode()


def cmd_evaluate():
    """Evaluate the trained model on validation set."""
    import numpy as np
    from sklearn.metrics import classification_report, confusion_matrix
    from datasets import Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer
    from sklearn.model_selection import train_test_split

    from src.model.train import SAVED_MODEL_DIR, MAX_LENGTH

    print("Loading saved model for evaluation...")
    tokenizer = AutoTokenizer.from_pretrained(SAVED_MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(SAVED_MODEL_DIR)

    # Recreate validation set (same split as training)
    data = get_training_data()
    texts = [item[0] for item in data]
    labels = [item[1] for item in data]
    _, val_texts, _, val_labels = train_test_split(
        texts, labels, test_size=0.15, random_state=42, stratify=labels
    )

    val_dataset = Dataset.from_dict({"text": val_texts, "label": val_labels})

    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
        )

    val_tokenized = val_dataset.map(tokenize_fn, batched=True)

    trainer = Trainer(model=model)
    predictions = trainer.predict(val_tokenized)
    preds = np.argmax(predictions.predictions, axis=-1)

    # Classification report
    target_names = [CATEGORIES[i] for i in range(len(CATEGORIES))]
    print("\n" + "=" * 60)
    print("Classification Report")
    print("=" * 60)
    print(classification_report(val_labels, preds, target_names=target_names))

    # Accuracy
    accuracy = np.mean(np.array(preds) == np.array(val_labels))
    print(f"Overall Accuracy: {accuracy:.4f}")

    # Confusion matrix (summary)
    cm = confusion_matrix(val_labels, preds)
    print(f"\nConfusion Matrix shape: {cm.shape}")
    misclassified = []
    for i in range(len(cm)):
        for j in range(len(cm)):
            if i != j and cm[i][j] > 0:
                misclassified.append(
                    (CATEGORIES[i], CATEGORIES[j], cm[i][j])
                )
    if misclassified:
        misclassified.sort(key=lambda x: x[2], reverse=True)
        print("\nTop misclassifications:")
        for true_cat, pred_cat, count in misclassified[:10]:
            print(f"  {true_cat} → {pred_cat}: {count}")
    else:
        print("\n[OK] No misclassifications on validation set!")


def cmd_stats():
    """Show training data statistics."""
    stats = get_dataset_stats()
    total = stats.pop("__total__")
    print(f"\nTraining Data Statistics")
    print("=" * 50)
    print(f"Total samples: {total}")
    print(f"Number of categories: {len(CATEGORIES)}")
    print("-" * 50)
    for category, count in sorted(stats.items(), key=lambda x: x[1], reverse=True):
        bar = "█" * (count // 5)
        print(f"  {category:30s} {count:4d} {bar}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)

    command = sys.argv[1].lower()

    if command == "train":
        cmd_train()
    elif command == "predict":
        if len(sys.argv) < 3:
            print("Usage: python main.py predict \"<platform_name>\"")
            print("Example: python main.py predict \"MQ-9B\"")
            sys.exit(1)
        name = " ".join(sys.argv[2:])
        cmd_predict(name)
    elif command == "interactive":
        cmd_interactive()
    elif command == "evaluate":
        cmd_evaluate()
    elif command == "stats":
        cmd_stats()
    else:
        print(f"Unknown command: {command}")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
