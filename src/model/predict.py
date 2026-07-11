"""
Inference module for Military Platform Classification Model.
Loads a locally saved model for fully offline prediction.
"""

import json
import os
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SAVED_MODEL_DIR = "./saved_model"
MAX_LENGTH = 64


class PlatformClassifier:
    """
    Military platform classifier that runs entirely offline.
    Loads a fine-tuned XLM-RoBERTa model from a local directory.
    """

    def __init__(self, model_dir: str = SAVED_MODEL_DIR):
        """
        Initialize the classifier by loading model and tokenizer from disk.

        Args:
            model_dir: Path to the directory containing the saved model.
        """
        if not os.path.exists(model_dir):
            print(f"[ERROR] Model directory not found: {model_dir}")
            print("   Please run 'python main.py train' first.")
            sys.exit(1)

        print(f"Loading model from {model_dir}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()

        # Load category mapping
        categories_path = os.path.join(model_dir, "categories.json")
        if os.path.exists(categories_path):
            with open(categories_path, "r", encoding="utf-8") as f:
                # JSON keys are strings, convert to int
                self.categories = {int(k): v for k, v in json.load(f).items()}
        else:
            # Fallback to model config
            self.categories = {
                int(k): v for k, v in self.model.config.id2label.items()
            }

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"[OK] Model loaded (device: {self.device})")

    def classify(self, text: str, top_k: int = 3) -> dict:
        """
        Classify a military platform name/designation.

        Args:
            text: Platform name or model number (e.g., "殲-20", "F-35", "MQ-9B")
            top_k: Number of top predictions to return.

        Returns:
            Dictionary with:
                - "input": the input text
                - "prediction": top-1 predicted category name
                - "confidence": top-1 confidence score
                - "top_k": list of top-k predictions with scores
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0]

        # Get top-k predictions
        top_k_values, top_k_indices = torch.topk(probs, min(top_k, len(probs)))
        top_k_results = []
        for score, idx in zip(top_k_values.tolist(), top_k_indices.tolist()):
            top_k_results.append({
                "category": self.categories[idx],
                "confidence": round(score * 100, 2),
            })

        return {
            "input": text,
            "prediction": top_k_results[0]["category"],
            "confidence": top_k_results[0]["confidence"],
            "top_k": top_k_results,
        }

    def batch_classify(self, texts: list[str], top_k: int = 3) -> list[dict]:
        """
        Classify multiple platform names at once.

        Args:
            texts: List of platform names.
            top_k: Number of top predictions per input.

        Returns:
            List of classification results.
        """
        return [self.classify(text, top_k) for text in texts]


def format_result(result: dict) -> str:
    """Format a classification result for display."""
    lines = []
    lines.append(f"  Input:      {result['input']}")
    lines.append(f"  Prediction: {result['prediction']}")
    lines.append(f"  Confidence: {result['confidence']:.1f}%")
    if len(result["top_k"]) > 1:
        lines.append("  Top candidates:")
        for i, pred in enumerate(result["top_k"], 1):
            marker = "->" if i == 1 else " "
            lines.append(
                f"    {marker} {i}. {pred['category']} ({pred['confidence']:.1f}%)"
            )
    return "\n".join(lines)


def interactive_mode(model_dir: str = SAVED_MODEL_DIR):
    """Run an interactive classification session."""
    classifier = PlatformClassifier(model_dir)

    print("\n" + "=" * 60)
    print("  Military Platform Classifier — Interactive Mode")
    print("=" * 60)
    print("  Enter a platform name or model number to classify.")
    print("  Type 'quit' or 'exit' to stop.")
    print("  Type 'batch' to enter batch mode.")
    print("=" * 60)

    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break

        if user_input.lower() == "batch":
            print("Enter multiple names (one per line). Empty line to classify:")
            batch_texts = []
            while True:
                line = input("  + ").strip()
                if not line:
                    break
                batch_texts.append(line)
            if batch_texts:
                results = classifier.batch_classify(batch_texts)
                print("\n" + "-" * 50)
                for r in results:
                    print(format_result(r))
                    print("-" * 50)
            continue

        result = classifier.classify(user_input)
        print("\n" + "-" * 50)
        print(format_result(result))
        print("-" * 50)


if __name__ == "__main__":
    interactive_mode()
