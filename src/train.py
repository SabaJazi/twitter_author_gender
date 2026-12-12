import sys
import argparse
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from src.models import build_bert_classifier

def main(data_path: Path, use_demojified: bool, epochs: int, batch_size: int, save_dir: Path, max_samples: int|None) -> None:
    df = pd.read_csv(data_path)
    if max_samples:
        df = df.head(max_samples)
    df["class"] = df["label"].apply(lambda x: 1 if x == "Female" else 0)
    text_col = "tweet_demojified" if (use_demojified and "tweet_demojified" in df.columns) else "tweet"

    # Exact stratified 75/25 split with random_state=42 from BERT.ipynb (4,678 test samples)
    X_train, X_test, y_train, y_test = train_test_split(
        df[text_col].astype(str),
        df["class"],
        stratify=df["class"],
        random_state=42,
    )

    model = build_bert_classifier()
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size)

    results = model.evaluate(X_test, y_test)
    print(f"\nTest Loss: {results[0]:.4f} | Accuracy: {results[1]:.4f} | Precision: {results[2]:.4f} | Recall: {results[3]:.4f}")

    y_pred_prob = model.predict(X_test).flatten()
    y_predicted = np.where(y_pred_prob > 0.5, 1, 0)

    print("\nClassification Report:")
    print(classification_report(y_test, y_predicted, target_names=["Male", "Female"]))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_predicted))

    save_dir.mkdir(parents=True, exist_ok=True)
    model.save(save_dir / "bert_gender_model.h5")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Train BERT Twitter Author Gender Classifier")
    parser.add_argument("--data", type=Path, default=base / "data" / "train_no_rt.csv")
    parser.add_argument("--demojify", action="store_true", help="Use emoji-decoded tweet column")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--save-dir", type=Path, default=base / "saved_models")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional row limit for quick CPU smoke tests")
    args = parser.parse_args()
    main(args.data, args.demojify, args.epochs, args.batch_size, args.save_dir, args.max_samples)