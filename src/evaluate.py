import argparse
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import json
import os

from models import RNNClassifier, LSTMClassifier, BiLSTMClassifier


MODEL_MAP = {
    "rnn": RNNClassifier,
    "lstm": LSTMClassifier,
    "bilstm": BiLSTMClassifier,
}


def load_data(pt_path):
    pkg = torch.load(pt_path)
    return pkg["inputs"], pkg["labels"], pkg["seq_len"]


def evaluate(model, X, y, device):
    model.eval()
    with torch.no_grad():
        logits = model(X.to(device)).view(-1)
        preds = (logits >= 0.5).long().cpu()

    y = y.cpu()
    acc = accuracy_score(y, preds)
    f1 = f1_score(y, preds)
    cm = confusion_matrix(y, preds)

    return acc, f1, cm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["rnn", "lstm", "bilstm"])
    parser.add_argument("--seq_len", required=True, type=int)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--activation", default="sigmoid")
    parser.add_argument("--hidden_size", default=64, type=int)
    parser.add_argument("--dropout", default=0.5, type=float)
    parser.add_argument("--data_dir", default="data/processed")
    args = parser.parse_args()

    # Loading the vocab for size
    vocab = json.load(open(f"{args.data_dir}/vocab.json"))
    vocab_size = len(vocab["stoi"])

    # Loading the test data
    X, y, _ = load_data(f"{args.data_dir}/test_{args.seq_len}.pt")

    # Model
    modelcls = MODEL_MAP[args.model]
    model = modelcls(
        vocab_size=vocab_size,
        hidden_size=args.hidden_size,
        dropout=args.dropout,
        output_activation=args.activation
    )

    ckpt = torch.load(args.checkpoint)
    model.load_state_dict(ckpt["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Evaluation
    acc, f1, cm = evaluate(model, X, y, device)
    print("\n=== Test Metrics ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("Confusion Matrix:\n", cm)

    out_path = f"results/test_metrics_{args.model}_{args.seq_len}.txt"
    with open(out_path, "w") as f:
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"F1-score: {f1:.4f}\n\n")
        f.write(str(cm))

    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
