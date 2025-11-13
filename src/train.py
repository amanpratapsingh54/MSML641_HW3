
import os
import time
import json
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score

from utils import set_global_seed
from models import RNNClassifier, LSTMClassifier, BiLSTMClassifier


MODEL_MAP = {
    "rnn": RNNClassifier,
    "lstm": LSTMClassifier,
    "bilstm": BiLSTMClassifier,
}


def load_vocab(vocab_path: str):
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    stoi = vocab["stoi"]
    vocab_size = len(stoi)
    return vocab_size, stoi


def load_split(processed_dir: str, split: str, seq_len: int, device):
    path = os.path.join(processed_dir, f"{split}_{seq_len}.pt")
    pkg = torch.load(path, map_location=device)
    X = pkg["inputs"].to(device)
    y = pkg["labels"].float().to(device)
    return X, y, int(pkg["seq_len"])


def make_loader(X: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool):
    ds = TensorDataset(X, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def get_optimizer(name: str, params, lr: float, weight_decay: float = 0.0):
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer: {name}")


def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip=None):
    model.train()
    epoch_loss = 0.0
    all_preds = []
    all_labels = []

    start_time = time.time()

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        preds = model(X_batch)  
        loss = criterion(preds, y_batch)
        loss.backward()

        if grad_clip is not None and grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        epoch_loss += loss.item() * X_batch.size(0)
        all_labels.append(y_batch.detach().cpu().numpy())
        # threshold 0.5 for binary classification
        all_preds.append((preds.detach().cpu().numpy() >= 0.5).astype(np.int32))

    end_time = time.time()
    epoch_time = end_time - start_time

    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    avg_loss = epoch_loss / len(all_labels)

    return avg_loss, acc, f1, epoch_time


def evaluate(model, loader, criterion, device):
    model.eval()
    epoch_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            probs = model(X_batch)
            loss = criterion(probs, y_batch)

            epoch_loss += loss.item() * X_batch.size(0)
            all_labels.append(y_batch.detach().cpu().numpy())
            all_preds.append((probs.detach().cpu().numpy() >= 0.5).astype(np.int32))

    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    avg_loss = epoch_loss / len(all_labels)

    return avg_loss, acc, f1


def append_metrics_row(
    metrics_path: str,
    config: dict,
    best_val_acc: float,
    best_val_f1: float,
    avg_epoch_time: float,
    best_epoch: int,
):
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    header = [
        "model",
        "activation",
        "optimizer",
        "seq_len",
        "grad_clip",
        "batch_size",
        "num_epochs",
        "best_val_acc",
        "best_val_f1",
        "avg_epoch_time",
        "best_epoch",
        "seed",
    ]
    row = [
        config["model"],
        config["activation"],
        config["optimizer"],
        str(config["seq_len"]),
        str(config["grad_clip"]),
        str(config["batch_size"]),
        str(config["num_epochs"]),
        f"{best_val_acc:.4f}",
        f"{best_val_f1:.4f}",
        f"{avg_epoch_time:.4f}",
        str(best_epoch),
        str(config["seed"]),
    ]
    # append with header if file doesn't exist
    write_header = not os.path.exists(metrics_path)
    with open(metrics_path, "a", encoding="utf-8") as f:
        if write_header:
            f.write(",".join(header) + "\n")
        f.write(",".join(row) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--vocab_path", type=str, default="data/processed/vocab.json")
    parser.add_argument("--model", type=str, default="lstm",
                        choices=["rnn", "lstm", "bilstm"])
    parser.add_argument("--seq_len", type=int, default=50, choices=[25, 50, 100])
    parser.add_argument("--activation", type=str, default="relu",
                        choices=["sigmoid", "relu", "tanh"])
    parser.add_argument("--optimizer", type=str, default="adam",
                        choices=["adam", "sgd", "rmsprop"])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--grad_clip", type=float, default=0.0,
                        help="If > 0, apply gradient clipping with this max norm.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save_dir", type=str, default="results")
    parser.add_argument("--run_name", type=str, default=None,
                        help="Optional name used for checkpoint filename.")
    parser.add_argument("--metrics_path", type=str, default="results/metrics.csv")

    args = parser.parse_args()

    set_global_seed(args.seed)
    device = torch.device(args.device)

    vocab_size, stoi = load_vocab(args.vocab_path)

    # Load data
    X_train, y_train, _ = load_split(args.data_dir, "train", args.seq_len, device)
    X_valid, y_valid, _ = load_split(args.data_dir, "valid", args.seq_len, device)

    train_loader = make_loader(X_train, y_train, args.batch_size, shuffle=True)
    valid_loader = make_loader(X_valid, y_valid, args.batch_size, shuffle=False)

    # Build model
    model_cls = MODEL_MAP[args.model]
    model = model_cls(
        vocab_size=vocab_size,
        hidden_size=64,
        embed_dim=100,
        num_layers=2,
        dropout=args.dropout,
        activation=args.activation,
        pad_idx=0,
    ).to(device)

    criterion = nn.BCELoss()
    optimizer = get_optimizer(args.optimizer, model.parameters(), lr=args.lr)

    os.makedirs(args.save_dir, exist_ok=True)
    run_tag = args.run_name or f"{args.model}_L{args.seq_len}_{args.activation}_{args.optimizer}_clip{args.grad_clip}_seed{args.seed}"
    ckpt_path = os.path.join(args.save_dir, f"{run_tag}.pt")

    best_val_acc = -1.0
    best_val_f1 = -1.0
    best_epoch = -1
    epoch_times = []

    for epoch in range(1, args.num_epochs + 1):
        train_loss, train_acc, train_f1, epoch_time = train_one_epoch(
            model, train_loader, criterion, optimizer, device, grad_clip=args.grad_clip
        )
        val_loss, val_acc, val_f1 = evaluate(model, valid_loader, criterion, device)

        epoch_times.append(epoch_time)

        print(
            f"[Epoch {epoch:02d}] "
            f"Train Loss={train_loss:.4f} Acc={train_acc:.4f} F1={train_f1:.4f} | "
            f"Val Loss={val_loss:.4f} Acc={val_acc:.4f} F1={val_f1:.4f} | "
            f"Time={epoch_time:.2f}s"
        )

        # Track the best model by validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_f1 = val_f1
            best_epoch = epoch
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": vars(args),
                    "best_val_acc": best_val_acc,
                    "best_val_f1": best_val_f1,
                    "epoch": epoch,
                },
                ckpt_path,
            )

    avg_epoch_time = float(np.mean(epoch_times))

    print(
        f"\nBest model at epoch {best_epoch}: "
        f"Val Acc={best_val_acc:.4f}, Val F1={best_val_f1:.4f}, "
        f"Avg epoch time={avg_epoch_time:.2f}s"
    )

    # Append metrics row for this run
    config = {
        "model": args.model,
        "activation": args.activation,
        "optimizer": args.optimizer,
        "seq_len": args.seq_len,
        "grad_clip": args.grad_clip,
        "batch_size": args.batch_size,
        "num_epochs": args.num_epochs,
        "seed": args.seed,
    }
    append_metrics_row(
        args.metrics_path,
        config,
        best_val_acc=best_val_acc,
        best_val_f1=best_val_f1,
        avg_epoch_time=avg_epoch_time,
        best_epoch=best_epoch,
    )


if __name__ == "__main__":
    main()
