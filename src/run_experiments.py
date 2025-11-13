import os
import csv
import time
import argparse
import numpy as np
import subprocess
import pandas as pd
import matplotlib.pyplot as plt


EXPERIMENTS = []

models = ["rnn", "lstm", "bilstm"]
activations = ["sigmoid", "tanh"]
seq_lens = [25, 50, 100]
grad_clips = [0.0, 1.0]    # off vs on
seeds = [1, 2, 3, 4, 5]

# Build experiment grid (18 configs)
for m in models:
    for act in activations:
        for L in seq_lens:
            for gc in grad_clips:
                EXPERIMENTS.append({
                    "model": m,
                    "activation": act,
                    "seq_len": L,
                    "grad_clip": gc,
                    "optimizer": "adam"
                })


def run_single(config, seed):

    cmd = [
        "python", "src/train.py",
        "--model", config["model"],
        "--seq_len", str(config["seq_len"]),
        "--activation", config["activation"],
        "--optimizer", config["optimizer"],
        "--grad_clip", str(config["grad_clip"]),
        "--seed", str(seed),
        "--num_epochs", "10",
        "--batch_size", "32",
    ]

    print("\n>>> Running:", " ".join(cmd))
    subprocess.run(cmd)


def aggregate_results(csv_path, out_path):
    df = pd.read_csv(csv_path)

    groups = df.groupby(["model", "activation", "seq_len", "grad_clip"])

    summary = []

    for keys, grp in groups:
        row = list(keys) + [
            grp["best_val_acc"].mean(),
            grp["best_val_acc"].std(),
            grp["best_val_f1"].mean(),
            grp["best_val_f1"].std(),
            grp["avg_epoch_time"].mean(),
        ]
        summary.append(row)

    columns = [
        "model", "activation", "seq_len", "grad_clip",
        "mean_acc", "std_acc",
        "mean_f1", "std_f1",
        "mean_epoch_time"
    ]

    out_df = pd.DataFrame(summary, columns=columns)
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved summary → {out_path}")
    return out_df


def plot_results(df):
    os.makedirs("results/plots", exist_ok=True)

    # ACCURACY plot
    plt.figure(figsize=(10, 5))
    for model in df["model"].unique():
        sub = df[df["model"] == model]
        plt.plot(sub["seq_len"], sub["mean_acc"], "-o", label=model)

    plt.legend()
    plt.title("Validation Accuracy vs Sequence Length")
    plt.xlabel("Sequence Length")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.savefig("results/plots/accuracy_vs_seq_len.png")
    print("Saved results/plots/accuracy_vs_seq_len.png")

    # F1 plot
    plt.figure(figsize=(10, 5))
    for model in df["model"].unique():
        sub = df[df["model"] == model]
        plt.plot(sub["seq_len"], sub["mean_f1"], "-o", label=model)

    plt.legend()
    plt.title("Validation F1-Score vs Sequence Length")
    plt.xlabel("Sequence Length")
    plt.ylabel("F1 Score")
    plt.grid(True)
    plt.savefig("results/plots/f1_vs_seq_len.png")
    print("Saved results/plots/f1_vs_seq_len.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Run all experiments")
    args = parser.parse_args()

    metrics_path = "results/metrics.csv"
    summary_path = "results/summary.csv"

    if args.run:
        for cfg in EXPERIMENTS:
            for seed in [1, 2, 3, 4, 5]:
                run_single(cfg, seed)

    # After runs  aggregate
    if not os.path.exists(metrics_path):
        print("metrics.csv not found. Run with --run first.")
        return

    df_summary = aggregate_results(metrics_path, summary_path)
    plot_results(df_summary)


if __name__ == "__main__":
    main()
