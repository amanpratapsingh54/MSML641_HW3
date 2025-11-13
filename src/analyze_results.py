import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_and_normalize(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    if "best_val_acc" in df.columns:
  
        group_cols = ["model", "activation", "optimizer", "seq_len", "grad_clip"]
        agg = df.groupby(group_cols).agg(
            mean_acc=("best_val_acc", "mean"),
            std_acc=("best_val_acc", "std"),
            mean_f1=("best_val_f1", "mean"),
            std_f1=("best_val_f1", "std"),
            mean_epoch_time=("avg_epoch_time", "mean"),
            runs=("seed", "count"),
        ).reset_index()
        print(f"[INFO] Detected per-run metrics. Aggregated to {len(agg)} configs.")
        return agg

    elif "mean_acc" in df.columns and "mean_f1" in df.columns:
       
        print(f"[INFO] Detected summary metrics with {len(df)} configs.")
      
        if "optimizer" not in df.columns:
            df["optimizer"] = "unknown"
        if "runs" not in df.columns:
            df["runs"] = np.nan
        return df

    else:
        raise ValueError(
            "CSV format not recognized. Expected either per-run metrics "
            "with 'best_val_acc' or summary with 'mean_acc'."
        )


def print_basic_info(df: pd.DataFrame):
    print("\n=== BASIC INFO ===")
    print("Rows:", len(df))
    print("Models:", df["model"].unique())
    print("Activations:", df["activation"].unique())
    print("Seq lens:", df["seq_len"].unique())
    print("Grad clips:", df["grad_clip"].unique())
    print("Optimizers:", df["optimizer"].unique())
    print("==================\n")


def print_top_configs(df: pd.DataFrame, k: int = 5):
    print(f"\n=== TOP {k} BY ACCURACY ===")
    top_acc = df.sort_values("mean_acc", ascending=False).head(k)
    print(top_acc[[
        "model", "activation", "optimizer", "seq_len", "grad_clip",
        "mean_acc", "std_acc", "mean_f1", "std_f1"
    ]])

    print(f"\n=== TOP {k} BY F1 ===")
    top_f1 = df.sort_values("mean_f1", ascending=False).head(k)
    print(top_f1[[
        "model", "activation", "optimizer", "seq_len", "grad_clip",
        "mean_f1", "std_f1", "mean_acc", "std_acc"
    ]])


def plot_acc_f1_vs_seq_len(df: pd.DataFrame, out_dir: str):
    ensure_dir(out_dir)

    models = df["model"].unique()
    activations = df["activation"].unique()
    grad_clips = sorted(df["grad_clip"].unique())

   
    plt.figure(figsize=(8, 5))
    for m in models:
        sub = df[df["model"] == m].groupby("seq_len").agg(
            mean_acc=("mean_acc", "mean")
        ).reset_index()
        plt.plot(sub["seq_len"], sub["mean_acc"], marker="o", label=m)

    plt.xlabel("Sequence Length")
    plt.ylabel("Validation Accuracy")
    plt.title("Accuracy vs Sequence Length (averaged over activations & grad_clip)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "acc_vs_seq_len_by_model.png"))
    plt.close()


    plt.figure(figsize=(8, 5))
    for m in models:
        sub = df[df["model"] == m].groupby("seq_len").agg(
            mean_f1=("mean_f1", "mean")
        ).reset_index()
        plt.plot(sub["seq_len"], sub["mean_f1"], marker="o", label=m)

    plt.xlabel("Sequence Length")
    plt.ylabel("Validation F1-score")
    plt.title("F1 vs Sequence Length (averaged over activations & grad_clip)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "f1_vs_seq_len_by_model.png"))
    plt.close()

    for L in sorted(df["seq_len"].unique()):
        sub = df[df["seq_len"] == L].groupby("model").agg(
            mean_acc=("mean_acc", "mean"),
            std_acc=("std_acc", "mean")
        ).reset_index()

        plt.figure(figsize=(6, 4))
        x = np.arange(len(sub))
        plt.bar(x, sub["mean_acc"], yerr=sub["std_acc"])
        plt.xticks(x, sub["model"])
        plt.ylim(0.0, 1.0)
        plt.xlabel("Model")
        plt.ylabel("Accuracy")
        plt.title(f"Accuracy by Model (seq_len={L})")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"acc_by_model_seq{L}.png"))
        plt.close()

    for L in sorted(df["seq_len"].unique()):
        sub = df[df["seq_len"] == L].groupby("model").agg(
            mean_f1=("mean_f1", "mean"),
            std_f1=("std_f1", "mean")
        ).reset_index()

        plt.figure(figsize=(6, 4))
        x = np.arange(len(sub))
        plt.bar(x, sub["mean_f1"], yerr=sub["std_f1"])
        plt.xticks(x, sub["model"])
        plt.ylim(0.0, 1.0)
        plt.xlabel("Model")
        plt.ylabel("F1-score")
        plt.title(f"F1 by Model (seq_len={L})")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"f1_by_model_seq{L}.png"))
        plt.close()


def plot_grad_clip_effect(df: pd.DataFrame, out_dir: str):
    ensure_dir(out_dir)
    models = df["model"].unique()

   
    plt.figure(figsize=(8, 5))
    for m in models:
        sub = df[df["model"] == m].groupby("grad_clip").agg(
            mean_acc=("mean_acc", "mean")
        ).reset_index()
        plt.plot(sub["grad_clip"], sub["mean_acc"], marker="o", label=m)

    plt.xlabel("Grad Clip (0.0 = off, >0 = on)")
    plt.ylabel("Validation Accuracy")
    plt.title("Effect of Gradient Clipping on Accuracy")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "grad_clip_effect_acc.png"))
    plt.close()

    plt.figure(figsize=(8, 5))
    for m in models:
        sub = df[df["model"] == m].groupby("grad_clip").agg(
            mean_f1=("mean_f1", "mean")
        ).reset_index()
        plt.plot(sub["grad_clip"], sub["mean_f1"], marker="o", label=m)

    plt.xlabel("Grad Clip (0.0 = off, >0 = on)")
    plt.ylabel("Validation F1-score")
    plt.title("Effect of Gradient Clipping on F1-score")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "grad_clip_effect_f1.png"))
    plt.close()


def plot_time_vs_model_len(df: pd.DataFrame, out_dir: str):
    ensure_dir(out_dir)


    pivot = df.pivot_table(
        index="model",
        columns="seq_len",
        values="mean_epoch_time",
        aggfunc="mean"
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(pivot.values, aspect="auto")

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticklabels(pivot.index)
    plt.xlabel("Sequence Length")
    plt.ylabel("Model")
    plt.title("Mean Epoch Time (seconds)")


    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="w")

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "epoch_time_heatmap.png"))
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=str,
        default="results/summary.csv",
        help="Path to metrics/summary CSV."
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="results/analysis",
        help="Output directory for plots."
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Number of top configs to print."
    )
    args = parser.parse_args()

    df = load_and_normalize(args.csv)
    print_basic_info(df)
    print_top_configs(df, k=args.top_k)

    # Generate plots
    plot_acc_f1_vs_seq_len(df, args.out_dir)
    plot_grad_clip_effect(df, args.out_dir)
    plot_time_vs_model_len(df, args.out_dir)

    print(f"\n[INFO] Analysis complete. Plots saved under: {args.out_dir}")


if __name__ == "__main__":
    main()
