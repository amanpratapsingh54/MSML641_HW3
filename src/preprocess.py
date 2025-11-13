
from __future__ import annotations
import os
import json
import random
from collections import Counter
from typing import List, Tuple, Dict
import argparse

import numpy as np
import torch
from tqdm import tqdm
import pandas as pd
import nltk

from utils import set_global_seed, basic_clean

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"

def ensure_nltk():
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        
        pass

def tokenize(text: str) -> List[str]:

    return text.split()

def read_aclImdb(root_dir: str) -> Tuple[List[str], List[int], List[str], List[int]]:
    def read_split(split: str):
        xs, ys = [], []
        for label, y in [("pos", 1), ("neg", 0)]:
            dir_path = os.path.join(root_dir, split, label)
            for fname in os.listdir(dir_path):
                if not fname.endswith(".txt"):
                    continue
                with open(os.path.join(dir_path, fname), "r", encoding="utf-8") as f:
                    xs.append(f.read())
                    ys.append(y)
        return xs, ys

    train_x, train_y = read_split("train")
    test_x, test_y = read_split("test")
    return train_x, train_y, test_x, test_y

def read_kaggle_csv(csv_path: str) -> Tuple[List[str], List[int], List[str], List[int]]:
    df = pd.read_csv(csv_path)
    assert {"review", "sentiment"}.issubset(df.columns), \
        "CSV must have 'review' and 'sentiment' columns"
    df["label"] = (df["sentiment"].str.lower() == "positive").astype(int)

    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    train_df = df.iloc[:25000].copy()
    test_df = df.iloc[25000:50000].copy()
    return (train_df["review"].tolist(), train_df["label"].tolist(),
            test_df["review"].tolist(), test_df["label"].tolist())

def build_vocab(tokenized_texts: List[List[str]], vocab_size: int) -> Dict[str, int]:
    counter = Counter()
    for toks in tokenized_texts:
        counter.update(toks)
    most_common = [w for w, _ in counter.most_common(vocab_size - 2)]
    stoi = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for i, w in enumerate(most_common, start=2):
        stoi[w] = i
    return stoi

def texts_to_ids(tokenized_texts: List[List[str]], stoi: Dict[str, int]) -> List[List[int]]:
    unk_id = stoi[UNK_TOKEN]
    return [[stoi.get(tok, unk_id) for tok in toks] for toks in tokenized_texts]

def pad_or_truncate(seqs: List[List[int]], L: int, pad_id: int = 0) -> np.ndarray:
    out = np.full((len(seqs), L), pad_id, dtype=np.int64)
    for i, s in enumerate(seqs):
        trunc = s[:L]
        out[i, :len(trunc)] = trunc
    return out

def prepare_split(xs: List[str], ys: List[int], stoi: Dict[str, int], Ls: List[int]):
   
    cleaned = [basic_clean(x) for x in xs]
    tokenized = [tokenize(x) for x in cleaned]
    ids = texts_to_ids(tokenized, stoi)
    arrays = {L: pad_or_truncate(ids, L, pad_id=0) for L in Ls}
    labels = np.array(ys, dtype=np.int64)
    return arrays, labels

def save_pt(output_dir: str, name: str, X: np.ndarray, y: np.ndarray, L: int):
    pkg = {"inputs": torch.from_numpy(X), "labels": torch.from_numpy(y), "seq_len": int(L)}
    torch.save(pkg, os.path.join(output_dir, f"{name}_{L}.pt"))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data/raw",
                        help="Root folder containing 'aclImdb' or the Kaggle CSV")
    parser.add_argument("--kaggle_csv", type=str, default="IMDB Dataset.csv",
                        help="CSV filename if using the Kaggle dataset")
    parser.add_argument("--output_dir", type=str, default="data/processed")
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--seq_lens", type=int, nargs="+", default=[25, 50, 100])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    ensure_nltk()

    acl_path = os.path.join(args.data_root, "aclImdb")
    csv_path = os.path.join(args.data_root, args.kaggle_csv)
    if os.path.isdir(acl_path):
        print("[preprocess] Using predefined 25k/25k split from 'aclImdb' directory.")
        tr_x, tr_y, te_x, te_y = read_aclImdb(acl_path)
    elif os.path.isfile(csv_path):
        print("[preprocess] Using Kaggle CSV and creating deterministic 25k/25k split.")
        tr_x, tr_y, te_x, te_y = read_kaggle_csv(csv_path)
    else:
        raise FileNotFoundError(
            f"Could not find 'aclImdb' directory or CSV at {csv_path}. "
            "Please place the dataset under data/raw/ as per README."
        )


    train_clean = [basic_clean(x) for x in tr_x]
    train_tokens = [tokenize(x) for x in train_clean]
    stoi = build_vocab(train_tokens, args.vocab_size)


    train_arrays, y_tr = prepare_split(tr_x, tr_y, stoi, args.seq_lens)
    test_arrays,  y_te = prepare_split(te_x, te_y, stoi, args.seq_lens)


    N = len(y_tr)
    idxs = np.arange(N)
    rng = np.random.RandomState(42)
    rng.shuffle(idxs)
    split = int(0.9 * N)
    train_idx, valid_idx = idxs[:split], idxs[split:]

    os.makedirs(args.output_dir, exist_ok=True)
    for L in args.seq_lens:
        save_pt(args.output_dir, "train", train_arrays[L][train_idx], y_tr[train_idx], L)
        save_pt(args.output_dir, "valid", train_arrays[L][valid_idx], y_tr[valid_idx], L)
        save_pt(args.output_dir, "test",  test_arrays[L], y_te, L)


    itos = [""] * len(stoi)
    for w, i in stoi.items():
        if i < len(itos):
            itos[i] = w
    with open(os.path.join(args.output_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump({"stoi": stoi, "itos": itos}, f, ensure_ascii=False)

    stats = {
        "vocab_size": len(stoi),
        "seq_lens": args.seq_lens,
        "train_size": len(y_tr),
        "valid_size": int(0.1 * len(y_tr)),
        "test_size": len(y_te),
        "note": "Texts lowercased; punctuation/special characters removed; "
                "top 10,000 tokens kept; sequences padded/truncated to L in {25,50,100}."
    }
    with open(os.path.join(args.output_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print(f"[preprocess] Done. Saved datasets for lengths {args.seq_lens} to {args.output_dir}")

if __name__ == "__main__":
    main()
