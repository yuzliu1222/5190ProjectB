"""Train the v2 logistic regression (words + bigrams + char n-grams).

Usage (run inside this folder, the csv files are in this folder too):
    python train_v2.py                    # url_train + extra_train_2025, each url_train link counted 6x
    python train_v2.py --url-weight 3     # count each url_train link 3x instead
"""
import argparse
import math
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from model import NUM_BUCKETS, NewsClassifier, text_to_features
from preprocess import _link_to_text


def load(csv_path, source):
    urls = pd.read_csv(csv_path)["url"].dropna().tolist()
    rows = []
    for u in urls:
        host = urlparse(u).netloc.lower()
        label = 1 if "nbcnews" in host else (0 if "foxnews" in host else None)
        if label is None:
            continue
        # Same headline-only text the leaderboard model will see
        rows.append({"text": _link_to_text(urlparse(u).path), "y": label, "source": source})
    return pd.DataFrame(rows)


def to_counts(texts):
    # Raw count matrix (N, NUM_BUCKETS)
    r, c, v = [], [], []
    for i, t in enumerate(texts):
        for j, cnt in text_to_features(t).items():
            r.append(i); c.append(j); v.append(cnt)
    return csr_matrix((v, (r, c)), shape=(len(texts), NUM_BUCKETS), dtype=np.float64)


def fit_idf(counts):
    # Smooth idf, same formula as sklearn TfidfVectorizer
    n = counts.shape[0]
    df = np.bincount(counts.indices, minlength=NUM_BUCKETS)
    return np.log((1 + n) / (1 + df)) + 1.0


def tfidf(counts, idf):
    x = counts.copy()
    x.data = 1.0 + np.log(x.data)          # sublinear tf
    x = x.multiply(idf).tocsr()            # times idf
    norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return csr_matrix(x.multiply(1.0 / norms[:, None]))  # L2-normalize rows


def train_lr(df, C, url_weight, fox_weight=1.0):
    counts = to_counts(df.text.tolist())
    idf = fit_idf(counts)
    w = np.where(df.source == "url_train", url_weight, 1.0)
    # count each Fox link fox_weight times (label 0 = FoxNews)
    w = w * np.where(df.y == 0, fox_weight, 1.0)
    clf = LogisticRegression(C=C, max_iter=5000)
    clf.fit(tfidf(counts, idf), df.y.values, sample_weight=w)
    return clf, idf


def accuracy(clf, idf, df):
    return float((clf.predict(tfidf(to_counts(df.text.tolist()), idf)) == df.y.values).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="./url_train.csv")
    p.add_argument("--extra-csv", default="./extra_train_2025.csv")
    p.add_argument("--url-weight", type=float, default=6.0)
    p.add_argument("--fox-weight", type=float, default=1.0)
    p.add_argument("--output", default="./model.pt")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df = pd.concat([load(args.csv, "url_train"), load(args.extra_csv, "extra_train")],
                   ignore_index=True)
    print("Examples:", len(df))

    # 80/10/10 split, stratified by source + label (same split idea as train_baseline.py)
    g = df.source + "_" + df.y.astype(str)
    tr, rest = train_test_split(df, test_size=0.2, random_state=args.seed, stratify=g)
    va, te = train_test_split(rest, test_size=0.5, random_state=args.seed,
                              stratify=g.loc[rest.index])

    # Choose C (inverse regularization strength) on the validation set
    best_C, best_acc = None, -1
    for C in [1, 2, 4, 8, 16]:
        clf, idf = train_lr(tr, C, args.url_weight, args.fox_weight)
        acc = accuracy(clf, idf, va)
        print(f"C={C:<3} val acc {acc:.4f}")
        if acc > best_acc:
            best_C, best_acc = C, acc

    clf, idf = train_lr(tr, best_C, args.url_weight, args.fox_weight)
    print(f"\nBest C={best_C} | test acc {accuracy(clf, idf, te):.4f}")
    for src in ["url_train", "extra_train"]:
        print(f"  test acc on {src} links: {accuracy(clf, idf, te[te.source == src]):.4f}")

    # Final model: retrain on ALL labelled links, copy weights into the torch model
    clf, idf = train_lr(df, best_C, args.url_weight, args.fox_weight)
    model = NewsClassifier()
    with torch.no_grad():
        model.linear.weight.zero_()
        # sklearn binary LR gives one weight row for class 1 (NBC); class 0 gets zeros
        model.linear.weight[1] = torch.tensor(clf.coef_[0], dtype=torch.float32)
        model.linear.bias[:] = torch.tensor([0.0, clf.intercept_[0]])
        model.idf.copy_(torch.tensor(idf, dtype=torch.float32))
    torch.save(model.state_dict(), args.output)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
