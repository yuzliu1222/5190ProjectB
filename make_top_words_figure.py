"""Make the top-words figure of our final model and save it into result_fig/.


How it works: the model stores one weight per hash bucket, not per word.
So we go through all training headlines, hash every word and bigram with the
same function as model.py, and read the weight of its bucket.
Score = weight x IDF: > 0 pushes toward NBC, < 0 toward Fox News.
"""
import collections
import os
from urllib.parse import urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from model import _hash, _words            # same hashing / tokenizing as the model
from preprocess import _link_to_text       # same headline text as the model

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PT = os.path.join(HERE, "model.pt")
TRAIN_CSVS = [os.path.join(HERE, "url_train.csv"),
              os.path.join(HERE, "extra_train_full_2020_2026.csv")]
OUT_DIR = os.path.join(HERE, "result_fig")
MIN_COUNT = 200   # only features seen at least this many times (rare ones are noisy)
TOP_K = 10        # bars per outlet

# ---------------- 1. weights of the final model
sd = torch.load(MODEL_PT, map_location="cpu")
coef = sd["linear.weight"][1].float().numpy()   # row of class 1 (NBC)
idf = sd["idf"].float().numpy()

# ---------------- 2. count every word and bigram in the training headlines
counts = collections.Counter()
for path in TRAIN_CSVS:
    for u in pd.read_csv(path)["url"].dropna():
        w = _words(_link_to_text(urlparse(u).path))
        counts.update(set("w:" + t for t in w))                           # words
        counts.update(set("b:" + a + "_" + b for a, b in zip(w, w[1:])))  # bigrams
print("distinct words + bigrams:", len(counts))

# ---------------- 3. score = weight x IDF of the feature's bucket
rows = []
for f, n in counts.items():
    name = f[2:].replace("_", " ")
    if n >= MIN_COUNT and len(name) > 1:   # skip rare features and single letters
        j = _hash(f)
        rows.append((name, coef[j] * idf[j], n))
df = pd.DataFrame(rows, columns=["feature", "score", "count"]).sort_values("score")
os.makedirs(OUT_DIR, exist_ok=True)
df.to_csv(os.path.join(OUT_DIR, "top_words.csv"), index=False)

# ---------------- 4. plot: Fox News (most negative) and NBC (most positive)
plt.rcParams.update({"font.size": 9, "font.family": "serif"})
fox = df.head(TOP_K)                 # most negative scores
nbc = df.tail(TOP_K)[::-1]           # most positive scores
fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.8))
for ax, d, color, title in [(axes[0], fox, "#f47230", "Fox News"),
                            (axes[1], nbc, "#257de0", "NBC News")]:
    y = np.arange(len(d))[::-1]      # biggest bar on top
    ax.barh(y, d.score.abs().values, color=color, height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(d.feature, fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("|weight × IDF|", fontsize=8, color="#666666")
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#999999")
fig.tight_layout(w_pad=2)
fig.savefig(os.path.join(OUT_DIR, "top_words.pdf"))
fig.savefig(os.path.join(OUT_DIR, "top_words.png"), dpi=200)
print("saved", os.path.join(OUT_DIR, "top_words.pdf"))
