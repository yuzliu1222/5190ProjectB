from __future__ import annotations

import math
import re
import zlib
from typing import List

import torch
import torch.nn as nn

# Class order used everywhere: index 0 = FoxNews, index 1 = NBC
CLASS_NAMES = ["FoxNews", "NBC"]
# Number of hash buckets (length of the feature vector)
NUM_BUCKETS = 2 ** 19
# Character n-gram sizes taken inside each word
CHAR_NGRAMS = (2, 3, 4, 5)


def _words(text: str) -> List[str]:
    # Lowercase and keep only letters (digit words are already removed in preprocess)
    return re.findall(r"[a-z]+", text.lower())


def _hash(feature: str) -> int:
    # Stable hash (same on every machine / Python run)
    return zlib.crc32(feature.encode("utf-8")) % NUM_BUCKETS


def text_to_features(text: str) -> dict:
    """Headline -> {bucket id: count}.

    Features: word unigrams, word bigrams and character n-grams (2-5)
    inside each word. Char n-grams help with unseen word forms
    (e.g. 'trump' / 'trumps', 'shopping' / 'shop').
    """
    words = _words(text)
    feats = {}

    def add(f):
        j = _hash(f)
        feats[j] = feats.get(j, 0) + 1

    for w in words:
        add("w:" + w)
    for a, b in zip(words, words[1:]):
        add("b:" + a + "_" + b)
    for w in words:
        padded = " " + w + " "
        for n in CHAR_NGRAMS:
            for i in range(len(padded) - n + 1):
                add("c:" + padded[i:i + n])
    return feats


class NewsClassifier(nn.Module):
    """Logistic regression on hashed TF-IDF features (words + bigrams + char n-grams).

    p(class | x) = softmax(W x + b), where x is the L2-normalized
    TF-IDF vector of the headline. Weights are trained in train_v2.py.
    """

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(NUM_BUCKETS, 2)
        # IDF value of every bucket, learned from the training data (saved in model.pt)
        self.register_buffer("idf", torch.ones(NUM_BUCKETS))

    def texts_to_sparse(self, texts) -> torch.Tensor:
        # Build a sparse (N, NUM_BUCKETS) TF-IDF matrix, each row L2-normalized
        rows, cols, vals = [], [], []
        for i, t in enumerate(texts):
            feats = text_to_features(t)
            if not feats:
                continue
            ids = list(feats.keys())
            # sublinear tf: 1 + log(count), times idf
            v = [(1.0 + math.log(c)) * float(self.idf[j]) for j, c in zip(ids, feats.values())]
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            rows += [i] * len(ids)
            cols += ids
            vals += [x / norm for x in v]
        idx = torch.tensor([rows, cols], dtype=torch.long)
        return torch.sparse_coo_tensor(idx, torch.tensor(vals, dtype=torch.float32),
                                       (len(texts), NUM_BUCKETS))

    def forward(self, x_sparse):
        # Logits, shape (N, 2)
        return torch.sparse.mm(x_sparse, self.linear.weight.t()) + self.linear.bias

    @torch.no_grad()
    def predict(self, texts):
        self.eval()
        texts = list(texts)
        logits = self.forward(self.texts_to_sparse(texts))
        return [CLASS_NAMES[k] for k in logits.argmax(dim=1).tolist()]


def get_model():
    return NewsClassifier()
