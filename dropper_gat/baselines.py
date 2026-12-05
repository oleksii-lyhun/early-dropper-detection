"""Baseline detectors sharing the same traces as the GNN (fair comparison).

  random_forest_ngrams : bag-of-APIs + API bigrams -> RandomForest
  lstm_sequence        : padded API-index sequence -> LSTM classifier
"""
import numpy as np


# ---------- n-gram / RF ----------
def sample_ngram_counts(sample, n=2):
    uni, bi = {}, {}
    for proc in sample["processes"]:
        prev = None
        for c in proc:
            a = c["api"]
            uni[a] = uni.get(a, 0) + 1
            if prev is not None:
                bi[(prev, a)] = bi.get((prev, a), 0) + 1
            prev = a
    return uni, bi


def build_ngram_matrix(samples, train_idx, label_map, n=2):
    from sklearn.feature_extraction import DictVectorizer
    feats, y = [], []
    for s in samples:
        cached = s.get("_fi_ngram")
        if cached is not None and cached[0] == n:
            d = cached[1]
        else:
            uni, bi = sample_ngram_counts(s, n)
            d = {f"1:{k}": v for k, v in uni.items()}
            d.update({f"2:{a}>{b}": v for (a, b), v in bi.items()})
        feats.append(d); y.append(label_map[s["label"]])
    vec = DictVectorizer(sparse=True)
    vec.fit([feats[i] for i in train_idx])  # fit on TRAIN only
    X = vec.transform(feats)
    return X, np.asarray(y), vec


def random_forest_ngrams(samples, train_idx, test_idx, label_map, seed=0):
    from sklearn.ensemble import RandomForestClassifier
    X, y, _ = build_ngram_matrix(samples, train_idx, label_map)
    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                 n_jobs=-1, random_state=seed)
    clf.fit(X[train_idx], y[train_idx])
    scores = clf.predict_proba(X[test_idx])[:, 1]
    pred = (scores >= 0.5).astype(int)
    return y[test_idx], pred, scores


# ---------- LSTM ----------
def _seq_of_indices(sample, vocab, max_len=512):
    cached = sample.get("_fi_seq")
    if cached is not None and cached[0] >= max_len:
        return [vocab.get(a, 0) for a in cached[1][:max_len]]
    seq = []
    for proc in sample["processes"]:
        for c in proc:
            seq.append(vocab.get(c["api"], 0))
    return seq[:max_len]


def lstm_sequence(samples, train_idx, test_idx, label_map, vocab,
                  epochs=15, max_len=512, seed=0, device="cpu"):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)

    def batchify(idxs):
        seqs = [torch.tensor(_seq_of_indices(samples[i], vocab, max_len)) for i in idxs]
        lens = torch.tensor([max(1, len(s)) for s in seqs])
        ys = torch.tensor([label_map[samples[i]["label"]] for i in idxs])
        pad = nn.utils.rnn.pad_sequence(seqs, batch_first=True)
        return pad.to(device), lens, ys.to(device)

    class LSTMClf(nn.Module):
        def __init__(self, vocab_size, emb=32, hid=64):
            super().__init__()
            self.emb = nn.Embedding(vocab_size + 1, emb, padding_idx=0)
            self.lstm = nn.LSTM(emb, hid, batch_first=True)
            self.fc = nn.Linear(hid, 2)

        def forward(self, x, lens):
            e = self.emb(x)
            packed = nn.utils.rnn.pack_padded_sequence(
                e, lens.cpu(), batch_first=True, enforce_sorted=False)
            _, (h, _) = self.lstm(packed)
            return self.fc(h[-1])

    model = LSTMClf(max(vocab.values()) if vocab else 1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ytr = np.array([label_map[samples[i]["label"]] for i in train_idx])
    w = torch.tensor([1.0, max(1.0, (ytr == 0).sum() / max(1, (ytr == 1).sum()))],
                     dtype=torch.float, device=device)
    lossf = nn.CrossEntropyLoss(weight=w)

    Xtr, ltr, ttr = batchify(train_idx)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        out = model(Xtr, ltr)
        loss = lossf(out, ttr)
        loss.backward(); opt.step()

    model.eval()
    Xte, lte, tte = batchify(test_idx)
    with torch.no_grad():
        logits = model(Xte, lte)
        scores = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
    pred = (scores >= 0.5).astype(int)
    return tte.cpu().numpy(), pred, scores
