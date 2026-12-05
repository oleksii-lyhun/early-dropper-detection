"""Method A — gap-constrained closed sequential mining over §2.2 tokens.

§2.3 names PrefixSpan/BIDE. The installed `prefixspan` package supports neither
a gap bound nor per-sequence support over a 30M-token database, and §2.2's rule
language is defined BY its gap bound (chains of 2-5 tokens, gap <= 5), so the
miner is implemented directly here as gap-constrained PrefixSpan with a closure
filter. The algorithm is standard; what is custom is the constraint set.

Representation. All training sequences are concatenated into one int8 array with
per-sequence bounds, so a pattern occurrence is a single global index plus its
sequence id. Extension is then six vectorised comparisons (gap 1..MAX_GAP+1)
over the occurrence array, which is what makes 30M tokens tractable.

Occurrence cap (documented approximation). Level-1 occurrence lists would be the
full 30M positions. Each pattern keeps at most `occ_cap` occurrences PER
SEQUENCE, subsampled on a uniform grid. Support is per-sequence presence, so
capping can only ever LOSE an occurrence that would have extended into a longer
pattern — it can never invent support. Measured support is therefore a lower
bound, and the bias is conservative for a criterion of the form "support >= nu".
"""
from __future__ import annotations

import numpy as np

from src.common import progress as P


class SequenceDB:
    """Concatenated token database with per-sequence bounds and a token index.

    The token index is built with ONE counting sort over the whole database, so
    `initial_occurrences` is a slice rather than a full scan. Without it, mining
    182 tokens over a 30M-token database means 182 passes, and matching 1500
    candidate rules against the negatives means 1500 more — which is what made
    the first implementation appear to hang.
    """

    def __init__(self, seqs: list[np.ndarray], n_tokens: int | None = None):
        self.n_seq = len(seqs)
        lens = np.asarray([len(s) for s in seqs], dtype=np.int64)
        self.starts = np.zeros(self.n_seq, dtype=np.int64)
        if self.n_seq > 1:
            np.cumsum(lens[:-1], out=self.starts[1:])
        self.ends = (self.starts + lens).astype(np.int32)
        self.big = (np.concatenate(seqs) if self.n_seq else
                    np.empty(0, dtype=np.int16)).astype(np.int16)
        self.owner = np.repeat(np.arange(self.n_seq, dtype=np.int32), lens)

        n_tok = int(n_tokens if n_tokens is not None else
                    (self.big.max() + 1 if len(self.big) else 1))
        counts = np.bincount(self.big.astype(np.int64), minlength=n_tok)
        self._bounds = np.zeros(n_tok + 1, dtype=np.int64)
        np.cumsum(counts, out=self._bounds[1:])
        # stable sort by token => positions within each token stay ascending,
        # which keeps (sid, pos) sorted for free
        self._order = np.argsort(self.big, kind="stable").astype(np.int32)

    def initial_occurrences(self, token: int, occ_cap: int):
        if token + 1 >= len(self._bounds):
            return np.empty(0, np.int32), np.empty(0, np.int32)
        b, e = self._bounds[token], self._bounds[token + 1]
        if e <= b:
            return np.empty(0, np.int32), np.empty(0, np.int32)
        pos = self._order[b:e]
        return _cap(self.owner[pos], pos, occ_cap, assume_sorted=True)


def _cap(sid: np.ndarray, pos: np.ndarray, occ_cap: int,
         assume_sorted: bool = False):
    """Keep at most `occ_cap` occurrences per sequence, on a uniform grid.

    `assume_sorted` skips a lexsort over millions of elements; callers set it
    when (sid, pos) is already ascending, which the token index guarantees.
    """
    if occ_cap <= 0 or len(sid) == 0:
        return sid, pos
    if not assume_sorted:
        order = np.lexsort((pos, sid))
        sid, pos = sid[order], pos[order]
    bounds = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]])
    ends = np.r_[bounds[1:], len(sid)]
    sizes = ends - bounds
    if (sizes <= occ_cap).all():
        return sid, pos
    keep = []
    for b, e, n in zip(bounds, ends, sizes):
        if n <= occ_cap:
            keep.append(np.arange(b, e))
        else:
            keep.append(b + np.unique(np.round(
                np.linspace(0, n - 1, occ_cap)).astype(np.int64)))
    k = np.concatenate(keep)
    return sid[k], pos[k]


def _dedup(sid: np.ndarray, pos: np.ndarray):
    """Unique (sid, pos) pairs via a 1-D key — far cheaper than unique(axis=1)."""
    key = sid.astype(np.int64) * np.int64(1 << 34) + pos.astype(np.int64)
    _u, idx = np.unique(key, return_index=True)
    idx.sort()
    return sid[idx], pos[idx]


def extend(db: SequenceDB, sid: np.ndarray, pos: np.ndarray, max_gap: int,
           n_tokens: int, occ_cap: int):
    """All one-token extensions of an occurrence set.

    Returns {token: (sid, pos)} where `pos` is the position of the NEW token.
    A gap of g means g-1 skipped calls, so g runs 1..max_gap+1.
    """
    cand_sid, cand_pos, cand_tok = [], [], []
    ends = db.ends[sid]
    for g in range(1, max_gap + 2):
        nxt = pos + g
        ok = nxt < ends
        if not ok.any():
            continue
        ns, np_ = sid[ok], nxt[ok]
        cand_sid.append(ns); cand_pos.append(np_); cand_tok.append(db.big[np_])
    if not cand_sid:
        return {}
    cs = np.concatenate(cand_sid); cp = np.concatenate(cand_pos)
    ct = np.concatenate(cand_tok).astype(np.int64)
    out = {}
    order = np.argsort(ct, kind="stable")
    cs, cp, ct = cs[order], cp[order], ct[order]
    edges = np.flatnonzero(np.r_[True, ct[1:] != ct[:-1]])
    stops = np.r_[edges[1:], len(ct)]
    for b, e in zip(edges, stops):
        t = int(ct[b])
        s, p = _dedup(cs[b:e], cp[b:e])
        out[t] = _cap(s.astype(np.int32), p.astype(np.int32), occ_cap)
    return out


def support_set(sid: np.ndarray) -> set:
    return set(np.unique(sid).tolist())


def mine(pos_seqs: list[np.ndarray], min_support: float, n_tokens: int,
         min_len: int = 2, max_len: int = 5, max_gap: int = 5,
         occ_cap: int = 128, max_candidates_per_level: int = 20000,
         seed_tokens: set | None = None, deadline: P.Deadline | None = None):
    """Gap-constrained closed sequential patterns over the POSITIVE class.

    Returns (patterns, stats) where a pattern is
    `{"tokens": tuple, "support": int, "sids": set}`.

    Candidate explosion is bounded two ways, both recorded in `stats`: a level
    is truncated to the `max_candidates_per_level` most-supported patterns, and
    the whole search honours `deadline`. A truncated or timed-out run yields a
    smaller library, never a wrong one.
    """
    db = SequenceDB(pos_seqs, n_tokens=n_tokens)
    n_pos = max(1, db.n_seq)
    min_count = int(np.ceil(min_support * n_pos))
    stats = {"n_pos": db.n_seq, "min_count": min_count, "levels": [],
             "truncated_levels": [], "timed_out": False}

    level = []
    seeds = range(n_tokens) if seed_tokens is None else sorted(seed_tokens)
    prog = P.Progress(len(list(seeds)), "  mine/level1",
                      every=max(1, n_tokens // 4))
    for t in (range(n_tokens) if seed_tokens is None else sorted(seed_tokens)):
        if deadline is not None and deadline.check():
            stats["timed_out"] = True
            break
        sid, pos = db.initial_occurrences(t, occ_cap)
        prog.step()
        if len(sid) == 0:
            continue
        sup = support_set(sid)
        if len(sup) >= min_count:
            level.append({"tokens": (t,), "sid": sid, "pos": pos, "sids": sup})
    prog.done()
    stats["levels"].append(len(level))

    all_pats = []
    for depth in range(2, max_len + 1):
        if deadline is not None and deadline.check():
            stats["timed_out"] = True
            break
        nxt = []
        for pat in level:
            if deadline is not None and deadline.check():
                stats["timed_out"] = True
                break
            for t, (s, p) in extend(db, pat["sid"], pat["pos"], max_gap,
                                    n_tokens, occ_cap).items():
                sup = support_set(s)
                if len(sup) < min_count:
                    continue
                nxt.append({"tokens": pat["tokens"] + (t,), "sid": s, "pos": p,
                            "sids": sup})
            # closure: a parent whose support equals a child's carries no extra
            # information and is dropped (§2.3 "closed")
            if depth - 1 >= min_len:
                child_sups = [len(c["sids"]) for c in nxt
                              if c["tokens"][:-1] == pat["tokens"]]
                if not any(cs == len(pat["sids"]) for cs in child_sups):
                    all_pats.append({"tokens": pat["tokens"],
                                     "support": len(pat["sids"]),
                                     "sids": pat["sids"]})
        if len(nxt) > max_candidates_per_level:
            nxt.sort(key=lambda c: -len(c["sids"]))
            nxt = nxt[:max_candidates_per_level]
            stats["truncated_levels"].append(depth)
        stats["levels"].append(len(nxt))
        level = nxt
        if not level:
            break

    for pat in level:                       # deepest level is closed by construction
        if len(pat["tokens"]) >= min_len:
            all_pats.append({"tokens": pat["tokens"], "support": len(pat["sids"]),
                             "sids": pat["sids"]})
    return all_pats, stats


def presence(db: SequenceDB, pattern: tuple, max_gap: int,
             occ_cap: int = 128) -> set:
    """Sequence ids of `db` containing `pattern` as a gap-bounded subsequence.

    Walks the pattern with the same vectorised extension the miner uses, so
    matching a rule against a held-out set costs len(pattern) passes over an
    occurrence array rather than a scan per (sequence, rule) pair.
    """
    sid, pos = db.initial_occurrences(int(pattern[0]), occ_cap)
    if len(sid) == 0:
        return set()
    for t in pattern[1:]:
        cs, cp = [], []
        ends = db.ends[sid]
        for g in range(1, max_gap + 2):
            nxt = pos + g
            ok = (nxt < ends) & (db.big[np.minimum(nxt, len(db.big) - 1)] == t)
            if ok.any():
                cs.append(sid[ok]); cp.append(nxt[ok])
        if not cs:
            return set()
        s, p = _dedup(np.concatenate(cs), np.concatenate(cp))
        sid, pos = _cap(s.astype(np.int32), p.astype(np.int32), occ_cap)
    return support_set(sid)


def presence_matrix(seqs: list[np.ndarray], patterns: list[tuple], max_gap: int,
                    occ_cap: int = 128, label: str = "match",
                    deadline: P.Deadline | None = None) -> np.ndarray:
    """Boolean [n_seq x n_pattern] hit matrix, built pattern-wise via `presence`."""
    n_tok = int(max((int(t) for p in patterns for t in p), default=0)) + 1
    db = SequenceDB(seqs, n_tokens=max(n_tok, int(max(
        (int(s.max()) for s in seqs if len(s)), default=0)) + 1))
    out = np.zeros((len(seqs), len(patterns)), dtype=bool)
    prog = P.Progress(len(patterns), label, every=max(1, len(patterns) // 5))
    for j, pat in enumerate(patterns):
        if deadline is not None and deadline.check():
            P.log(f"{label}: stopped at pattern {j}/{len(patterns)}")
            break
        hit = presence(db, pat, max_gap, occ_cap)
        if hit:
            out[np.fromiter(hit, dtype=np.int64, count=len(hit)), j] = True
        prog.step()
    prog.done()
    return out


def contains(seq: np.ndarray, pattern: tuple, max_gap: int) -> bool:
    """Does `seq` contain `pattern` as a gap-bounded subsequence?"""
    pos = np.flatnonzero(seq == pattern[0])
    if len(pos) == 0:
        return False
    for t in pattern[1:]:
        nxt = []
        for p in pos:
            hi = min(p + max_gap + 2, len(seq))
            w = np.flatnonzero(seq[p + 1:hi] == t)
            if len(w):
                nxt.append(p + 1 + w[0])
        if not nxt:
            return False
        pos = np.unique(nxt)
    return True


def contains_matrix(seqs: list[np.ndarray], patterns: list[tuple],
                    max_gap: int, label: str = "match") -> np.ndarray:
    """Boolean [n_seq x n_pattern] hit matrix."""
    out = np.zeros((len(seqs), len(patterns)), dtype=bool)
    prog = P.Progress(len(seqs), label, every=max(1, len(seqs) // 4))
    for i, s in enumerate(seqs):
        for j, p in enumerate(patterns):
            out[i, j] = contains(s, p, max_gap)
        prog.step()
    prog.done()
    return out
