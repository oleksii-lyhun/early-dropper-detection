"""Method B' — TrustNet-S (SPEC Amendment 10): SPRT eviction + peer-consensus.

Two measured failures of TrustNet-R this addresses, each with the construction
that answers it:

  * `b_abl1` proved the family scenario detects compromise EXACTLY 0.0000 because
    the only evidence channel — labelled decoys — is drawn from the
    family-disjoint validation slice (D-6). A narrow family shard's novelty
    filter then abstains on every decoy (disjoint families look out-of-
    distribution), so the node is never probed. The repair is a SECOND evidence
    channel that needs no out-of-shard labels: leave-one-out PEER CONSENSUS. On
    any sample a quorum of OTHER non-abstaining nodes agree on, each node's
    agreement with that consensus is a Bernoulli observation. A compromised node
    (which inverts p -> 1-p) disagrees with the honest majority and accrues
    evidence against itself — without anyone knowing the true label.

  * Amendment 9 proved the three halves of C-B1 are mutually unreachable because
    a SINGLE tau_min threshold fuses detection speed to false eviction. The
    repair is a sequential probability ratio test (Wald): the honest/compromised
    decision has its false-eviction rate (alpha) and miss rate (beta) set
    SEPARATELY, and its expected sample size (ASN) is reported rather than being
    a coupled second bar.

Aggregation (trust-weighted mean over non-evicted nodes) and the Beta reputation
used as the aggregation WEIGHT are unchanged from TrustNet-R; only the eviction
DECISION changes from the tau_min rule to the SPRT.
"""
from __future__ import annotations

import numpy as np

from src.method_b_trustnet import trustnet as T

# --- frozen SPRT design (Amendment 10, alpha = 0.05) ---------------------------
# Per-observation "the node voted correctly / agreed with consensus":
#   P(correct | honest)      = P0   (conservative — honest nodes are imperfect)
#   P(correct | compromised) = P1   (an inverting node is usually wrong)
SPRT_P0 = 0.70
SPRT_P1 = 0.35
SPRT_ALPHA = 0.05          # false-eviction rate (decide compromised | honest)
SPRT_BETA = 0.10           # miss rate (decide honest | compromised) -> power 0.90
# Wald boundaries on the cumulative log-likelihood ratio toward "compromised".
_A_UP = float(np.log((1.0 - SPRT_BETA) / SPRT_ALPHA))     # >= -> evict
_B_LO = float(np.log(SPRT_BETA / (1.0 - SPRT_ALPHA)))     # <= -> clear
_INC_CORRECT = float(np.log(SPRT_P1 / SPRT_P0))                       # < 0
_INC_WRONG = float(np.log((1.0 - SPRT_P1) / (1.0 - SPRT_P0)))        # > 0

# peer-consensus channel
QUORUM = 2                 # min OTHER non-abstaining nodes to form a consensus
AGREE = 0.75              # min fraction of them that must agree


def _sprt_step(llr: float, decided: int, correct: bool) -> tuple[float, int]:
    """Advance one node's SPRT by one observation. decided: 0 undecided,
    +1 compromised (evict), -1 honest (clear). Absorbing once decided."""
    if decided != 0:
        return llr, decided
    llr += _INC_CORRECT if correct else _INC_WRONG
    if llr >= _A_UP:
        return llr, +1
    if llr <= _B_LO:
        return llr, -1
    return llr, 0


def _binary_votes(nodes, X, idx):
    """[n_node x n_item] arrays: p (nan where abstain) and a voted mask."""
    n = len(idx)
    P = np.full((len(nodes), n), np.nan)
    for r, nd in enumerate(nodes):
        if nd.clf is None:
            continue
        p, abst = nd.vote(X[idx], idx)
        P[r] = np.where(abst, np.nan, p)
    return P


def run_round_s(nodes, X, y, families, test_idx, decoy_idx, scenario,
                peer_pool_idx=None):
    """One TrustNet-S round. Evidence order per node: its in-shard labelled
    decoys first (ground truth), then leave-one-out peer-consensus items, each
    fed to the node's SPRT. Sets nd.evicted from the SPRT decision. Returns
    (scores, unknown, taus) with the same shape as trustnet.run_round, plus it
    records nd.sprt_llr / nd.sprt_decided / nd.sprt_nobs for reporting ASN."""
    for nd in nodes:
        nd.sprt_llr, nd.sprt_decided, nd.sprt_nobs = 0.0, 0, 0

    # --- channel 1: in-shard labelled decoys (truth) -------------------------
    # Also drives the Beta reputation used as the aggregation weight, exactly as
    # TrustNet-R: abstentions never move trust (defect 2 stays fixed).
    for j, nd in enumerate(nodes):
        if nd.clf is None:
            continue
        keep = decoy_idx
        if scenario == "family":
            keep = np.asarray([i for i in decoy_idx if families[i] in nd.families])
        if len(keep) == 0:
            continue
        p, abst = nd.vote(X[keep], keep)
        voted = ~abst & ~np.isnan(p)
        for pos in np.flatnonzero(voted):
            correct = int(p[pos] >= 0.5) == int(y[keep[pos]])
            nd.alpha += float(correct)
            nd.beta += float(not correct)
            nd.sprt_llr, nd.sprt_decided = _sprt_step(nd.sprt_llr, nd.sprt_decided, correct)
            nd.sprt_nobs += 1

    # --- channel 2: leave-one-out peer consensus (no labels) -----------------
    # Pool defaults to test + decoys: the widest set of behaviours on which
    # several nodes may co-vote. This is the channel that gives family shards
    # any evidence at all, since their labelled decoys are all out-of-family.
    if peer_pool_idx is None:
        peer_pool_idx = np.unique(np.concatenate([np.asarray(test_idx),
                                                  np.asarray(decoy_idx)]))
    P = _binary_votes(nodes, X, peer_pool_idx)          # [n_node x n_item]
    hard = (P >= 0.5).astype(float)
    hard[np.isnan(P)] = np.nan
    for col in range(P.shape[1]):
        voters = np.flatnonzero(~np.isnan(P[:, col]))
        if len(voters) < QUORUM + 1:                    # need >=1 judged + quorum peers
            continue
        for j in voters:
            peers = voters[voters != j]
            if len(peers) < QUORUM:
                continue
            votes = hard[peers, col]
            frac1 = float(votes.mean())
            cons = 1 if frac1 >= 0.5 else 0
            agreement = frac1 if cons == 1 else 1.0 - frac1
            if agreement < AGREE:                       # peers not decisive -> skip
                continue
            nd = nodes[j]
            correct = int(hard[j, col]) == cons
            nd.sprt_llr, nd.sprt_decided = _sprt_step(nd.sprt_llr, nd.sprt_decided, correct)
            nd.sprt_nobs += 1

    # --- eviction from the SPRT decision -------------------------------------
    for nd in nodes:
        nd.evicted = bool(getattr(nd, "sprt_decided", 0) == +1)

    # --- aggregate on the test fold (unchanged: trust-weighted mean) ---------
    active = [nd for nd in nodes if not nd.evicted and nd.clf is not None]
    n = len(test_idx)
    if not active:
        return np.full(n, np.nan), np.ones(n, dtype=bool), np.array([nd.tau for nd in nodes])
    Pt = np.full((len(active), n), np.nan)
    for r, nd in enumerate(active):
        p, _ab = nd.vote(X[test_idx], test_idx)
        Pt[r] = p
    W = np.array([nd.tau for nd in active])[:, None] * np.ones((1, n))
    W = np.where(np.isnan(Pt), 0.0, W)
    num = np.nansum(np.where(np.isnan(Pt), 0.0, Pt) * W, axis=0)
    den = W.sum(axis=0)
    unknown = den == 0
    scores = np.where(unknown, np.nan, num / np.maximum(den, 1e-12))
    return scores, unknown, np.array([nd.tau for nd in nodes])


def own_shard_holdout_abstention(node_cls, X, y, families, shard_idx, seed,
                                 alpha_eta,
                                 holdout_frac=0.10, min_holdout=5, rng=None):
    """C-B'4 (rewritten): abstention of an honest node on a held-out slice of its
    OWN shard. The original C-B4 measured abstention on the node's own families
    in the TEST fold, which family-disjoint CV empties by construction (NaN on
    v3). Here we carve a holdout from the shard BEFORE fitting, fit on the rest,
    and measure how often the node's novelty filter abstains on that holdout —
    the honest reading of 'does the node reject its own distribution'."""
    rng = rng or np.random.default_rng(seed)
    sh = np.asarray(shard_idx)
    if len(sh) < min_holdout * 2:
        return np.nan
    perm = rng.permutation(len(sh))
    n_hold = max(min_holdout, int(round(holdout_frac * len(sh))))
    hold, keep = sh[perm[:n_hold]], sh[perm[n_hold:]]
    if len(np.unique(y[keep])) < 2:
        return np.nan
    nd = node_cls(0, keep, {families[i] for i in keep}, alpha_eta=alpha_eta)
    nd.fit(X, y, seed=seed)
    if nd.clf is None:
        return np.nan
    _p, abst = nd.vote(X[hold], hold)
    return float(abst.mean())
