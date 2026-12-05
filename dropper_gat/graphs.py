"""Build Directed API Call Graphs (DACG) and a PyTorch Geometric dataset.

Realises the dissertation's formal DACG definition (3.1.5) with THREE edge rules
plus dropper-TTP node features (3.1.4), in a DUAL form:

  * numeric node/edge features  -> consumed by the GAT (method 3.1)
  * discrete node/edge labels    -> consumed by template synthesis (method 3.2,
                                     frequent-subgraph mining needs labels)

Node = unique API in the sample.
Node numeric features (17): category one-hot(7) + access one-hot(3) +
    log1p(freq)(1) + TTP(6: exec_alloc, inject, spawn, persistence, network,
    system-resource fraction).
Edge rules:
  (1) temporal  : API_i -> API_{i+1} within one process
  (2) data-flow : a value returned by one call (handle/address) is later used as
                  an argument of another call -> edge regardless of time
  (3) cross-proc: parent spawn-call -> child entry API, and injection call ->
                  entry API of the target process
Edge numeric features (4): [log1p(weight), onehot(edge_type:temporal/dataflow/crossproc)].
The edge TYPE is also exposed as a discrete label for method 3.2.
"""
import math
import pickle
import numpy as np

# ----- API taxonomy -------------------------------------------------------
CATEGORIES = ["filesystem", "registry", "process", "memory", "network", "crypto", "other"]
CAT_INDEX = {c: i for i, c in enumerate(CATEGORIES)}
EDGE_TYPES = ["temporal", "dataflow", "crossproc"]
EDGE_TYPE_INDEX = {t: i for i, t in enumerate(EDGE_TYPES)}
TTP_TAGS = ["exec_alloc", "inject", "spawn", "persistence", "network"]

_CAT_ALIAS = {
    "file": "filesystem", "filesystem": "filesystem",
    "registry": "registry", "reg": "registry",
    "process": "process", "threading": "process", "thread": "process",
    "synchronization": "process", "system": "process", "services": "process",
    "memory": "memory",
    "network": "network", "socket": "network", "internet": "network", "http": "network",
    "crypto": "crypto", "certificate": "crypto",
}
_PREFIX_RULES = [
    ("Reg", "registry"),
    ("VirtualAlloc", "memory"), ("VirtualProtect", "memory"),
    ("WriteProcessMemory", "memory"), ("ReadProcessMemory", "memory"),
    ("NtAllocate", "memory"), ("MapViewOfFile", "memory"), ("NtMapView", "memory"),
    ("CreateRemoteThread", "process"), ("CreateThread", "process"),
    ("CreateProcess", "process"), ("OpenProcess", "process"),
    ("ShellExecute", "process"), ("WinExec", "process"),
    ("CreateFile", "filesystem"), ("WriteFile", "filesystem"),
    ("ReadFile", "filesystem"), ("DeleteFile", "filesystem"),
    ("CopyFile", "filesystem"), ("MoveFile", "filesystem"),
    ("Internet", "network"), ("HttpSend", "network"), ("HttpOpen", "network"),
    ("WSA", "network"), ("connect", "network"), ("send", "network"),
    ("URLDownload", "network"), ("DnsQuery", "network"),
    ("Crypt", "crypto"), ("BCrypt", "crypto"), ("NCrypt", "crypto"),
    ("LoadLibrary", "process"), ("GetProcAddress", "process"),
]


def categorize(api, raw_cat=""):
    rc = (raw_cat or "").strip().lower()
    if rc in _CAT_ALIAS:
        return _CAT_ALIAS[rc]
    for prefix, cat in _PREFIX_RULES:
        if api.startswith(prefix):
            return cat
    return "other"


def access_type(api):
    a = api.lower()
    if any(k in a for k in ("write", "set", "create", "delete", "send", "alloc")):
        return [0.0, 1.0, 0.0]
    if any(k in a for k in ("read", "get", "query", "open", "recv", "enum")):
        return [1.0, 0.0, 0.0]
    if any(k in a for k in ("exec", "createremotethread", "createprocess", "loadlibrary", "callfunction")):
        return [0.0, 0.0, 1.0]
    return [0.0, 0.0, 0.0]


def build_vocab(samples, train_idx):
    apis = set()
    for i in train_idx:
        s = samples[i]
        cached = s.get("_fi_apis")
        if cached is not None:
            apis.update(cached)
            continue
        for proc in s["processes"]:
            for c in proc:
                apis.add(c["api"])
    return {a: i + 1 for i, a in enumerate(sorted(apis))}  # 0 = <unk>


def _get(c, key, default):
    """Backward-compatible getter (old pickles lack the enriched keys)."""
    return c.get(key, default) if isinstance(c, dict) else default


def _accumulate(sample):
    """Single pass over the sample: node stats + three edge dictionaries."""
    if sample.get("_fi_dropped"):
        # precompute_fold_invariants(drop_traces=True) freed the raw calls. Any
        # consumer that reaches here wants something the cache does not hold, and
        # would otherwise silently get an EMPTY graph and plausible-looking
        # garbage. Fail instead.
        raise RuntimeError(
            "raw call traces were freed by --precache, but _accumulate() was "
            "called for something the fold-invariant cache does not cover "
            f"(sha256={sample.get('sha256','?')}). Re-run against the full "
            "samples pickle, or extend precompute_fold_invariants().")
    freq = {}
    ttp = {}                     # api -> {tag: count}, plus '_sys','_tot'
    temporal = {}                # (a,b) -> count
    dataflow = {}                # (a,b) -> count
    crossproc = {}               # (a,b) -> count

    proc_entry = {}              # pid -> entry api
    proc_spawn = {}              # pid -> last spawn-call api in that process
    proc_inject = []             # list of (pid, api) injection points

    for proc in sample["processes"]:
        if not proc:
            continue
        pid = _get(proc[0], "pid", 0)
        proc_entry.setdefault(pid, proc[0]["api"])
        prev = None
        producer = {}            # token -> api that produced it (per process)
        for c in proc:
            api = c["api"]
            freq[api] = freq.get(api, 0) + 1
            d = ttp.setdefault(api, {"_sys": 0, "_tot": 0})
            d["_tot"] += 1
            if _get(c, "sys_res", False):
                d["_sys"] += 1
            for tag in _get(c, "ttp", []):
                d[tag] = d.get(tag, 0) + 1
            # rule 1: temporal
            if prev is not None and prev != api:
                temporal[(prev, api)] = temporal.get((prev, api), 0) + 1
            # rule 2: data-flow (consume tokens produced earlier in this process)
            for tok in _get(c, "arg_toks", ()):  # set/iterable
                pa = producer.get(tok)
                if pa is not None and pa != api:
                    dataflow[(pa, api)] = dataflow.get((pa, api), 0) + 1
            rt = _get(c, "ret_tok", "")
            if rt:
                producer[rt] = api
            # collect cross-process anchors
            if api in ("CreateProcessInternalW", "CreateProcessW", "CreateProcessA",
                       "NtCreateUserProcess", "ShellExecuteExW", "ShellExecuteW", "WinExec") \
                    or "spawn" in _get(c, "ttp", []):
                proc_spawn[pid] = api
            if "inject" in _get(c, "ttp", []):
                proc_inject.append((pid, api))
            prev = api

    # rule 3: cross-process edges
    pids = list(proc_entry.keys())
    # parent -> child via spawn
    for proc in sample["processes"]:
        if not proc:
            continue
        cpid = _get(proc[0], "pid", 0)
        ppid = _get(proc[0], "ppid", 0)
        if ppid and ppid in proc_entry and ppid != cpid:
            spawn_api = proc_spawn.get(ppid)
            if spawn_api:
                e = (spawn_api, proc_entry[cpid])
                crossproc[e] = crossproc.get(e, 0) + 1
    # injection -> entry api of other processes
    for ipid, iapi in proc_inject:
        for opid in pids:
            if opid != ipid:
                e = (iapi, proc_entry[opid])
                crossproc[e] = crossproc.get(e, 0) + 1

    return freq, ttp, temporal, dataflow, crossproc


def _graph_parts(sample):
    """The part of `sample_to_graph` that does NOT depend on the fold vocab.

    Split out so it can be computed once per sample instead of once per
    (seed, fold, model). Returns (x, node_api_names, edge_index, edge_attr);
    only `api_idx` in `sample_to_graph` depends on the vocab, and it is a plain
    lookup over `node_api_names`. Caching therefore cannot change any number —
    see `precompute_fold_invariants`.
    """
    freq, ttp, temporal, dataflow, crossproc = _accumulate(sample)
    nodes = sorted(freq.keys())
    nidx = {a: i for i, a in enumerate(nodes)}

    x = []
    for a in nodes:
        cat_oh = [0.0] * len(CATEGORIES)
        cat_oh[CAT_INDEX[categorize(a)]] = 1.0
        d = ttp.get(a, {})
        tot = max(1, d.get("_tot", 1))
        ttp_feat = [math.log1p(d.get(t, 0)) for t in TTP_TAGS] + [d.get("_sys", 0) / tot]
        x.append(cat_oh + access_type(a) + [math.log1p(freq[a])] + ttp_feat)

    src, dst, eattr = [], [], []

    def add(edges, etype):
        ti = EDGE_TYPE_INDEX[etype]
        oh = [0.0] * len(EDGE_TYPES); oh[ti] = 1.0
        for (a, b), w in edges.items():
            if a in nidx and b in nidx:
                src.append(nidx[a]); dst.append(nidx[b])
                eattr.append([math.log1p(w)] + oh)

    add(temporal, "temporal")
    add(dataflow, "dataflow")
    add(crossproc, "crossproc")
    if not src:
        src, dst, eattr = [0], [0], [[0.0, 1.0, 0.0, 0.0]]
    return (np.asarray(x, dtype=np.float32),
            nodes,
            np.asarray([src, dst], dtype=np.int64),
            np.asarray(eattr, dtype=np.float32))


def sample_to_graph(sample, vocab):
    """Numeric DACG for the GAT/GCN: (x[17], api_idx, edge_index, edge_attr[4])."""
    parts = sample.get("_fi_graph")
    if parts is None:
        parts = _graph_parts(sample)
    x, nodes, edge_index, edge_attr = parts
    api_idx = np.fromiter((vocab.get(a, 0) for a in nodes),
                          dtype=np.int64, count=len(nodes))
    return x, api_idx, edge_index, edge_attr


def precompute_fold_invariants(samples, ngram_n=2, lstm_max_len=512,
                               template_label="category",
                               drop_traces=False, verbose=True):
    """Compute, once per sample, everything that does not depend on the fold.

    Rebuilt per (seed, fold, model) otherwise: the DACG node/edge arrays, the
    n-gram count dicts, and the LSTM API-name sequence. Each walks the full call
    trace — 4 passes per fold, ~100 over a 25-fold run — while none of them
    depends on the training fold. Only three things do, and all three stay
    per-fold: the GNN vocab, the DictVectorizer fit, and the LSTM vocab.

    This is memoisation, not a change of method: the cached values are exactly
    what the uncached path recomputes. Verified by reproducing `runs/results_full/`
    bit-for-bit on GCN/RF/LSTM (the GAT is nondeterministic on CPU by design —
    see `_set_seed`).

    `drop_traces=True` additionally frees `processes` afterwards, which is what
    holds ~30 GB resident. Only safe once every consumer reads the cache, i.e.
    for comparison/ablation runs. Anything needing raw calls must run without it.
    """
    from . import baselines
    n_dropped = 0
    for s in samples:
        s["_fi_graph"] = _graph_parts(s)
        s["_fi_tgraph"] = (template_label,
                           sample_to_template_graph(s, node_label=template_label))
        s["_fi_apis"] = {c["api"] for proc in s["processes"] for c in proc}
        uni, bi = baselines.sample_ngram_counts(s, ngram_n)
        d = {f"1:{k}": v for k, v in uni.items()}
        d.update({f"2:{a}>{b}": v for (a, b), v in bi.items()})
        s["_fi_ngram"] = (ngram_n, d)
        names = []
        for proc in s["processes"]:
            for c in proc:
                names.append(c["api"])
                if len(names) >= lstm_max_len:
                    break
            if len(names) >= lstm_max_len:
                break
        s["_fi_seq"] = (lstm_max_len, names)
        if drop_traces:
            s["processes"] = []
            s["_fi_dropped"] = True      # makes _accumulate() fail loudly, not silently
            n_dropped += 1
    if verbose:
        print(f"[precache] fold-invariants for {len(samples)} samples"
              + (f"; raw traces freed for {n_dropped}" if drop_traces else ""),
              flush=True)


def sample_to_template_graph(sample, node_label="category"):
    """Discrete-labelled DACG for method 3.2 (frequent-subgraph / gSpan mining).

    node_label: 'category' (compact, recommended for templates) or 'api'.
    Returns {nodes, node_label_id, edges:[(src,dst,edge_type_id)]}.
    """
    cached = sample.get("_fi_tgraph")
    if cached is not None and cached[0] == node_label:
        return cached[1]
    freq, ttp, temporal, dataflow, crossproc = _accumulate(sample)
    nodes = sorted(freq.keys())
    nidx = {a: i for i, a in enumerate(nodes)}
    if node_label == "api":
        node_label_id = list(range(len(nodes)))  # unique per api name
        labels = nodes
    else:
        labels = [categorize(a) for a in nodes]
        node_label_id = [CAT_INDEX[c] for c in labels]
    edges = []
    for edict, et in ((temporal, "temporal"), (dataflow, "dataflow"), (crossproc, "crossproc")):
        ti = EDGE_TYPE_INDEX[et]
        for (a, b), _w in edict.items():
            if a in nidx and b in nidx:
                edges.append((nidx[a], nidx[b], ti))
    return {"nodes": nodes, "labels": labels, "node_label_id": node_label_id, "edges": edges}


NODE_FEATURE_DIM = len(CATEGORIES) + 3 + 1 + len(TTP_TAGS) + 1  # 17
EDGE_FEATURE_DIM = 1 + len(EDGE_TYPES)                          # 4


def make_pyg_dataset(samples, vocab, label_map):
    import torch
    from torch_geometric.data import Data
    import pandas as pd

    data_list, rows = [], []
    for s in samples:
        x, api_idx, edge_index, edge_attr = sample_to_graph(s, vocab)
        y = label_map[s["label"]]
        d = Data(x=torch.from_numpy(x),
                 edge_index=torch.from_numpy(edge_index),
                 edge_attr=torch.from_numpy(edge_attr),
                 y=torch.tensor([y], dtype=torch.long))
        d.api_idx = torch.from_numpy(api_idx)
        data_list.append(d)
        rows.append({"sha256": s["sha256"], "label": s["label"],
                     "family": s["family"], "first_seen": s["first_seen"], "y": y})
    return data_list, pd.DataFrame(rows)


def default_label_map(binary=True):
    if binary:
        return {"dropper": 1, "malware_other": 0, "benign": 0}
    return {"benign": 0, "dropper": 1, "malware_other": 2}


def load_samples(pkl_path):
    with open(pkl_path, "rb") as fh:
        return pickle.load(fh)
