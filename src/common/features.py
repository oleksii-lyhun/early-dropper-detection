"""§2.2 token vocabulary — (API category, argument predicate).

STATUS: vocabulary frozen here; EXTRACTION IS BLOCKED. See Q-A1 in
`specs/QUESTIONS_v1.md`.

Why blocked. Neither existing cache carries what a §2.2 token stream needs:

  * `data/samples_full.pkl` (6.5 GB) — `parse_reports._norm_call` keeps the API
    name and a few derived booleans (`prot_exec`, `target_other_proc`,
    `sys_res`, `obj_type`) and DISCARDS the raw argument strings. So PATH_TEMP,
    EXT_DLL, NET_RAW_IP etc. cannot be recovered from it.
  * `data/samples_v2.pkl` (63 MB) — `parse_reports_v2` DOES normalise paths,
    extensions and network endpoints, but stores them as per-sample ENTITY
    dictionaries and aggregated `act_edges`/`prov_edges` count multisets. Call
    ORDER is not preserved, and §2.2 rules are ordered chains with a gap bound.

So Method A needs a third parse pass over the 2004 CAPE JSONs, reusing
`parse_reports_v2.norm_path` for path canonicalisation so the predicates agree
with the entities already used in 2A.2. Cost estimate and the decision on where
the output lives are in QUESTIONS_v1.md.

Method C (§4.2) is NOT blocked: window n-grams need only ordered API names,
which `samples_full.pkl` has. Only the §4.4 ablation "window features =
n-grams ± Method A predicates" depends on this module.
"""
from __future__ import annotations

# API categories — reused verbatim from `dropper_gat.graphs.CATEGORIES` so
# tokens stay comparable with the DACG node categories of the n=2004 run.
CATEGORIES = ("filesystem", "registry", "process", "memory", "network", "crypto", "other")

# §2.2 argument predicates. Indices 0..25 are the frozen v1 vocabulary and MUST
# NOT be reordered: cached token streams store predicate codes as indices into
# this tuple. SPEC v2 §1 (improvement round, amended before the first A″ run)
# appends two predicates at the END so every existing code keeps its meaning:
#   PATH_APPDATA  — split out of PATH_USERPROFILE (appdata\roaming vs the rest
#                   of the user profile);
#   SIZE_GE_64K   — file write of >= 64 KiB (binned size predicate).
PREDICATES = (
    "PATH_TEMP", "PATH_SYSTEM32", "PATH_STARTUP", "PATH_USERPROFILE", "PATH_PROGRAMDATA",
    "EXT_EXE", "EXT_DLL", "EXT_SCRIPT",
    "REG_RUNKEY", "REG_SERVICE", "REG_POLICY",
    "NET_HTTP", "NET_HTTPS", "NET_RAW_IP", "NET_DNS",
    "PROC_CREATE", "PROC_CREATE_SUSPENDED", "PROC_OPEN_FOREIGN",
    "MEM_ALLOC_RWX", "MEM_WRITE_FOREIGN", "THREAD_REMOTE",
    "FILE_WRITE_PE", "SVC_CREATE", "TASK_CREATE", "CRYPTO_API",
    "NONE",
    "PATH_APPDATA", "SIZE_GE_64K",
)
PREDICATE_CAP = 32

# Rule shape (§2.2): chains of 2..5 tokens with a gap bound of 5.
RULE_MIN_LEN, RULE_MAX_LEN, MAX_GAP = 2, 5, 5

assert len(PREDICATES) <= PREDICATE_CAP, "predicate vocabulary exceeds the §2.2 cap"
assert len(set(PREDICATES)) == len(PREDICATES), "duplicate predicate"


def token_id(category: str, predicate: str) -> int:
    """Stable integer id for a (category, predicate) token.

    Stable across runs and machines — mined rule libraries are compared between
    folds and archived to `rules_library.json`, so a salted or order-dependent
    id would make an archived library unreadable by a later run.
    """
    if category not in CATEGORIES:
        raise ValueError(f"unknown category {category!r}")
    if predicate not in PREDICATES:
        raise ValueError(f"unknown predicate {predicate!r}")
    return CATEGORIES.index(category) * len(PREDICATES) + PREDICATES.index(predicate)


def token_name(tid: int) -> str:
    c, p = divmod(int(tid), len(PREDICATES))
    return f"{CATEGORIES[c]}:{PREDICATES[p]}"


VOCAB_SIZE = len(CATEGORIES) * len(PREDICATES)


def extract_token_stream(*_args, **_kwargs):
    """Ordered §2.2 token stream for one sample. NOT IMPLEMENTED — blocked.

    Unblocking requires the Q-A1 decision (re-parse the CAPE JSONs into an
    ordered per-call stream) and the Q-A2 answer on the predicate vocabulary.
    Raising rather than returning a degraded stream is deliberate: a silent
    fallback to API-name-only tokens would make Method A's headline result
    indistinguishable from its own A-abl2 ablation.
    """
    raise NotImplementedError(
        "§2.2 token extraction is blocked on Q-A1 (source of ordered argument "
        "data) and Q-A2 (predicate vocabulary). See specs/QUESTIONS_v1.md.")
