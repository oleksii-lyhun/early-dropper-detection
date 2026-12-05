"""STATIC-feature baseline for the H2 comparison (EMBER-style, real impl).

The H2 thesis (docs/plans/Experiment_Plan_prevalence_H2.md Sec. 2) is that the BEHAVIORAL
detector degrades LESS under obfuscation than a STATIC one. That needs a real
static baseline computed from the PE BYTES, not the sandbox trace.

Why this is a fair static baseline even with zero PE-parsing deps: the headline
features here are the byte histogram and the byte-entropy histogram. Packing
flattens both toward uniform/high-entropy — so a static model keyed on them is
EXPECTED to fall apart under obfuscation, which is exactly the contrast H2
measures. PE-structural features (via optional `lief`) add signal but are not
required for the thesis.

  * Same classifier family as the behavioral RF (RandomForest, balanced) so the
    comparison isolates FEATURE TYPE (static bytes vs runtime behavior), not the
    model.
  * Refuses to fabricate: if a sample's raw bytes can't be resolved it errors with
    instructions, rather than returning a vector that pretends to be static.

Raw-byte resolution (a sample dict has only sha256, not bytes):
  search roots come from --pe-dirs / env H2_PE_DIRS / default below. For each
  sha256 we try, in order:
    <root>/<sha256>            (plain file, any/no extension)
    <root>/<sha256>.exe|.dll|.bin
    <root>/<sha256>.zip        (MalwareBazaar AES zip, password 'infected', needs pyzipper)
  Obf twins from h2_pairing are plain .exe; benign are plain; quarantined malware
  are AES zips.
"""
import argparse
import math
import os

import numpy as np

DEFAULT_PE_DIRS = ["obf_twins", "benign_files", "samples"]
ZIP_PASSWORD = b"infected"

# ------------------------------ raw-byte features (numpy only) ------------------------------

def byte_histogram(data):
    """Normalized count of each byte value. 256 dims. Flattens under packing."""
    if not data:
        return np.zeros(256, dtype=np.float64)
    h = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256).astype(np.float64)
    return h / h.sum()


def _entropy(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log2(p)).sum())  # 0..8 bits


def byte_entropy_histogram(data, window=2048, step=1024, ebins=16, vbins=16):
    """EMBER-style 2D (window-entropy x byte-high-nibble) histogram, flattened.

    Sliding window over the file; per window compute Shannon entropy and the
    distribution of byte high-nibbles; accumulate into an (ebins x vbins) grid.
    256 dims by default. Packing pushes mass into the high-entropy rows.
    """
    out = np.zeros((ebins, vbins), dtype=np.float64)
    if len(data) < 1:
        return out.ravel()
    arr = np.frombuffer(data, dtype=np.uint8)
    if len(arr) <= window:
        windows = [arr]
    else:
        starts = range(0, len(arr) - window + 1, step)
        windows = (arr[s:s + window] for s in starts)
    n = 0
    for w in windows:
        counts = np.bincount(w, minlength=256).astype(np.float64)
        H = _entropy(counts)                       # 0..8
        e_idx = min(ebins - 1, int(H / 8.0 * ebins))
        high = np.bincount(w >> 4, minlength=vbins).astype(np.float64)
        s = high.sum()
        if s > 0:
            out[e_idx] += high / s
        n += 1
    if n:
        out /= n
    return out.ravel()


def string_features(data):
    """Compact printable-string stats (EMBER 'strings' spirit). ~8 dims."""
    if not data:
        return np.zeros(8, dtype=np.float64)
    arr = np.frombuffer(data, dtype=np.uint8)
    printable = (arr >= 0x20) & (arr < 0x7f)
    frac_printable = float(printable.mean())
    # contiguous printable runs >= 5
    runs, cur, lengths = 0, 0, []
    for p in printable:
        if p:
            cur += 1
        else:
            if cur >= 5:
                runs += 1; lengths.append(cur)
            cur = 0
    if cur >= 5:
        runs += 1; lengths.append(cur)
    avg_len = float(np.mean(lengths)) if lengths else 0.0
    # distribution entropy of printable chars (low for packed = few distinct strings)
    pc = arr[printable]
    str_entropy = _entropy(np.bincount(pc, minlength=256).astype(np.float64)) if pc.size else 0.0
    nul_frac = float((arr == 0).mean())
    n_mz = float(np.frombuffer(data, dtype=np.uint8).tobytes().count(b"MZ"))
    n_http = float(data.count(b"http"))
    return np.array([frac_printable, runs / max(1, len(data) / 1000),
                     avg_len, str_entropy, nul_frac,
                     math.log1p(n_mz), math.log1p(n_http), 0.0], dtype=np.float64)


def general_features(data):
    """Size + whole-file entropy. 2 dims."""
    if not data:
        return np.zeros(2, dtype=np.float64)
    arr = np.frombuffer(data, dtype=np.uint8)
    H = _entropy(np.bincount(arr, minlength=256).astype(np.float64))
    return np.array([math.log1p(len(data)), H], dtype=np.float64)


def pe_features(data):
    """Optional PE-structural block via lief. 16 dims, all zero if lief absent.

    Kept fixed-length so train/test vectors stay consistent whether or not lief
    is installed.
    """
    vec = np.zeros(16, dtype=np.float64)
    if os.environ.get("H2_NO_LIEF"):
        # Escape hatch for split featurization: when the cache is built on the
        # machine that holds the binaries, the two hosts may carry different lief
        # builds, and lief is the only version-sensitive part of the vector. Set
        # this on BOTH sides to fall back to a byte-only vector that is identical
        # everywhere. Costs the 16 PE-structural dims; disclose when used.
        return vec
    try:
        import lief  # noqa
    except Exception:  # noqa: BLE001
        return vec
    try:
        b = lief.PE.parse(list(data))
        if b is None:
            return vec
        vec[0] = len(b.sections)
        vec[1] = len(b.imports) if hasattr(b, "imports") else 0
        ent = [s.entropy for s in b.sections] or [0.0]
        vec[2] = float(np.mean(ent)); vec[3] = float(np.max(ent)); vec[4] = float(np.min(ent))
        vec[5] = float(b.has_tls); vec[6] = float(b.has_resources)
        vec[7] = float(b.optional_header.sizeof_code)
        vec[8] = float(b.optional_header.sizeof_image)
        vec[9] = float(b.optional_header.addressof_entrypoint)
        vec[10] = float(len(b.dynamic_symbols)) if hasattr(b, "dynamic_symbols") else 0.0
        vec[11] = float(b.header.numberof_sections)
        named = [s.name for s in b.sections]
        vec[12] = float(sum(1 for nm in named if nm not in
                            (".text", ".data", ".rdata", ".rsrc", ".reloc", ".bss")))
        vec[13] = float(any("upx" in (nm or "").lower() for nm in named))
        vec[14] = float(b.optional_header.sizeof_headers)
        vec[15] = float(len(b.imported_functions)) if hasattr(b, "imported_functions") else 0.0
    except Exception:  # noqa: BLE001 — unparseable (e.g. heavily packed) -> leave zeros
        pass
    return vec


def featurize(data):
    """Full fixed-length static vector. 256+256+8+2+16 = 538 dims."""
    return np.concatenate([
        byte_histogram(data), byte_entropy_histogram(data),
        string_features(data), general_features(data), pe_features(data),
    ])


FEATURE_DIM = 256 + 256 + 8 + 2 + 16

# ------------------------------ raw-byte resolution ------------------------------

def _pe_dirs(pe_dirs=None):
    if pe_dirs:
        return list(pe_dirs)
    env = os.environ.get("H2_PE_DIRS")
    return env.split(os.pathsep) if env else list(DEFAULT_PE_DIRS)


def resolve_bytes(sha256, pe_dirs=None):
    """Return raw PE bytes for sha256, or None if not found in any root."""
    for root in _pe_dirs(pe_dirs):
        for ext in ("", ".exe", ".dll", ".bin"):
            p = os.path.join(root, sha256 + ext)
            if os.path.isfile(p):
                with open(p, "rb") as fh:
                    return fh.read()
        zp = os.path.join(root, sha256 + ".zip")
        if os.path.isfile(zp):
            data = _read_zip(zp)
            if data is not None:
                return data
    return None


def _read_zip(path):
    """Read the single member of a MalwareBazaar AES zip (password 'infected')."""
    try:
        import pyzipper
        with pyzipper.AESZipFile(path) as z:
            z.setpassword(ZIP_PASSWORD)
            return z.read(z.namelist()[0])
    except ImportError:
        # try external 7z as a fallback
        return _read_zip_7z(path)
    except Exception:  # noqa: BLE001
        return None


def _read_zip_7z(path):
    import shutil
    import subprocess
    sevenz = shutil.which("7z") or shutil.which("7za") or shutil.which("7zz")
    if not sevenz:
        return None
    try:
        r = subprocess.run([sevenz, "e", "-so", "-p" + ZIP_PASSWORD.decode(), path],
                           capture_output=True)
        return r.stdout if r.returncode == 0 and r.stdout else None
    except Exception:  # noqa: BLE001
        return None


def load_precomputed(path=None):
    """Optional sha256 -> vector table, from `H2_STATIC_CACHE` or `path`.

    The v3 corpus binaries (~40 GB) live on the CAPE host, not here, so the
    static baseline cannot resolve their bytes locally. This lets the SAME
    `featurize` run where the bytes are and ship only the vectors. It is a
    transport optimisation, not a different feature set — `--verify-against`
    exists to prove that, and any sha resolvable locally is still featurized
    from bytes so the two paths can be cross-checked.

    Format: .npz with `sha256` (U64 array) and `X` (n x FEATURE_DIM float64).
    """
    p = path or os.environ.get("H2_STATIC_CACHE")
    if not p:
        return {}
    z = np.load(p, allow_pickle=False)
    shas, X = z["sha256"], z["X"]
    if X.shape[1] != FEATURE_DIM:
        raise ValueError(f"{p}: vectors are {X.shape[1]}-dim, expected {FEATURE_DIM} "
                         "— the cache was built by a different featurizer")
    return {str(s): X[i] for i, s in enumerate(shas)}


class FeatureCache:
    """sha256 -> static vector, resolving bytes on demand. Raises on misses so the
    static baseline never silently fabricates features.

    A precomputed table (see `load_precomputed`) is consulted only AFTER local
    bytes fail, so wherever real bytes exist they win and the shipped vectors are
    never allowed to mask a local file.
    """

    def __init__(self, pe_dirs=None, precomputed=None):
        self.pe_dirs = pe_dirs
        self._cache = {}
        self.missing = []
        self.precomputed = (load_precomputed() if precomputed is None else precomputed)
        self.n_from_cache = 0

    def vector(self, sha256):
        if sha256 not in self._cache:
            data = resolve_bytes(sha256, self.pe_dirs)
            if data is not None:
                self._cache[sha256] = featurize(data)
            elif sha256 in self.precomputed:
                self._cache[sha256] = self.precomputed[sha256]
                self.n_from_cache += 1
            else:
                self.missing.append(sha256)
                self._cache[sha256] = None
        return self._cache[sha256]

    def matrix(self, samples):
        X = []
        for s in samples:
            v = self.vector(s["sha256"])
            X.append(v if v is not None else np.zeros(FEATURE_DIM))
        if self.missing:
            raise FileNotFoundError(
                f"static baseline: raw bytes not found for {len(self.missing)} "
                f"sample(s) (e.g. {self.missing[0]}). Populate PE dirs "
                f"({_pe_dirs(self.pe_dirs)}) with <sha256>(.exe/.dll/.bin) or AES "
                f"<sha256>.zip (needs pyzipper), set H2_PE_DIRS, or supply a "
                f"precomputed vector table via H2_STATIC_CACHE.")
        return np.asarray(X)


# ------------------------------ h2_eval interface ------------------------------

_DEFAULT_CACHE = None


def _cache():
    global _DEFAULT_CACHE
    if _DEFAULT_CACHE is None:
        _DEFAULT_CACHE = FeatureCache()
    return _DEFAULT_CACHE


def _rf(seed):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                  n_jobs=-1, random_state=seed)


def _fit_on(clean_samples, train_idx, label_map, seed):
    """RF fitted on the training fold only.

    Featurizes ONLY the indices actually used. The corpus contains samples whose
    bytes no longer exist anywhere (the CAPE store never held all of it), and
    `matrix` refuses to fabricate — so touching the full list would raise on
    samples the caller has already excluded from the folds.
    """
    cache = _cache()
    tr = np.asarray(train_idx, dtype=int)
    sub = [clean_samples[i] for i in tr]
    X = cache.matrix(sub)
    y = np.array([label_map[s["label"]] for s in sub])
    return cache, _rf(seed).fit(X, y)


def predict(clean_samples, train_idx, test_idx, label_map, seed=0):
    """Train static RF on clean_train, score clean_test. (y_true, scores) over test_idx."""
    cache, clf = _fit_on(clean_samples, train_idx, label_map, seed)
    te = np.asarray(test_idx, dtype=int)
    sub = [clean_samples[i] for i in te]
    X = cache.matrix(sub)
    y = np.array([label_map[s["label"]] for s in sub])
    return y, clf.predict_proba(X)[:, 1]


def predict_cross(clean_samples, train_idx, obf_samples, obf_test_idx, label_map, seed=0):
    """Train static RF on clean_train, score OBF twins at obf_test_idx (from packed bytes)."""
    cache, clf = _fit_on(clean_samples, train_idx, label_map, seed)
    Xo = cache.matrix([obf_samples[i] for i in obf_test_idx])
    yo = np.array([label_map[obf_samples[i]["label"]] for i in obf_test_idx])
    return yo, clf.predict_proba(Xo)[:, 1]


# ------------------------------ CLI / self-test ------------------------------

def _self_test():
    rng = np.random.RandomState(0)
    low = bytes(rng.randint(0, 8, size=4096).tolist())       # low-entropy
    high = bytes(rng.randint(0, 256, size=4096).tolist())    # high-entropy (packed-like)
    vlow, vhigh = featurize(low), featurize(high)
    assert vlow.shape == (FEATURE_DIM,) == vhigh.shape, (vlow.shape, FEATURE_DIM)
    # whole-file entropy (general_features[1]) must be higher for the random blob
    h_low, h_high = general_features(low)[1], general_features(high)[1]
    assert h_high > h_low + 1.0, (h_low, h_high)
    # byte histogram of low-entropy data concentrates mass in few bins
    assert byte_histogram(low).max() > byte_histogram(high).max(), "packing should flatten hist"
    assert np.isfinite(vlow).all() and np.isfinite(vhigh).all()
    print(f"[self-test] featurize OK (dim={FEATURE_DIM}); "
          f"entropy low={h_low:.2f} high={h_high:.2f}; lief={'yes' if _has_lief() else 'no'}")


def _has_lief():
    try:
        import lief  # noqa
        return True
    except Exception:  # noqa: BLE001
        return False


def build_cache(shas, pe_dirs, out_path, progress_every=100):
    """Featurize `shas` from `pe_dirs` into an .npz table. Runs standalone.

    This module imports only argparse/math/os/numpy at module level (lief and
    pyzipper are optional and lazy), so it can be copied to the machine that
    holds the binaries and run there with nothing else from the repo.
    """
    import time
    got_sha, got_vec, missing = [], [], []
    t0 = time.time()
    for i, sha in enumerate(shas, 1):
        data = resolve_bytes(sha, pe_dirs)
        if data is None:
            missing.append(sha)
        else:
            got_sha.append(sha)
            got_vec.append(featurize(data))
        if i % progress_every == 0 or i == len(shas):
            print(f"[static-cache] {i}/{len(shas)}  hit={len(got_sha)} "
                  f"miss={len(missing)}  {time.time() - t0:.0f}s", flush=True)
    X = np.asarray(got_vec, dtype=np.float64) if got_vec else np.zeros((0, FEATURE_DIM))
    np.savez_compressed(out_path, sha256=np.array(got_sha, dtype="U64"), X=X)
    print(f"[static-cache] wrote {out_path}: {X.shape}, lief={'yes' if _has_lief() else 'no'}")
    if missing:
        print(f"[static-cache] {len(missing)} missing (e.g. {missing[:3]})")
    return missing


def resolvable(shas, pe_dirs=None, precomputed=None):
    """Subset of `shas` the static baseline can actually featurize.

    Needed because the CAPE store never held the whole v3 corpus, so a handful of
    samples have no bytes anywhere. The H2 comparison is only meaningful if BOTH
    arms see the same samples, so the caller uses this to restrict the two arms
    together rather than letting the static arm quietly train on less.
    """
    tbl = load_precomputed() if precomputed is None else precomputed
    out = set()
    for sha in shas:
        if sha in tbl or resolve_bytes(sha, pe_dirs) is not None:
            out.add(sha)
    return out


def verify_against(npz_path, pe_dirs=None, tol=1e-9):
    """Recompute vectors locally for every sha in the table we have bytes for.

    This is what makes a cache built on another machine admissible: if the two
    featurizers disagree, the run must not use it.

    Agreement is reported at two levels because bit-exactness is the wrong bar.
    The two hosts run different numpy builds, and the histogram normalisations
    sum in a different order, so identical inputs legitimately differ by ~1e-15.
    What matters is that no vector differs by more than `tol` — a difference that
    small cannot move a RandomForest split. A single dim over `tol` means the
    featurizers really differ (e.g. mismatched lief) and the cache is unusable.
    """
    tbl = load_precomputed(npz_path)
    checked = exact = within = 0
    worst = 0.0
    offenders = []
    for sha, vec in tbl.items():
        data = resolve_bytes(sha, pe_dirs)
        if data is None:
            continue
        checked += 1
        d = float(np.abs(featurize(data) - vec).max())
        worst = max(worst, d)
        if d == 0:
            exact += 1
        if d <= tol:
            within += 1
        else:
            offenders.append((sha, d))
    print(f"[verify] {checked} sha(s) locally resolvable | bit-exact {exact}/{checked} "
          f"| within tol={tol:g} {within}/{checked} | max abs diff {worst:.3e}")
    if offenders:
        print(f"[verify] {len(offenders)} OVER TOLERANCE — cache is NOT usable, "
              f"worst: {offenders[:3]}")
    return checked, len(offenders), worst


def main(argv=None):
    ap = argparse.ArgumentParser(description="Static PE-feature baseline (H2)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--featurize", help="path to a PE file; print its vector summary")
    ap.add_argument("--pe-dirs", nargs="*", default=None)
    ap.add_argument("--build-cache", metavar="OUT_NPZ",
                    help="featurize --shas into an .npz table (run where the bytes are)")
    ap.add_argument("--shas", help="file with one sha256 per line, for --build-cache")
    ap.add_argument("--verify-against", metavar="NPZ",
                    help="recompute locally and compare with a shipped table")
    args = ap.parse_args(argv)
    if args.self_test:
        _self_test(); return
    if args.build_cache:
        if not args.shas:
            ap.error("--build-cache needs --shas")
        with open(args.shas) as fh:
            shas = [ln.strip() for ln in fh if ln.strip()]
        build_cache(shas, args.pe_dirs, args.build_cache)
        return
    if args.verify_against:
        verify_against(args.verify_against, args.pe_dirs)
        return
    if args.featurize:
        with open(args.featurize, "rb") as fh:
            v = featurize(fh.read())
        print(f"dim={v.shape[0]} sum={v.sum():.3f} nonzero={int((v != 0).sum())} "
              f"entropy={general_features(open(args.featurize,'rb').read())[1]:.3f}")
        return
    ap.error("nothing to do: pass --self-test or --featurize")


if __name__ == "__main__":
    main()
