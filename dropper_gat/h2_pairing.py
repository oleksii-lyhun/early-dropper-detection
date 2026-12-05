"""H2 (robustness-to-obfuscation) pairing manifest + packing driver.

This is the SCAFFOLD for the paired obfuscation experiment described in
docs/plans/Experiment_Plan_prevalence_H2.md. It does two host-side jobs:

  1. PACK: take CLEAN samples you already own/collected and produce obfuscated
     TWINS with one or more packers, recording the clean<->obf link.
  2. MANIFEST: maintain h2_manifest.csv, the artifact that makes the paired
     comparison possible (each obf twin knows its clean parent, packer, and the
     original class/family carried over from the clean sample).

ETHICS / SCOPE (read before running pack):
  * This is DEFENSIVE measurement: we re-pack samples whose clean originals are
    already in our dataset, to measure how much our own detector degrades. We do
    NOT create new malware or weaponize anything.
  * pack() refuses any input whose sha256 is not in the explicit allowlist
    (default: the sha256 set of your clean data/metadata.csv). No arbitrary input.
  * Only ethically/legally available packers (open-source / standard PE packers).
    Commercial protectors you cannot license are out of scope; the registry has
    stubs so you can wire in ones you ARE licensed to use.

The packing and detonation themselves run on your Windows VM; this module
records the manifest. h2_eval.py then consumes the manifest for the paired
degradation evaluation.
"""
import argparse
import csv
import hashlib
import os
import shlex
import shutil
import subprocess
import sys

MANIFEST_FIELDS = [
    "clean_sha256", "obf_sha256", "packer",
    "orig_label", "orig_family",
    "clean_detonated", "obf_detonated",
    "clean_trace_len", "obf_trace_len", "note",
]

# Target: >=3-4 obfuscation families for a real robustness claim (plan Sec. 2).
# Each adapter: pack(in_path, out_path) -> True on success, raises/False on fail.


def _run_in_place(argv, out_path, name):
    """Run an in-place packer on out_path; verify it produced a non-empty file.

    A non-zero exit or empty output is a real detonation-yield fact (packers
    refuse some PEs / add anti-analysis), not a crash — surface it so build()
    records a pack_failed manifest row and keeps going.
    """
    try:
        r = subprocess.run(argv, capture_output=True, text=True)
    except FileNotFoundError:
        raise RuntimeError(f"{name} binary not found: '{argv[0]}'. Install it or "
                           f"set its *_CMD env (e.g. MPRESS_CMD='wine mpress.exe').")
    if r.returncode != 0 or not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        msg = (r.stderr or r.stdout or "").strip()[:160]
        raise RuntimeError(f"{name} failed (rc={r.returncode}): {msg}")
    return True


def _pack_upx(in_path, out_path):
    """UPX — open-source, legal. Requires the `upx` binary on PATH.

    Compression level comes from `UPX_LEVEL` (default `--best`, the historical
    behaviour). H2 measures behaviour under a packer, and the level changes only
    the compressed size, not which unpacking stub runs — so `-1` is scientifically
    equivalent here and vastly faster: `--best` spent >5 min on a single 35 MB
    installer, which does not scale to a multiclass corpus of 222 samples.
    Whichever level is used must be recorded in the run's report.
    """
    level = os.environ.get("UPX_LEVEL", "--best")
    shutil.copyfile(in_path, out_path)
    return _run_in_place(["upx", level, "--force", out_path], out_path, "upx")


def _pack_mpress(in_path, out_path):
    """MPRESS — free PE packer (matcode.com), distinct engine from UPX, supports
    x86/x64/.NET. The chosen second obfuscation family for H2.

    Runs in place. On the Linux sandbox host it is a Windows binary, so run it
    under Wine: set MPRESS_CMD, e.g.
        export MPRESS_CMD='wine /opt/mpress/mpress.exe'
    Defaults to 'mpress' (if you have a native/PATH wrapper). `-q` = quiet.

    Scope: defensive re-packing of samples we already own to measure our own
    detector — not creation of new malware.
    """
    shutil.copyfile(in_path, out_path)
    cmd = shlex.split(os.environ.get("MPRESS_CMD", "mpress"))
    return _run_in_place(cmd + ["-q", out_path], out_path, "mpress")


def _pack_external_env(in_path, out_path):
    """Generic adapter for ANY in-place command-line packer, no code edit needed.

    Set PACKER_CMD to a template with `{f}` for the in-place target, e.g.
        export PACKER_CMD='wine petite.exe {f}'
        export PACKER_CMD='kkrunchy_023a4.exe --best {f}'
    Use only ethically/legally available packers on samples you own.
    """
    tmpl = os.environ.get("PACKER_CMD")
    if not tmpl:
        raise RuntimeError("set PACKER_CMD env, e.g. 'wine petite.exe {f}' "
                           "(use {f} for the in-place target)")
    shutil.copyfile(in_path, out_path)
    argv = [a.format(f=out_path) for a in shlex.split(tmpl)]
    return _run_in_place(argv, out_path, "external")


def _pack_stub(name):
    def _f(in_path, out_path):
        raise NotImplementedError(
            f"packer '{name}' not wired up. Add a legally-available adapter here "
            f"(e.g. another open-source PE packer / a protector you are licensed "
            f"to use). Until then run with --packers upx mpress.")
    return _f


# Registry. Keep >=3-4 obfuscation families for a defensible H2 claim.
# upx + mpress are the two concrete free packers; `external` wires any other via
# PACKER_CMD; stubs fail loudly rather than silently shrinking coverage.
PACKERS = {
    "upx": _pack_upx,
    "mpress": _pack_mpress,          # 2nd family (free, x64-capable; run via Wine, MPRESS_CMD)
    "external": _pack_external_env,  # any other packer via PACKER_CMD='... {f}'
    "protector1": _pack_stub("protector1"),
    "loader_transform": _pack_stub("loader_transform"),
}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_clean_meta(clean_csv):
    """sha256 -> {label, family, ...} from the clean data/metadata.csv."""
    out = {}
    with open(clean_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            out[row["sha256"]] = row
    return out


def load_manifest(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def save_manifest(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in MANIFEST_FIELDS})


def build(clean_dir, out_dir, clean_csv, packers, manifest_path, allowlist=None):
    """Pack every allowlisted clean file in clean_dir with each packer.

    Records one manifest row per (clean, packer). Detonation columns are left
    blank here; fill them after you run the obf twins through submit_cape.py.
    """
    meta = _load_clean_meta(clean_csv)
    allow = allowlist if allowlist is not None else set(meta.keys())
    os.makedirs(out_dir, exist_ok=True)
    rows = load_manifest(manifest_path)
    seen_pairs = {(r["clean_sha256"], r["packer"]) for r in rows}
    n_new, n_fail = 0, 0

    for name in sorted(os.listdir(clean_dir)):
        in_path = os.path.join(clean_dir, name)
        if not os.path.isfile(in_path):
            continue
        clean_sha = _sha256(in_path)
        if clean_sha not in allow:
            print(f"[skip] {name}: not in allowlist (won't pack arbitrary input)",
                  file=sys.stderr)
            continue
        m = meta.get(clean_sha, {})
        for pk in packers:
            if (clean_sha, pk) in seen_pairs:
                continue
            out_path = os.path.join(out_dir, f"obf_{pk}_{clean_sha[:8]}.exe")
            try:
                PACKERS[pk](in_path, out_path)
                obf_sha = _sha256(out_path)
                rows.append({
                    "clean_sha256": clean_sha, "obf_sha256": obf_sha, "packer": pk,
                    "orig_label": m.get("label", ""), "orig_family": m.get("family", ""),
                    "clean_detonated": m.get("detonated", ""),
                    "obf_detonated": "", "clean_trace_len": m.get("trace_len", ""),
                    "obf_trace_len": "", "note": "",
                })
                n_new += 1
            except Exception as e:  # noqa: BLE001 — record the failure, keep going
                n_fail += 1
                rows.append({
                    "clean_sha256": clean_sha, "obf_sha256": "", "packer": pk,
                    "orig_label": m.get("label", ""), "orig_family": m.get("family", ""),
                    "clean_detonated": m.get("detonated", ""), "obf_detonated": "",
                    "clean_trace_len": m.get("trace_len", ""), "obf_trace_len": "",
                    "note": f"pack_failed: {type(e).__name__}: {e}",
                })
    save_manifest(manifest_path, rows)
    print(f"[pack] +{n_new} twins, {n_fail} pack failures -> {manifest_path}")
    return rows


def validate(manifest_path, verbose=True):
    """Check the manifest meets the plan's pre-registered design requirements.

    Returns (ok: bool, issues: list[str]). These are the confound/leakage guards
    that, if violated, make an H2 number meaningless.
    """
    rows = load_manifest(manifest_path)
    issues, warns = [], []
    packed = [r for r in rows if r.get("obf_sha256")]
    classes = {r["orig_label"] for r in packed}
    packers = {r["packer"] for r in packed}

    # 1. Multiclass — else "obfuscated" correlates with "dropper" (confound).
    if not {"benign", "malware_other"} & classes:
        issues.append("CONFOUND: only positive class(es) packed. Pack benign + "
                      "malware_other too, or 'obfuscated' just means 'dropper'.")
    if "dropper" not in classes:
        warns.append("no dropper twins yet — need positives for the paired test.")

    # 2. >=3-4 packer families for a defensible claim.
    if len(packers) < 3:
        warns.append(f"only {len(packers)} packer(s) ({sorted(packers)}); plan "
                     f"asks for >=3-4. UPX-only = single-packer scope, state it.")

    # 3. Detonation-success accounting present (obf twins actually traced).
    detonated = [r for r in packed if str(r.get("obf_detonated")).strip() in ("1", "True", "true")]
    if packed and not detonated:
        warns.append("no obf twins marked detonated yet — fill obf_detonated/"
                     "obf_trace_len after submit_cape, and report the success rate.")
    if packed:
        rate = len(detonated) / len(packed)
        (warns if rate >= 0.5 else issues).append(
            f"obf detonation success rate = {rate:.0%} ({len(detonated)}/{len(packed)}). "
            f"Packers add anti-sandbox; report this and keep only argument-complete twins.")

    # 4. Pairing integrity — every obf twin must resolve to a clean parent.
    orphans = [r for r in packed if not r.get("clean_sha256")]
    if orphans:
        issues.append(f"{len(orphans)} obf twin(s) with no clean_sha256 — paired "
                      f"comparison impossible for them.")

    n_fail = sum(1 for r in rows if r.get("note", "").startswith("pack_failed"))

    ok = not issues
    if verbose:
        print(f"[validate] {len(packed)} twins | classes={sorted(classes)} | "
              f"packers={sorted(packers)} | pack_failures={n_fail}")
        for i in issues:
            print(f"  [BLOCK] {i}")
        for w in warns:
            print(f"  [warn]  {w}")
        print(f"[validate] {'PASS' if ok else 'BLOCKED'} "
              f"({len(issues)} blockers, {len(warns)} warnings)")
    return ok, issues + warns


def main(argv=None):
    ap = argparse.ArgumentParser(description="H2 paired obfuscation: pack + manifest")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("pack", help="produce obf twins of clean samples (host-side)")
    b.add_argument("--clean-dir", required=True, help="folder of clean PE files you own")
    b.add_argument("--out-dir", default="obf_twins")
    b.add_argument("--clean-csv", default="data/metadata.csv")
    b.add_argument("--packers", nargs="+", default=["upx"], choices=list(PACKERS))
    b.add_argument("--manifest", default="h2_manifest.csv")

    v = sub.add_parser("validate", help="check manifest against H2 design requirements")
    v.add_argument("--manifest", default="h2_manifest.csv")

    args = ap.parse_args(argv)
    if args.cmd == "pack":
        build(args.clean_dir, args.out_dir, args.clean_csv, args.packers, args.manifest)
        validate(args.manifest)
    else:
        ok, _ = validate(args.manifest)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
