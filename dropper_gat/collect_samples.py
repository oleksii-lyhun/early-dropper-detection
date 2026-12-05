"""Collect a real dropper-detection dataset and build data/metadata.csv (defensive).

This tool downloads malware samples from research feeds (MalwareBazaar, MalShare)
for the sole purpose of building a *detection* dataset, and ingests benign files
you provide from official sources. It does NOT execute anything — detonation is a
separate, manual step you perform inside your isolated sandbox.

SAFETY (read before use)
------------------------
* Use only for authorised defensive research.
* Run on an isolated machine/VM with no path to production systems.
* Downloaded malware stays zipped/quarantined; never open or run it outside the sandbox.
* Share only SHA-256 hashes, never the samples themselves.
* API keys are read from environment variables, never hard-coded:
    MALWAREBAZAAR_API_KEY   (free, from https://auth.abuse.ch)
    MALSHARE_API_KEY        (free, from https://malshare.com)
    VT_API_KEY              (optional, VirusTotal, for label/clean verification)

Output schema (matches the pipeline's parse_reports / data/metadata.csv):
    sha256,filename,label,family,source,first_seen,detonated,trace_len
`detonated` and `trace_len` are filled later, after you run the sandbox.

Examples
--------
  export MALWAREBAZAAR_API_KEY=...   # set once
  # pull loader/dropper families:
  python -m dropper_gat.collect_samples mb --tag loader  --limit 200
  python -m dropper_gat.collect_samples mb --signature SmokeLoader --limit 100
  python -m dropper_gat.collect_samples mb --signature Emotet      --limit 100
  # ingest benign you downloaded from official sources (installers, system tools):
  python -m dropper_gat.collect_samples ingest-benign --dir ./benign_files --vt-check
"""
import argparse
import csv
import hashlib
import os
import sys
import time

OUT_CSV_DEFAULT = "data/metadata.csv"
QUARANTINE_DEFAULT = "samples"
META_FIELDS = ["sha256", "filename", "label", "family", "source", "first_seen",
               "detonated", "trace_len"]

# Dropper/loader family seeds (extend as needed). Used for MalwareBazaar signature queries.
DROPPER_FAMILIES = [
    "SmokeLoader", "GuLoader", "Emotet", "IcedID", "RaccoonStealer",
    "Formbook", "AgentTesla", "QakBot", "Bumblebee", "PrivateLoader",
]


# ----------------------------- helpers -----------------------------
def _require(env):
    val = os.environ.get(env)
    if not val:
        sys.exit(f"[error] environment variable {env} is not set (see module docstring)")
    return val


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def load_existing_hashes(csv_path):
    seen = set()
    if os.path.exists(csv_path):
        with open(csv_path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("sha256"):
                    seen.add(row["sha256"].lower())
    return seen


def append_rows(csv_path, rows):
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=META_FIELDS)
        if not exists:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in META_FIELDS})


def _today():
    return time.strftime("%Y-%m-%d")


# ----------------------------- VirusTotal (optional) -----------------------------
def vt_lookup(sha256, api_key):
    """Return (malicious_count, suggested_family) or (None, None) on failure."""
    import requests
    try:
        r = requests.get(f"https://www.virustotal.com/api/v3/files/{sha256}",
                         headers={"x-apikey": api_key}, timeout=30)
        if r.status_code != 200:
            return None, None
        data = r.json().get("data", {}).get("attributes", {})
        stats = data.get("last_analysis_stats", {})
        malicious = int(stats.get("malicious", 0))
        family = (data.get("popular_threat_classification", {})
                  .get("suggested_threat_label", ""))
        return malicious, family
    except Exception as e:  # noqa: BLE001
        print(f"[warn] VT lookup failed for {sha256[:12]}: {e}", file=sys.stderr)
        return None, None


# ----------------------------- MalwareBazaar -----------------------------
MB_API = "https://mb-api.abuse.ch/api/v1/"


def mb_query(selector, value, limit):
    """selector in {'get_taginfo','get_siginfo'}; returns list of sample dicts."""
    import requests
    key = _require("MALWAREBAZAAR_API_KEY")
    field = "tag" if selector == "get_taginfo" else "signature"
    data = {"query": selector, field: value, "limit": str(limit)}
    r = requests.post(MB_API, data=data, headers={"Auth-Key": key}, timeout=60)
    r.raise_for_status()
    js = r.json()
    if js.get("query_status") != "ok":
        print(f"[warn] MalwareBazaar: {js.get('query_status')} for {field}={value}",
              file=sys.stderr)
        return []
    return js.get("data", [])


def mb_download(sha256, out_dir):
    """Download the (password-protected) sample zip. Returns path or None.
    The zip password is 'infected'. We do NOT extract it here."""
    import requests
    key = _require("MALWAREBAZAAR_API_KEY")
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, f"{sha256}.zip")
    if os.path.exists(dest):
        return dest
    r = requests.post(MB_API, data={"query": "get_file", "sha256_hash": sha256},
                     headers={"Auth-Key": key}, timeout=120)
    if r.status_code != 200 or r.content[:2] != b"PK":
        print(f"[warn] download failed for {sha256[:12]}", file=sys.stderr)
        return None
    with open(dest, "wb") as fh:
        fh.write(r.content)
    return dest


def cmd_mb(args):
    seen = load_existing_hashes(args.out_csv)
    selector = "get_taginfo" if args.tag else "get_siginfo"
    value = args.tag or args.signature
    entries = mb_query(selector, value, args.limit)
    rows, n_new = [], 0
    for e in entries:
        sha = (e.get("sha256_hash") or "").lower()
        if not sha or sha in seen:
            continue
        if args.pe_only and (e.get("file_type") or "").lower() not in ("exe", "dll"):
            continue
        if args.download:
            if mb_download(sha, args.quarantine) is None:
                continue
            time.sleep(args.sleep)  # be polite to the API
        seen.add(sha)
        n_new += 1
        rows.append({
            "sha256": sha,
            "filename": e.get("file_name", f"{sha}.bin"),
            "label": args.label,
            "family": e.get("signature") or value,  # normalize later with AVClass2
            "source": "malwarebazaar",
            "first_seen": (e.get("first_seen") or "")[:10],
            "detonated": "", "trace_len": "",
        })
    append_rows(args.out_csv, rows)
    print(f"[mb] {value}: {len(entries)} returned, {n_new} new added -> {args.out_csv}"
          + (f"; samples in {args.quarantine}/ (zip password: infected)" if args.download else ""))


# ----------------------------- MalShare -----------------------------
def cmd_malshare(args):
    import requests
    key = _require("MALSHARE_API_KEY")
    seen = load_existing_hashes(args.out_csv)
    r = requests.get("https://malshare.com/api.php",
                    params={"api_key": key, "action": "getlist"}, timeout=60)
    r.raise_for_status()
    entries = r.json() if r.headers.get("content-type", "").startswith("application/json") else []
    rows, n_new = [], 0
    for e in entries[: args.limit]:
        sha = (e.get("sha256") or "").lower()
        if not sha or sha in seen:
            continue
        seen.add(sha); n_new += 1
        rows.append({"sha256": sha, "filename": sha + ".bin", "label": args.label,
                     "family": value_or(args.family, "unknown"), "source": "malshare",
                     "first_seen": _today(), "detonated": "", "trace_len": ""})
    append_rows(args.out_csv, rows)
    print(f"[malshare] {len(entries)} listed, {n_new} new added -> {args.out_csv}")


def value_or(v, default):
    return v if v else default


# ----------------------------- benign ingest -----------------------------
def cmd_ingest_benign(args):
    seen = load_existing_hashes(args.out_csv)
    vt_key = os.environ.get("VT_API_KEY") if args.vt_check else None
    rows, n_new, skipped = [], 0, 0
    for root, _, files in os.walk(args.dir):
        for name in files:
            path = os.path.join(root, name)
            try:
                with open(path, "rb") as fh:
                    sha = sha256_bytes(fh.read())
            except Exception:  # noqa: BLE001
                continue
            if sha in seen:
                continue
            if vt_key:
                malicious, _ = vt_lookup(sha, vt_key)
                if malicious is None:
                    print(f"[warn] no VT verdict for {name}; including anyway", file=sys.stderr)
                elif malicious > args.vt_max_detections:
                    print(f"[skip] {name}: {malicious} VT detections (> {args.vt_max_detections})",
                          file=sys.stderr)
                    skipped += 1
                    continue
                time.sleep(args.sleep)
            seen.add(sha); n_new += 1
            rows.append({"sha256": sha, "filename": name, "label": "benign",
                         "family": "benign", "source": "official",
                         "first_seen": _today(), "detonated": "", "trace_len": ""})
    append_rows(args.out_csv, rows)
    print(f"[benign] added {n_new} (skipped {skipped} flagged by VT) -> {args.out_csv}")


# ----------------------------- CLI -----------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Collect a dropper-detection dataset (defensive)")
    ap.add_argument("--out-csv", default=OUT_CSV_DEFAULT)
    ap.add_argument("--quarantine", default=QUARANTINE_DEFAULT)
    ap.add_argument("--sleep", type=float, default=1.0, help="seconds between API calls")
    sub = ap.add_subparsers(dest="cmd", required=True)

    mb = sub.add_parser("mb", help="MalwareBazaar by tag or signature")
    g = mb.add_mutually_exclusive_group(required=True)
    g.add_argument("--tag", help="e.g. loader, dropper")
    g.add_argument("--signature", help="family, e.g. SmokeLoader")
    mb.add_argument("--limit", type=int, default=200)
    mb.add_argument("--label", default="dropper", choices=["dropper", "malware_other"])
    mb.add_argument("--pe-only", action="store_true", help="keep only exe/dll")
    mb.add_argument("--download", action="store_true", help="also download sample zips")
    mb.set_defaults(func=cmd_mb)

    ms = sub.add_parser("malshare", help="MalShare recent list")
    ms.add_argument("--limit", type=int, default=200)
    ms.add_argument("--label", default="malware_other", choices=["dropper", "malware_other"])
    ms.add_argument("--family", default="")
    ms.set_defaults(func=cmd_malshare)

    bn = sub.add_parser("ingest-benign", help="ingest local benign files you obtained officially")
    bn.add_argument("--dir", required=True)
    bn.add_argument("--vt-check", action="store_true", help="verify clean via VirusTotal")
    bn.add_argument("--vt-max-detections", type=int, default=0)
    bn.set_defaults(func=cmd_ingest_benign)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
