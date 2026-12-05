"""Batch-detonate samples in CAPEv2 and pull the JSON reports (defensive).

This removes the main throughput bottleneck: instead of submitting samples one by
one in the web UI, it submits a whole folder via the CAPEv2 REST API, waits for
each task to finish, and saves the report to reports/<label>/<sha256>.json — the
exact layout parse_reports expects.

Run this on the machine that can reach your CAPEv2 instance.

Config via environment / flags:
    CAPE_URL        base URL of CAPEv2, e.g. http://127.0.0.1:8000
    CAPE_API_TOKEN  REST API token (CAPEv2 -> Manage API tokens)

Example:
    export CAPE_URL=http://127.0.0.1:8000
    export CAPE_API_TOKEN=xxxxxxxx
    # detonate everything in ./samples/dropper as label 'dropper':
    python submit_cape.py --dir ./samples/dropper --label dropper --timeout 120 --workers 3
    # benign:
    python submit_cape.py --dir ./benign_files --label benign --timeout 120 --workers 3

Notes
-----
* Samples are submitted, not executed locally; detonation happens inside your
  isolated CAPE guest VMs.
* Already-collected reports are skipped (resume-safe).
* Use a fake/iNetSim network in CAPE so C2-dependent droppers proceed safely.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time

try:
    import requests
except ImportError:
    requests = None


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _headers(token):
    return {"Authorization": f"Token {token}"}


def submit_file(base, token, path, options):
    """Create a CAPE analysis task for one file; return task_id or None."""
    url = base.rstrip("/") + "/apiv2/tasks/create/file/"
    with open(path, "rb") as fh:
        files = {"file": (os.path.basename(path), fh)}
        r = requests.post(url, files=files, data=options,
                          headers=_headers(token), timeout=120)
    if r.status_code not in (200, 201):
        print(f"[warn] submit failed ({r.status_code}) for {os.path.basename(path)}",
              file=sys.stderr)
        return None
    js = r.json()
    # CAPE returns {"data": {"task_ids": [...]}} or {"task_id": ...} depending on version
    data = js.get("data", js)
    ids = data.get("task_ids") or ([data["task_id"]] if data.get("task_id") else [])
    return ids[0] if ids else None


def task_status(base, token, task_id):
    url = base.rstrip("/") + f"/apiv2/tasks/status/{task_id}/"
    try:
        r = requests.get(url, headers=_headers(token), timeout=30)
        js = r.json()
        return (js.get("data") or js.get("status") or "")
    except Exception:  # noqa: BLE001
        return ""


def fetch_report(base, token, task_id):
    url = base.rstrip("/") + f"/apiv2/tasks/get/report/{task_id}/json/"
    r = requests.get(url, headers=_headers(token), timeout=300)
    if r.status_code != 200:
        return None
    return r.content


def process_one(base, token, path, label, out_root, options, poll, max_wait):
    sha = sha256_file(path)
    dest_dir = os.path.join(out_root, label)
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, f"{sha}.json")
    if os.path.exists(dest):
        return sha, "skipped"

    tid = submit_file(base, token, path, options)
    if tid is None:
        return sha, "submit_failed"

    waited = 0
    while waited < max_wait:
        st = str(task_status(base, token, tid)).lower()
        if st in ("reported", "completed"):
            break
        if st in ("failed_analysis", "failed_processing", "failed"):
            return sha, f"task_{st}"
        time.sleep(poll)
        waited += poll
    else:
        return sha, "timeout_waiting"

    blob = fetch_report(base, token, tid)
    if not blob:
        return sha, "no_report"
    with open(dest, "wb") as fh:
        fh.write(blob)

    # Keep the analysis conditions next to the report. Every one of the 2004
    # v2 reports carries ONLY its `behavior` block, so the CAPE version, guest
    # image, timeout and route behind snapshot v2 are unrecoverable -- which
    # makes any v2-vs-v3 trace-length comparison rest on prose rather than on
    # data. A sidecar costs a few hundred bytes and stops v3/v4 inheriting that.
    try:
        rep = json.loads(blob)
        info = rep.get("info") or {}
        mach = info.get("machine") or {}
        prov = {
            "sha256": sha, "task_id": tid,
            "cape_version": info.get("version"),
            "timeout_s": info.get("timeout"),
            "route": info.get("route"),
            "package": info.get("package"),
            "started": info.get("started"), "ended": info.get("ended"),
            "machine": ({"label": mach.get("label"), "name": mach.get("name"),
                         "platform": mach.get("platform"),
                         "manager": mach.get("manager")}
                        if isinstance(mach, dict) else {"label": mach}),
            "options": options,
            "info_block_present": bool(info),
        }
        with open(os.path.join(dest_dir, f"{sha}.provenance.json"), "w") as fh:
            json.dump(prov, fh, indent=1)
    except Exception as e:  # noqa: BLE001 — never lose a report over a sidecar
        print(f"[warn] {sha[:12]}: could not write provenance sidecar: "
              f"{type(e).__name__}: {e}")
    return sha, "ok"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Batch-detonate a folder in CAPEv2")
    ap.add_argument("--dir", required=True, help="folder of samples to submit")
    ap.add_argument("--label", required=True,
                    choices=["dropper", "malware_other", "benign"])
    ap.add_argument("--out-root", default="reports")
    ap.add_argument("--url", default=os.environ.get("CAPE_URL"))
    ap.add_argument("--token", default=os.environ.get("CAPE_API_TOKEN"))
    ap.add_argument("--timeout", type=int, default=120, help="per-sample analysis seconds")
    ap.add_argument("--workers", type=int, default=2, help="concurrent submissions")
    ap.add_argument("--poll", type=int, default=10, help="status poll interval (s)")
    ap.add_argument("--max-wait", type=int, default=1800, help="max wait per task (s)")
    ap.add_argument("--enforce-timeout", action="store_true")
    ap.add_argument("--route", default=None,
                    help="CAPE network route per task, e.g. inetsim/internet/none. "
                         "v4 needs 'inetsim' so the network predicates are live; "
                         "omit to inherit the server default (historically 'none').")
    args = ap.parse_args(argv)

    if requests is None:
        sys.exit("[error] 'requests' is required: pip install requests")
    if not args.url or not args.token:
        sys.exit("[error] set CAPE_URL and CAPE_API_TOKEN (env or --url/--token)")

    paths = [os.path.join(args.dir, f) for f in sorted(os.listdir(args.dir))
             if os.path.isfile(os.path.join(args.dir, f))]
    if not paths:
        sys.exit(f"[error] no files in {args.dir}")

    # NOTE: must NOT pass free=1 — that runs the sample WITHOUT the behavioral
    # monitor (capemon), producing empty behavior.processes and 0 API calls,
    # which makes the reports useless for parse_reports/DACG. Verified empirically.
    options = {"timeout": str(args.timeout),
               "enforce_timeout": "1" if args.enforce_timeout else "0"}
    if args.route:
        options["route"] = args.route

    print(f"[cape] submitting {len(paths)} samples as '{args.label}' "
          f"to {args.url} with {args.workers} workers")
    counts = {}
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, args.url, args.token, p, args.label,
                          args.out_root, options, args.poll, args.max_wait)
                for p in paths]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            sha, status = fut.result()
            counts[status] = counts.get(status, 0) + 1
            print(f"  [{i}/{len(paths)}] {sha[:12]} -> {status}")

    print("\n[cape] done. summary:")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")
    ok = counts.get("ok", 0) + counts.get("skipped", 0)
    print(f"[cape] usable reports in {args.out_root}/{args.label}/: ~{ok}")
    print("[cape] detonation yield (this batch): "
          f"{counts.get('ok', 0)}/{len(paths)} newly detonated")


if __name__ == "__main__":
    main()
