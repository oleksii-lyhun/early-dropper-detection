"""Stage a diverse set of BENIGN Windows executables for detonation (defensive).

The detector needs a benign class to contrast against droppers. This collects
legitimate PE files from trustworthy on-host sources into a staging folder and
records them in data/metadata.csv (label=benign). You then detonate the staging folder
with submit_cape.py, exactly like the malware folders.

Run on a clean Windows machine/VM.

Sources used (all legitimate, already on a normal Windows install or from official
installers you place in --extra-dir):
  * a curated subset of C:\\Windows\\System32 utilities (signed Microsoft binaries)
  * common installed apps under Program Files (browsers, editors, archivers, media)
  * any installers/portable apps you drop into --extra-dir

Example:
  python gather_benign.py --out ./benign_files --limit 150 --extra-dir ./benign_installers
  # then detonate:
  python submit_cape.py --dir ./benign_files --label benign --timeout 120 --workers 3

Tip: to widen the set with popular free apps, you can pre-download installers with
winget, e.g.:  winget download 7zip.7zip -d ./benign_installers
and pass --extra-dir ./benign_installers.
"""
import argparse
import csv
import hashlib
import os
import shutil
import sys

META_FIELDS = ["sha256", "filename", "label", "family", "source", "first_seen",
               "detonated", "trace_len"]

# Signed Microsoft utilities that exercise varied, legitimate API behaviour
SYSTEM32_PICKS = [
    "notepad.exe", "calc.exe", "mspaint.exe", "write.exe", "charmap.exe",
    "cmd.exe", "tasklist.exe", "ipconfig.exe", "ping.exe", "netstat.exe",
    "whoami.exe", "systeminfo.exe", "robocopy.exe", "xcopy.exe", "find.exe",
    "tar.exe", "curl.exe", "where.exe", "hostname.exe", "chkdsk.exe",
    "certutil.exe", "schtasks.exe", "reg.exe", "sc.exe", "wevtutil.exe",
]

PROGRAM_DIR_GLOBS = [
    r"C:\Program Files", r"C:\Program Files (x86)",
]
# only pick reasonably small, top-level app exes to avoid huge / driver binaries
APP_HINT_NAMES = [
    "chrome.exe", "firefox.exe", "msedge.exe", "7zFM.exe", "7z.exe",
    "vlc.exe", "notepad++.exe", "Acrobat.exe", "AcroRd32.exe", "winrar.exe",
    "Code.exe", "Spotify.exe", "Zoom.exe", "Telegram.exe",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_existing(csv_path):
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


def candidate_paths(extra_dir, max_bytes):
    # System32 picks
    sysroot = os.environ.get("WINDIR", r"C:\Windows")
    for name in SYSTEM32_PICKS:
        p = os.path.join(sysroot, "System32", name)
        if os.path.isfile(p):
            yield p, "system32"
    # Program Files apps (by hint name)
    for base in PROGRAM_DIR_GLOBS:
        if not os.path.isdir(base):
            continue
        for root, _, files in os.walk(base):
            for f in files:
                if f in APP_HINT_NAMES:
                    fp = os.path.join(root, f)
                    try:
                        if os.path.getsize(fp) <= max_bytes:
                            yield fp, "program_files"
                    except OSError:
                        pass
    # user-provided installers / portable apps
    if extra_dir and os.path.isdir(extra_dir):
        for root, _, files in os.walk(extra_dir):
            for f in files:
                if f.lower().endswith((".exe", ".msi", ".dll")):
                    yield os.path.join(root, f), "official_installer"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Stage benign PE files for detonation")
    ap.add_argument("--out", default="benign_files", help="staging folder for samples")
    ap.add_argument("--out-csv", default="data/metadata.csv")
    ap.add_argument("--extra-dir", default="", help="folder of official installers/portable apps")
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--max-mb", type=float, default=80.0, help="skip files larger than this")
    args = ap.parse_args(argv)

    if os.name != "nt":
        print("[note] this collector targets Windows; on other OSes use --extra-dir only.",
              file=sys.stderr)

    os.makedirs(args.out, exist_ok=True)
    seen = load_existing(args.out_csv)
    rows, staged = [], 0
    max_bytes = int(args.max_mb * 1024 * 1024)

    for src, source in candidate_paths(args.extra_dir, max_bytes):
        if staged >= args.limit:
            break
        try:
            sha = sha256_file(src)
        except OSError:
            continue
        if sha in seen:
            continue
        seen.add(sha)
        dest = os.path.join(args.out, f"{sha}{os.path.splitext(src)[1].lower()}")
        try:
            shutil.copy2(src, dest)
        except OSError as e:
            print(f"[warn] copy failed for {src}: {e}", file=sys.stderr)
            continue
        staged += 1
        rows.append({"sha256": sha, "filename": os.path.basename(src), "label": "benign",
                     "family": "benign", "source": source,
                     "first_seen": __import__("time").strftime("%Y-%m-%d"),
                     "detonated": "", "trace_len": ""})

    append_rows(args.out_csv, rows)
    print(f"[benign] staged {staged} benign PE files into {args.out}/ and recorded in {args.out_csv}")
    if staged < args.limit:
        print(f"[benign] only {staged} found; add more installers via --extra-dir "
              f"(e.g. winget download <app> -d ./benign_installers) to reach {args.limit}.")
    print("[benign] next: python submit_cape.py --dir "
          f"{args.out} --label benign --timeout 120 --workers 3")


if __name__ == "__main__":
    main()
