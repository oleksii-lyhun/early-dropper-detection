"""Parse CAPEv2 / Cuckoo JSON reports into per-process API sequences.

Enriched parser: in addition to the API name it extracts, per call, the
argument-derived signals the DACG needs to realise the dissertation's formal
edge rules (3.1.5) and dropper-TTP node features (3.1.4):

  * pid / ppid               -> cross-process (parent->child) edges
  * ret_tok                  -> token a call PRODUCES (handle/address)   } data-
  * arg_toks                 -> tokens a call CONSUMES (handle/address)  } flow
  * prot_exec                -> RWX/RX memory protection (shellcode prep)
  * target_other_proc        -> ProcessHandle is not the current process (injection)
  * obj_type / access / sys  -> generalised argument features (file/reg/proc/mem/net)
  * ttp                      -> set of TTP tags (exec_alloc, inject, spawn,
                                persistence, network)

Backwards compatible: `processes` is still list[list[call_dict]] and each call
dict still has api/cat/ts/ret; the new keys are additive.
"""
import argparse
import json
import os
import pickle
import re
import sys

_HEX = re.compile(r"^0x[0-9a-fA-F]{4,}$")
_SELF_HANDLE = {"0xffffffff", "0xffffffffffffffff", "-1", "", "0x0"}

_INJECT_APIS = {"WriteProcessMemory", "NtWriteVirtualMemory",
                "CreateRemoteThread", "CreateRemoteThreadEx",
                "NtCreateThreadEx", "RtlCreateUserThread",
                "QueueUserAPC", "NtQueueApcThread", "SetThreadContext",
                "NtMapViewOfSection"}
_SPAWN_APIS = {"CreateProcessInternalW", "CreateProcessW", "CreateProcessA",
               "NtCreateUserProcess", "ShellExecuteExW", "ShellExecuteExA",
               "ShellExecuteW", "WinExec"}
_ALLOC_APIS = {"VirtualAlloc", "VirtualAllocEx", "NtAllocateVirtualMemory",
               "VirtualProtect", "VirtualProtectEx", "NtProtectVirtualMemory"}
_NET_APIS = {"InternetOpenA", "InternetOpenW", "InternetConnectA", "InternetConnectW",
             "HttpSendRequestA", "HttpSendRequestW", "HttpOpenRequestA", "HttpOpenRequestW",
             "InternetReadFile", "URLDownloadToFileW", "URLDownloadToFileA",
             "WSAConnect", "connect", "send", "WSASend", "DnsQuery_A", "DnsQuery_W",
             "getaddrinfo"}
_RUN_HINT = ("currentversion\\run", "currentversion\\runonce",
             "currentcontrolset\\services")


def _arglist(c):
    a = c.get("arguments")
    out = []
    if isinstance(a, list):
        for kv in a:
            if isinstance(kv, dict):
                out.append((str(kv.get("name", "")),
                            str(kv.get("pretty_value", kv.get("value", "")) or ""),
                            str(kv.get("value", "") or "")))
    elif isinstance(a, dict):  # some cuckoo variants: {name: value}
        for k, v in a.items():
            out.append((str(k), str(v), str(v)))
    return out


def _obj_type(api, names):
    a = api.lower()
    if any(k in a for k in ("reg",)) or "Key" in names:
        return "registry"
    if any(k in a for k in ("file", "createdirectory")) or "FileName" in names or "FileHandle" in names:
        return "filesystem"
    if any(k in a for k in ("process", "remotethread", "shellexecute", "winexec")) or "ProcessHandle" in names:
        return "process"
    if any(k in a for k in ("virtual", "writeprocessmemory", "readprocessmemory",
                            "mapview", "allocate", "protect")):
        return "memory"
    if any(k in a for k in ("internet", "http", "wsa", "socket", "dns", "url", "connect", "send")):
        return "network"
    return "other"


def _norm_call(c, pid, ppid):
    api = str(c.get("api") or c.get("name") or "")
    args = _arglist(c)
    names = {n for n, _, _ in args}
    ret = c.get("return", c.get("return_value", ""))
    ret_s = str(ret)

    ret_tok = ret_s if _HEX.match(ret_s) else ""
    arg_toks = set()
    prot_exec = False
    target_other = False
    sys_res = False
    run_key = False
    for n, pv, v in args:
        if _HEX.match(v):
            arg_toks.add(v)
        nl, pvl, vl = n.lower(), pv.lower(), v.lower()
        if nl == "protection" and "execute" in pvl:
            prot_exec = True
        if nl in ("processhandle", "process_handle") and vl not in _SELF_HANDLE:
            target_other = True
        if any(h in pvl or h in vl for h in _RUN_HINT):
            run_key = True
        if any(s in pvl for s in ("\\windows\\system32", "\\system32", "hklm\\software\\microsoft",
                                  "\\windows\\syswow64", "program files")):
            sys_res = True

    ttp = []
    if api in _ALLOC_APIS and prot_exec:
        ttp.append("exec_alloc")
    if api in _INJECT_APIS and (target_other or api in ("CreateRemoteThread", "NtCreateThreadEx")):
        ttp.append("inject")
    if api in _SPAWN_APIS:
        ttp.append("spawn")
    if api.startswith("RegSetValue") and run_key:
        ttp.append("persistence")
    if api in _NET_APIS:
        ttp.append("network")

    return {
        "api": api,
        "cat": str(c.get("category") or c.get("class") or ""),
        "ts": c.get("timestamp", c.get("time", 0)),
        "ret": ret_s,
        "pid": pid, "ppid": ppid,
        "ret_tok": ret_tok, "arg_toks": arg_toks,
        "obj_type": _obj_type(api, names),
        "prot_exec": prot_exec, "target_other_proc": target_other,
        "sys_res": sys_res, "ttp": ttp,
    }


def _proc_ids(proc):
    pid = proc.get("pid") or proc.get("process_id") or proc.get("process_identifier") or 0
    ppid = proc.get("ppid") or proc.get("parent_id") or proc.get("parent_process_id") or 0
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        pid = 0
    try:
        ppid = int(ppid)
    except (TypeError, ValueError):
        ppid = 0
    return pid, ppid


def _processes(report):
    beh = report.get("behavior") or {}
    procs = beh.get("processes") or report.get("processes") or []
    return procs if isinstance(procs, list) else []


def parse_report(path):
    """Parse one report -> list of per-process enriched call sequences."""
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        report = json.load(fh)
    per_process = []
    for proc in _processes(report):
        pid, ppid = _proc_ids(proc)
        calls = proc.get("calls") or proc.get("api_calls") or []
        seq = [_norm_call(c, pid, ppid) for c in calls if isinstance(c, dict) and (c.get("api") or c.get("name"))]
        if seq:
            per_process.append(seq)
    return per_process


def load_metadata(meta_csv):
    import pandas as pd
    df = pd.read_csv(meta_csv, dtype=str).fillna("")
    df.columns = [c.strip().lower() for c in df.columns]
    if not {"sha256", "label"}.issubset(df.columns):
        raise ValueError("data/metadata.csv must contain at least sha256,label")
    return df


def build(reports_dir, meta_csv, out_pkl, min_trace=50):
    df = load_metadata(meta_csv)
    samples, missing, too_short = [], 0, 0
    for _, row in df.iterrows():
        sha, label = row["sha256"], row["label"]
        path = next((p for p in (os.path.join(reports_dir, label, f"{sha}.json"),
                                 os.path.join(reports_dir, f"{sha}.json")) if os.path.exists(p)), None)
        if path is None:
            missing += 1
            continue
        try:
            procs = parse_report(path)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] failed to parse {sha}: {e}", file=sys.stderr)
            continue
        trace_len = sum(len(p) for p in procs)
        if trace_len < min_trace:
            too_short += 1
            continue
        samples.append({"sha256": sha, "label": label,
                        "family": row.get("family", "") or "unknown",
                        "first_seen": row.get("first_seen", ""),
                        "processes": procs, "trace_len": trace_len})
    with open(out_pkl, "wb") as fh:
        pickle.dump(samples, fh)
    print(f"[parse] usable={len(samples)} missing_report={missing} "
          f"too_short(<{min_trace})={too_short} -> {out_pkl}")
    return samples


def main(argv=None):
    ap = argparse.ArgumentParser(description="Parse sandbox reports to enriched API sequences")
    ap.add_argument("--reports", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--out", default="data/samples.pkl")
    ap.add_argument("--min-trace", type=int, default=50)
    args = ap.parse_args(argv)
    build(args.reports, args.metadata, args.out, args.min_trace)


if __name__ == "__main__":
    main()
