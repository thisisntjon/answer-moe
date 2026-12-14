"""Preemptive bounded command runner with Windows Job Object tree cleanup & independent PID proof.

Standalone stdlib implementation (zero reliance on external runner helpers).
On Windows: spawns the child CREATE_SUSPENDED, assigns it to a Job Object configured with
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE before resuming its main thread, enforces a strict wall-clock
timeout (<=885s, leaving 15s teardown room inside the 900s PLAN hard cap), terminates the entire owned
job tree on timeout (exit 124), and independently verifies zero live owned/descendant PIDs using Win32
CreateToolhelp32Snapshot + GetProcessTimes creation timestamps.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_BOUND_SECONDS = 885  # Leaves >=15s teardown margin strictly inside the 900s PLAN hard cap

if os.name == "nt":
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    CREATE_SUSPENDED = 0x00000004
    CREATE_NEW_PROCESS_GROUP = 0x00000200
    TH32CS_SNAPPROCESS = 0x00000002
    TH32CS_SNAPTHREAD = 0x00000004
    THREAD_SUSPEND_RESUME = 0x0002
    PROCESS_SET_QUOTA = 0x0100
    PROCESS_TERMINATE = 0x0001
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    class _FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
        )]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    class _THREADENTRY32(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ThreadID", wintypes.DWORD),
            ("th32OwnerProcessID", wintypes.DWORD),
            ("tpBasePri", wintypes.LONG),
            ("tpDeltaPri", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
        ]

    _kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.TerminateJobObject.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    _kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    _kernel32.Process32FirstW.restype = wintypes.BOOL
    _kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    _kernel32.Process32NextW.restype = wintypes.BOOL
    _kernel32.Thread32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(_THREADENTRY32)]
    _kernel32.Thread32First.restype = wintypes.BOOL
    _kernel32.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(_THREADENTRY32)]
    _kernel32.Thread32Next.restype = wintypes.BOOL
    _kernel32.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenThread.restype = wintypes.HANDLE
    _kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
    _kernel32.ResumeThread.restype = wintypes.DWORD
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.GetProcessTimes.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
    ]
    _kernel32.GetProcessTimes.restype = wintypes.BOOL


def _process_creation_time(pid: int) -> int | None:
    """Return kernel process creation timestamp (100ns FILETIME on Windows, or starttime on POSIX) to defeat PID reuse."""
    if os.name == "nt":
        hp = _kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not hp:
            return None
        try:
            ct, et, kt, ut = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
            if not _kernel32.GetProcessTimes(hp, ctypes.byref(ct), ctypes.byref(et), ctypes.byref(kt), ctypes.byref(ut)):
                return None
            return (int(ct.dwHighDateTime) << 32) | int(ct.dwLowDateTime)
        finally:
            _kernel32.CloseHandle(hp)
    try:
        stat_txt = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
        return int(stat_txt[stat_txt.rfind(")") + 2 :].split()[19])
    except Exception:
        return None


def snapshot_processes() -> dict[str, Any]:
    """Fail-closed system process snapshot returning pid -> {ppid, exe} plus exact OS status."""
    if os.name == "nt":
        snap = _kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if not snap or snap == INVALID_HANDLE_VALUE:
            err = ctypes.get_last_error()
            return {"ok": False, "last_error": err, "total_processes": 0, "processes": {}}
        procs: dict[int, dict[str, Any]] = {}
        try:
            entry = _PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            ok = bool(_kernel32.Process32FirstW(snap, ctypes.byref(entry)))
            err = ctypes.get_last_error() if not ok else 0
            while ok:
                procs[int(entry.th32ProcessID)] = {
                    "ppid": int(entry.th32ParentProcessID),
                    "exe": str(entry.szExeFile),
                }
                ok = bool(_kernel32.Process32NextW(snap, ctypes.byref(entry)))
        finally:
            _kernel32.CloseHandle(snap)
        return {"ok": len(procs) > 0, "last_error": err, "total_processes": len(procs), "processes": procs}

    # POSIX fallback (/proc)
    procs = {}
    proc_root = Path("/proc")
    if proc_root.exists():
        for p in proc_root.iterdir():
            if not p.name.isdigit():
                continue
            try:
                stat_txt = (p / "stat").read_text(encoding="utf-8", errors="ignore")
                rparen = stat_txt.rfind(")")
                exe = stat_txt[stat_txt.find("(") + 1 : rparen]
                ppid = int(stat_txt[rparen + 2 :].split()[1])
                procs[int(p.name)] = {"ppid": ppid, "exe": exe}
            except Exception:
                continue
    return {"ok": len(procs) > 0, "last_error": 0, "total_processes": len(procs), "processes": procs}


def find_descendants(root_pid: int, procs: dict[int, dict[str, Any]]) -> set[int]:
    """Return all transitive child PIDs currently rooted at root_pid."""
    children_by_parent: dict[int, list[int]] = {}
    for pid, info in procs.items():
        children_by_parent.setdefault(int(info["ppid"]), []).append(pid)
    found: set[int] = set()
    stack = [root_pid]
    while stack:
        cur = stack.pop()
        for child in children_by_parent.get(cur, ()):
            if child not in found and child != root_pid:
                found.add(child)
                stack.append(child)
    return found


def verify_pids_dead(
    tracked_pids: set[int],
    *,
    pid_identities: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Independently verify that zero tracked owned PIDs remain alive (defeats OS PID reuse via exe/ppid/creation_time)."""
    snap = snapshot_processes()
    if not snap["ok"] or snap["total_processes"] <= 0:
        return {
            "cleanup_verified": False,
            "snapshot_ok": False,
            "last_error": snap["last_error"],
            "total_system_processes": snap["total_processes"],
            "tracked_pids": sorted(tracked_pids),
            "live_owned_pids": sorted(tracked_pids),
            "recycled_pids_excluded": {},
        }
    procs = snap["processes"]
    live: list[int] = []
    recycled: dict[str, dict[str, Any]] = {}
    ident_map = pid_identities or {}
    for pid in sorted(tracked_pids):
        if pid not in procs:
            continue
        cur = procs[pid]
        orig = ident_map.get(pid)
        if orig is not None:
            cur_ct = _process_creation_time(pid)
            orig_ct = orig.get("creation_time")
            same_exe = str(cur.get("exe", "")).lower() == str(orig.get("exe", "")).lower()
            same_ct = (orig_ct is not None and cur_ct is not None and cur_ct == orig_ct)
            if (orig_ct is not None and cur_ct is not None and cur_ct != orig_ct) or not same_exe:
                recycled[str(pid)] = {"observed": orig, "current": {**cur, "creation_time": cur_ct}}
                continue
            if orig_ct is None and not same_exe:
                recycled[str(pid)] = {"observed": orig, "current": cur}
                continue
            _ = same_ct
        live.append(pid)
    return {
        "cleanup_verified": len(live) == 0,
        "snapshot_ok": True,
        "last_error": snap["last_error"],
        "total_system_processes": snap["total_processes"],
        "tracked_pids": sorted(tracked_pids),
        "live_owned_pids": live,
        "live_details": {str(pid): procs[pid] for pid in live},
        "recycled_pids_excluded": recycled,
    }


def _resume_process_threads_win32(pid: int) -> int:
    snap = _kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)
    if not snap or snap == INVALID_HANDLE_VALUE:
        raise OSError(f"CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD) failed: err={ctypes.get_last_error()}")
    resumed = 0
    try:
        te = _THREADENTRY32()
        te.dwSize = ctypes.sizeof(_THREADENTRY32)
        ok = bool(_kernel32.Thread32First(snap, ctypes.byref(te)))
        while ok:
            if int(te.th32OwnerProcessID) == pid:
                hthread = _kernel32.OpenThread(THREAD_SUSPEND_RESUME, False, te.th32ThreadID)
                if hthread:
                    try:
                        prev = _kernel32.ResumeThread(hthread)
                        if prev != 0xFFFFFFFF:
                            resumed += 1
                    finally:
                        _kernel32.CloseHandle(hthread)
            ok = bool(_kernel32.Thread32Next(snap, ctypes.byref(te)))
    finally:
        _kernel32.CloseHandle(snap)
    if resumed <= 0:
        raise RuntimeError(f"Failed to resume suspended primary thread for pid={pid}")
    return resumed


def run_bounded_command(
    command: list[str],
    *,
    seconds: float,
    output_dir: Path,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute command under strict wall-clock cap + Job Object cleanup + independent PID verification."""
    if not command:
        raise ValueError("Command must not be empty.")
    if seconds <= 0 or seconds > MAX_BOUND_SECONDS:
        raise ValueError(f"seconds must be in (0, {MAX_BOUND_SECONDS}], got {seconds}")

    output_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = output_dir / "stdout.log"
    stderr_path = output_dir / "stderr.log"
    receipt_path = output_dir / "BOUND_RECEIPT.json"

    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()
    deadline = t0 + seconds

    observed_pids: set[int] = set()
    observed_identities: dict[int, dict[str, Any]] = {}
    timed_out = False
    job_handle = None
    proc: subprocess.Popen[bytes] | None = None
    exit_code = -1

    def _record_pid(pid: int, procs_map: dict[int, dict[str, Any]] | None = None) -> None:
        observed_pids.add(pid)
        if pid not in observed_identities:
            info = (procs_map or {}).get(pid, {})
            observed_identities[pid] = {
                "exe": str(info.get("exe", "")),
                "ppid": int(info.get("ppid", -1)),
                "creation_time": _process_creation_time(pid),
            }

    with stdout_path.open("wb") as out_f, stderr_path.open("wb") as err_f:
        if os.name == "nt":
            job_handle = _kernel32.CreateJobObjectW(None, None)
            if not job_handle:
                raise OSError(f"CreateJobObjectW failed: err={ctypes.get_last_error()}")
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not _kernel32.SetInformationJobObject(
                job_handle,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                ctypes.byref(info),
                ctypes.sizeof(info),
            ):
                err = ctypes.get_last_error()
                _kernel32.CloseHandle(job_handle)
                raise OSError(f"SetInformationJobObject failed: err={err}")

            proc = subprocess.Popen(
                command,
                cwd=str(cwd) if cwd else None,
                env=env,
                stdout=out_f,
                stderr=err_f,
                creationflags=CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP,
            )
            _record_pid(proc.pid)
            hproc = _kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, proc.pid)
            if not hproc:
                err = ctypes.get_last_error()
                proc.kill()
                _kernel32.CloseHandle(job_handle)
                raise OSError(f"OpenProcess({proc.pid}) failed: err={err}")
            try:
                if not _kernel32.AssignProcessToJobObject(job_handle, hproc):
                    err = ctypes.get_last_error()
                    proc.kill()
                    _kernel32.CloseHandle(job_handle)
                    raise OSError(f"AssignProcessToJobObject({proc.pid}) failed: err={err}")
            finally:
                _kernel32.CloseHandle(hproc)
            _resume_process_threads_win32(proc.pid)
        else:
            proc = subprocess.Popen(
                command,
                cwd=str(cwd) if cwd else None,
                env=env,
                stdout=out_f,
                stderr=err_f,
                start_new_session=True,
            )
            _record_pid(proc.pid)

        try:
            init_snap = snapshot_processes()
            if init_snap["ok"] and proc.pid in init_snap["processes"]:
                observed_identities[proc.pid]["exe"] = str(init_snap["processes"][proc.pid]["exe"])
                observed_identities[proc.pid]["ppid"] = int(init_snap["processes"][proc.pid]["ppid"])
            next_scan = t0 + 0.1
            while True:
                rc = proc.poll()
                now = time.monotonic()
                if now >= next_scan:
                    snap = snapshot_processes()
                    if snap["ok"]:
                        for dpid in find_descendants(proc.pid, snap["processes"]):
                            _record_pid(dpid, snap["processes"])
                    next_scan = now + 0.2
                if rc is not None:
                    exit_code = int(rc)
                    break
                if now >= deadline:
                    timed_out = True
                    snap = snapshot_processes()
                    if snap["ok"]:
                        for dpid in find_descendants(proc.pid, snap["processes"]):
                            _record_pid(dpid, snap["processes"])
                    if os.name == "nt" and job_handle:
                        _kernel32.TerminateJobObject(job_handle, 124)
                        _kernel32.CloseHandle(job_handle)
                        job_handle = None
                    else:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    exit_code = 124
                    break
                time.sleep(0.05)
        finally:
            if os.name == "nt" and job_handle:
                # Closing the job handle triggers JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE on any stragglers
                _kernel32.CloseHandle(job_handle)
                job_handle = None

    # Allow OS kernel process table to reap terminated handles, then verify independently
    time.sleep(0.25)
    cleanup = verify_pids_dead(observed_pids, pid_identities=observed_identities)
    elapsed_s = round(time.monotonic() - t0, 3)

    receipt = {
        "schema": "answer_moe_bounded_command_v1",
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "seconds_limit": seconds,
        "elapsed_s": elapsed_s,
        "timed_out": timed_out,
        "exit_code": exit_code,
        "child_pid": proc.pid if proc else None,
        "command": list(command),
        "cwd": str(cwd) if cwd else os.getcwd(),
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
        "cleanup_proof": cleanup,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a command under a hard wall-clock cap with Job Object cleanup.")
    parser.add_argument("--seconds", type=float, default=885.0, help=f"Hard wall-clock limit (<= {MAX_BOUND_SECONDS}s).")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for BOUND_RECEIPT.json and logs.")
    parser.add_argument("--cwd", type=Path, default=None, help="Optional working directory.")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command to run (prefix with --).")
    args = parser.parse_args(argv)
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("No command specified after --.")
    receipt = run_bounded_command(cmd, seconds=args.seconds, output_dir=args.output, cwd=args.cwd)
    if not receipt["cleanup_proof"]["cleanup_verified"]:
        print("CLEANUP VERIFICATION FAILED:", json.dumps(receipt["cleanup_proof"]), file=sys.stderr)
        return 125
    return int(receipt["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
