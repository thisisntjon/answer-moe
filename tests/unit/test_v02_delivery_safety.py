"""CPU-only native safety tests: fail-closed VRAM telemetry & Job Object bounded command cleanup."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from answer_moe.config import REPO_ROOT
from answer_moe.model_rack.gpu_lease import VRAMSnapshot, check_vram_headroom

sys.path.insert(0, str(REPO_ROOT / "tools"))
from bounded_command import run_bounded_command, verify_pids_dead  # noqa: E402


@pytest.mark.parametrize(
    "bad_snap",
    [
        VRAMSnapshot(used_mb=0, total_mb=0),       # nvidia-smi failure sentinel
        VRAMSnapshot(used_mb=-1, total_mb=12282),  # negative used_mb
        VRAMSnapshot(used_mb=0, total_mb=-512),    # negative total_mb
        VRAMSnapshot(used_mb=13000, total_mb=12282),  # inconsistent used > total
    ],
)
def test_vram_headroom_fails_closed_on_missing_or_invalid_measurement(bad_snap: VRAMSnapshot) -> None:
    """Missing (0/0), negative, or inconsistent VRAM telemetry MUST abort spawn fail-closed."""
    with pytest.raises(RuntimeError, match="Unavailable or invalid GPU VRAM measurement"):
        check_vram_headroom(int(2.0e9), snapshot=bad_snap, max_safe_vram_mb=11600)


def test_vram_headroom_rejects_tiny_total_and_accepts_valid_empty_gpu() -> None:
    """Total VRAM below reserve margin fails closed, while valid empty GPU (0 / 12282 MiB) succeeds."""
    with pytest.raises(RuntimeError, match="Insufficient GPU VRAM headroom"):
        check_vram_headroom(int(1.0e8), snapshot=VRAMSnapshot(used_mb=0, total_mb=200), max_safe_vram_mb=11600)

    ok = check_vram_headroom(int(4.94e9), snapshot=VRAMSnapshot(used_mb=0, total_mb=12282), max_safe_vram_mb=11600)
    assert ok["used_mb"] == 0
    assert ok["total_mb"] == 12282
    assert ok["projected_mb"] <= 11600


def test_bounded_command_normal_completion_and_receipt(tmp_path: Path) -> None:
    """Normal fast command exits 0, records BOUND_RECEIPT.json, and verifies 0 live owned PIDs."""
    out_dir = tmp_path / "bound_normal"
    receipt = run_bounded_command(
        [sys.executable, "-c", "print('bounded_ok')"],
        seconds=15.0,
        output_dir=out_dir,
    )
    assert receipt["exit_code"] == 0
    assert receipt["timed_out"] is False
    assert receipt["cleanup_proof"]["cleanup_verified"] is True
    assert receipt["cleanup_proof"]["snapshot_ok"] is True
    assert receipt["cleanup_proof"]["total_system_processes"] > 0
    assert receipt["cleanup_proof"]["live_owned_pids"] == []
    assert "bounded_ok" in (out_dir / "stdout.log").read_text(encoding="utf-8")
    assert (out_dir / "BOUND_RECEIPT.json").exists()


def test_bounded_command_preemptive_timeout_kills_grandchild_tree(tmp_path: Path) -> None:
    """A 1s hard cap preemptively kills both the child and a deliberately spawned sleeping grandchild."""
    pid_file = tmp_path / "grandchild_pid.txt"
    spawner = (
        "import pathlib, subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8'); "
        "time.sleep(60)"
    )
    out_dir = tmp_path / "bound_timeout"
    receipt = run_bounded_command(
        [sys.executable, "-c", spawner],
        seconds=1.2,
        output_dir=out_dir,
    )
    assert receipt["exit_code"] == 124
    assert receipt["timed_out"] is True
    assert receipt["elapsed_s"] < 8.0
    assert receipt["cleanup_proof"]["cleanup_verified"] is True
    assert receipt["cleanup_proof"]["live_owned_pids"] == []

    # Independently verify BOTH child PID and grandchild PID written to disk are dead!
    assert pid_file.exists(), "Child did not spawn grandchild before timeout"
    grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
    indep = verify_pids_dead({int(receipt["child_pid"]), grandchild_pid})
    assert indep["snapshot_ok"] is True
    assert indep["cleanup_verified"] is True
    assert indep["live_owned_pids"] == []
    parsed = json.loads((out_dir / "BOUND_RECEIPT.json").read_text(encoding="utf-8"))
    assert parsed["timed_out"] is True


def test_verify_pids_dead_distinguishes_recycled_pid_from_live_owned_pid() -> None:
    """OS PID reuse (different exe + creation_time) is excluded cleanly while a live owned PID still fails closed."""
    import os
    from bounded_command import _process_creation_time, snapshot_processes

    my_pid = os.getpid()
    snap = snapshot_processes()
    assert snap["ok"] is True and my_pid in snap["processes"]
    my_exe = snap["processes"][my_pid]["exe"]
    my_ct = _process_creation_time(my_pid)

    # Same PID + same exe + same creation_time -> MUST report live (fail closed!)
    still_live = verify_pids_dead({my_pid}, pid_identities={my_pid: {"exe": my_exe, "creation_time": my_ct}})
    assert still_live["cleanup_verified"] is False
    assert still_live["live_owned_pids"] == [my_pid]

    # Same PID but different observed exe + stale creation_time (simulating OS PID reuse) -> excluded cleanly
    recycled = verify_pids_dead({my_pid}, pid_identities={my_pid: {"exe": "nvidia-smi.exe", "creation_time": 12345}})
    assert recycled["cleanup_verified"] is True
    assert recycled["live_owned_pids"] == []
    assert str(my_pid) in recycled["recycled_pids_excluded"]


def test_bounded_command_enforces_885s_cap_inside_900s_plan(tmp_path: Path) -> None:
    """M1: Reject any timeout exceeding MAX_BOUND_SECONDS=885 (leaving >=15s teardown inside 900s PLAN cap)."""
    from bounded_command import MAX_BOUND_SECONDS

    assert MAX_BOUND_SECONDS == 885
    for over in (886.0, 900.0, 1500.0):
        with pytest.raises(ValueError, match="885"):
            run_bounded_command([sys.executable, "-c", "print(1)"], seconds=over, output_dir=tmp_path / "over")
