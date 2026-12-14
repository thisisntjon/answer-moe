"""Immutable SHA-256 Content-Addressable Store (CAS) and Quarantine vault (M5)."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from answer_moe.config import get_cas_dir, get_quarantine_dir

DEFAULT_CAS_DIR = get_cas_dir()
DEFAULT_QUARANTINE_DIR = get_quarantine_dir()
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class LocalCAS:
    """Content-addressed raw byte store verifying byte custody without declaring truth."""

    def __init__(self, cas_dir: Path = DEFAULT_CAS_DIR) -> None:
        self.cas_dir = cas_dir

    def _blob_path(self, sha256_hex: str) -> Path:
        norm = sha256_hex.strip().lower()
        if not _SHA256_HEX_RE.fullmatch(norm):
            raise ValueError(f"Invalid SHA-256 hex digest for CAS path: {sha256_hex!r}")
        return self.cas_dir / "sha256" / norm[:2] / f"{norm}.bin"

    def archive_bytes(self, raw_bytes: bytes, source_uri: str) -> tuple[str, Path]:
        """Atomically persist raw source bytes and metadata sidecar; return (sha256, path)."""
        digest = hashlib.sha256(raw_bytes).hexdigest()
        target = self._blob_path(digest)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            tmp = target.with_suffix(".tmp")
            tmp.write_bytes(raw_bytes)
            tmp.replace(target)
        meta_path = target.with_suffix(".meta.json")
        if not meta_path.exists():
            meta = {
                "sha256": digest,
                "source_uri": source_uri,
                "byte_length": len(raw_bytes),
                "archived_at": datetime.now(timezone.utc).isoformat(),
                "claim_truth": "not_assessed",
                "assurance": "SHA-256 proves local byte custody only; it does not establish scientific truth.",
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return digest, target

    def verify(self, sha256_hex: str) -> bool:
        """Re-read stored bytes from disk and confirm exact SHA-256 integrity."""
        target = self._blob_path(sha256_hex)
        if not target.exists():
            return False
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        return actual == sha256_hex.strip().lower()

    def read_bytes(self, sha256_hex: str) -> bytes:
        target = self._blob_path(sha256_hex)
        if not target.exists():
            raise FileNotFoundError(f"CAS object missing: {sha256_hex}")
        raw = target.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha256_hex.strip().lower():
            raise ValueError(f"CAS byte corruption detected for {sha256_hex}")
        return raw


def write_quarantine_receipt(
    item_id: str,
    verdict: str,
    reason: str,
    payload: dict[str, Any],
    *,
    quarantine_dir: Path = DEFAULT_QUARANTINE_DIR,
) -> Path:
    """Persist rejected/abstained/unentailed items with full audit trail (TABU-MOE-05)."""
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in item_id)[:80]
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = quarantine_dir / f"{ts}_{verdict.lower()}_{safe_id}.json"
    receipt = {
        "item_id": item_id,
        "verdict": verdict,
        "reason": reason,
        "quarantined_at": datetime.now(timezone.utc).isoformat(),
        "payload": payload,
    }
    out_path.write_text(json.dumps(receipt, indent=2, default=str), encoding="utf-8")
    return out_path
