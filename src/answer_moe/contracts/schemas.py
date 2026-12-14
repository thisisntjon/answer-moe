"""Frozen Pydantic v2 boundary contracts for all Answer-Finder MoE seams (M0)."""

from __future__ import annotations

import ipaddress
import re
import unicodedata
from datetime import date, datetime, timezone
from typing import Any, Literal, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from answer_moe.contracts.budget import (
    ANSWER_PACKET_MAX_TOKENS,
    MIN_PACKET_BUDGET,
    TIER1_MAX_TOKENS,
    count_json_tokens,
)

EpistemicState = Literal[
    "REPORTED", "OBSERVED", "DERIVED", "REPLICATED", "CONTESTED", "SUPERSEDED", "UNKNOWN"
]
MemoryNetwork = Literal["WORLD", "EXPERIENCE", "OBSERVATION", "OPINION"]
TaskClass = Literal[
    "LOCAL_ONLY", "TARGETED_LOOKUP", "DEEP_PEOPLE_AND_REPO_HUNT", "ARCHITECTURE_DECISION"
]
ExpertName = Literal[
    "asta_academic", "github_code", "people_radar", "combinator", "skeptic_falsifier"
]
SiloName = Literal["the_library", "rsi_knowledge", "fort_knox", "wiki_zim", "living_inventory"]
RecordType = Literal[
    "CARD", "ASSET", "CLAIM", "SEED_CLAIM", "WIKI_ARTICLE", "PERSON_PROFILE", "REPO_CARD",
    "BORROWING_RECEIPT", "QUESTION", "TABU_RULE"
]

SEO_BLOCKED_HOSTS = frozenset({
    "geeksforgeeks.org",
    "w3schools.com",
    "analyticsvidhya.com",
    "towardsdatascience.com",
    "medium.com",
    "dev.to",
    "hackernoon.com",
    "kd-nuggets.com",
    "kdnuggets.com",
    "toolify.ai",
    "theresanaiforthat.com",
    "aitoolsdirectory.com",
})

_REDIRECT_SHORTENER_HOSTS = frozenset({
    "bit.ly",
    "t.co",
    "tinyurl.com",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_OBFUSCATED_IP_RE = re.compile(r"^(?:0x[0-9a-f]+|0[0-7]+|[0-9]+)(?:\.(?:0x[0-9a-f]+|0[0-7]+|[0-9]+)){0,3}$")


def _validate_primary_uri(uri: str, *, allow_local: bool = True) -> str:
    if not isinstance(uri, str) or _CTRL_CHAR_RE.search(uri):
        raise ValueError("Control characters disallowed in source_uri")
    cleaned = uri.strip()
    if not cleaned:
        raise ValueError("source_uri must be non-empty")
    lower = cleaned.lower()
    if lower.startswith(("http://", "https://")):
        parsed = urlparse(cleaned)
        netloc = parsed.netloc
        if not netloc or "@" in netloc or "\\" in netloc or "%" in netloc:
            raise ValueError(f"Unsafe authority/userinfo/encoding in source_uri: {cleaned}")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("Embedded credentials/userinfo disallowed in source_uri")
        if any(ord(ch) > 127 for ch in netloc):
            raise ValueError(f"Non-ASCII/IDN host blocked by TABU-MOE-05: {netloc}")
        raw_host = (parsed.hostname or "").lower()
        if not raw_host or raw_host.startswith(".") or ".." in raw_host:
            raise ValueError(f"Missing or malformed host in source_uri: {cleaned}")
        host = unicodedata.normalize("NFKC", raw_host).rstrip(".")
        if not host or any(lbl.startswith("xn--") for lbl in host.split(".")):
            raise ValueError(f"Punycode/IDN host blocked by TABU-MOE-05: {host}")
        if host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".home.arpa")):
            raise ValueError(f"Local/internal SSRF host blocked by TABU-MOE-05: {host}")
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            if _OBFUSCATED_IP_RE.fullmatch(host):
                raise ValueError(f"Obfuscated numeric IP host blocked by TABU-MOE-05: {host}")
        else:
            target = ip.ipv4_mapped if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped else ip
            if (
                not target.is_global
                or target.is_private
                or target.is_loopback
                or target.is_link_local
                or target.is_multicast
                or target.is_reserved
                or target.is_unspecified
            ):
                raise ValueError(f"Non-public/SSRF IP address blocked by TABU-MOE-05: {host}")
        if any(host == b or host.endswith("." + b) for b in SEO_BLOCKED_HOSTS):
            raise ValueError(f"SEO/aggregator domain blocked by TABU-MOE-05: {host}")
        if any(host == s or host.endswith("." + s) for s in _REDIRECT_SHORTENER_HOSTS) or (
            (host == "google.com" or host.endswith(".google.com")) and parsed.path.rstrip("/") == "/url"
        ):
            raise ValueError(f"URL shortener/open-redirect blocked by TABU-MOE-05: {host}")
        return cleaned
    if allow_local and lower.startswith(("local://", "zim://", "cas://")):
        return cleaned
    raise ValueError(f"Unsupported or non-canonical source_uri: {cleaned}")


class FrozenContract(BaseModel):
    """Strict immutable base class preventing silent cross-module contract drift."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ProvenanceAnchor(FrozenContract):
    """Immutable primary-source citation binding (TABU-MOE-05)."""

    source_uri: str
    source_sha256: str
    verbatim_quote: str = Field(min_length=12, max_length=600)
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    is_primary_source: bool = True

    @field_validator("source_uri")
    @classmethod
    def _check_uri(cls, value: str) -> str:
        return _validate_primary_uri(value, allow_local=True)

    @field_validator("source_sha256")
    @classmethod
    def _check_sha256(cls, value: str) -> str:
        norm = value.strip().lower()
        if not _SHA256_RE.match(norm):
            raise ValueError("source_sha256 must be a 64-char lowercase hex digest")
        return norm


class Tier1Card(FrozenContract):
    """Token-bounded (<=150 cl100k_base tokens) federated discovery card (TABU-MOE-06)."""

    record_id: str = Field(min_length=1, max_length=160)
    silo: SiloName
    record_type: RecordType
    title: str = Field(min_length=1, max_length=180)
    summary: str = Field(min_length=1, max_length=420)
    epistemic_state: EpistemicState = "REPORTED"
    claim_truth: Literal["not_assessed"] = "not_assessed"
    score: float = Field(ge=0.0)
    stale: bool = False
    source_uri: str
    token_count: int = Field(ge=1, le=TIER1_MAX_TOKENS)

    @model_validator(mode="after")
    def _verify_token_budget(self) -> "Tier1Card":
        payload = self.model_dump(mode="json", exclude={"token_count"})
        actual = count_json_tokens(payload)
        if actual > TIER1_MAX_TOKENS:
            raise ValueError(f"Tier1Card exceeds {TIER1_MAX_TOKENS} tokens ({actual})")
        return self


class VerifiedRecord(FrozenContract):
    """Bi-temporal non-claiming inventory atom (Graphiti + Hindsight + TheLibrary)."""

    record_id: str = Field(min_length=1, max_length=160)
    record_type: Literal["CLAIM", "PERSON_PROFILE", "REPO_CARD", "BORROWING_RECEIPT", "QUESTION"]
    memory_network: MemoryNetwork
    claim_truth: Literal["not_assessed"] = "not_assessed"
    epistemic_state: EpistemicState = "REPORTED"
    statement: str = Field(min_length=10, max_length=500)
    scope: str = Field(min_length=3, max_length=300)
    falsifier: str = Field(min_length=3, max_length=300)
    caveats: list[str] = Field(default_factory=list)
    entailment_verdict: Literal["ENTAILED", "ABSTAINED", "QUARANTINED"]
    entailment_verifier: str = "bespoke-minicheck:7b"
    provenance: ProvenanceAnchor
    valid_at: date
    invalid_at: Optional[date] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    expired_at: Optional[datetime] = None
    superseded_by: Optional[str] = None
    ttl_days: int = Field(ge=1, le=3650)

    @model_validator(mode="after")
    def _check_temporal_bounds(self) -> "VerifiedRecord":
        if self.invalid_at is not None and self.invalid_at < self.valid_at:
            raise ValueError("invalid_at cannot precede valid_at")
        if self.epistemic_state == "SUPERSEDED" and not self.superseded_by:
            raise ValueError("SUPERSEDED records require superseded_by")
        return self


class PersonProfile(FrozenContract):
    """Tracked researcher / lab / open-source builder with staleness TTL."""

    entity_id: str = Field(min_length=1, max_length=120)
    name: str = Field(min_length=2, max_length=200)
    pillar: str = Field(min_length=2, max_length=80)
    watch_urls: list[str] = Field(min_length=1)
    license: str = Field(min_length=1, max_length=80)
    borrow_pattern: str = Field(min_length=10, max_length=600)
    hardware_fit: str = Field(min_length=3, max_length=300)
    target_modules: list[str] = Field(min_length=1)
    claim_truth: Literal["not_assessed"] = "not_assessed"
    epistemic_modality: Literal["reported", "observed", "replicated"] = "reported"
    valid_at: date
    invalid_at: Optional[date] = None
    created_at: date
    expired_at: Optional[date] = None
    ttl_days: int = Field(ge=1, le=3650)

    @field_validator("watch_urls")
    @classmethod
    def _check_urls(cls, urls: list[str]) -> list[str]:
        return [_validate_primary_uri(u, allow_local=False) for u in urls]


class TabuRule(FrozenContract):
    """Negative-memory immune constraint blocking known failure archetypes."""

    tabu_id: str = Field(min_length=1, max_length=120)
    name: str = Field(min_length=2, max_length=160)
    source_silo: SiloName = "living_inventory"
    severity: Literal["CRITICAL", "HIGH", "MEDIUM", "ADVISORY"]
    empirical_source: str = Field(min_length=3, max_length=500)
    forbidden_pattern: str = Field(min_length=3, max_length=400)
    forbidden_regex: Optional[str] = None
    mandatory_guardrail: str = Field(min_length=5, max_length=500)
    domain: str = Field(default="global", min_length=1, max_length=64)


class TabuCheckResult(FrozenContract):
    """Result of deterministic pre-flight Tabu validation."""

    passed: bool
    checked_rules: int = Field(ge=0)
    violations: list[dict[str, str]] = Field(default_factory=list)
    warnings: list[dict[str, str]] = Field(default_factory=list)


class QuerySpec(FrozenContract):
    """Inbound query contract validated before routing."""

    question: str = Field(min_length=3, max_length=512)
    task_class_hint: Optional[TaskClass] = None
    require_fresh: bool = False
    allow_external: bool = True
    allow_frontier: bool = False
    max_tokens: int = Field(default=ANSWER_PACKET_MAX_TOKENS, ge=MIN_PACKET_BUDGET, le=ANSWER_PACKET_MAX_TOKENS)


class RoutingPlan(FrozenContract):
    """Deterministic static task-class routing plan with hard circuit breakers."""

    task_class: TaskClass
    local_sufficient: bool
    experts_to_run: list[ExpertName] = Field(default_factory=list)
    max_experts: int = Field(ge=0, le=5)
    max_external_calls: int = Field(ge=0, le=25)
    max_turns: int = Field(default=2, ge=1, le=6)
    max_output_tokens: int = Field(default=ANSWER_PACKET_MAX_TOKENS, ge=MIN_PACKET_BUDGET, le=ANSWER_PACKET_MAX_TOKENS)
    local_model: str = "none"
    allow_frontier_escalation: bool = False
    rationale: str = Field(min_length=5, max_length=400)

    @model_validator(mode="after")
    def _enforce_tabu_routing_invariants(self) -> "RoutingPlan":
        if self.local_sufficient:
            if self.experts_to_run or self.max_external_calls > 0:
                raise ValueError("TABU-MOE-02: local_sufficient=True forbids external experts/calls")
        else:
            if self.experts_to_run and "skeptic_falsifier" not in self.experts_to_run:
                raise ValueError("TABU-MOE-03: skeptic_falsifier is mandatory whenever external experts run")
            if len(self.experts_to_run) > self.max_experts:
                raise ValueError("experts_to_run exceeds max_experts circuit breaker")
        return self


class ScoutFinding(FrozenContract):
    """Read-only output emitted by an external specialist scout before airlock verification."""

    expert_name: ExpertName
    record_type: Literal["CLAIM", "PERSON_PROFILE", "REPO_CARD", "BORROWING_RECEIPT"]
    title: str = Field(min_length=2, max_length=200)
    statement: str = Field(min_length=10, max_length=500)
    scope: str = Field(min_length=3, max_length=300)
    falsifier: str = Field(min_length=3, max_length=300)
    caveats: list[str] = Field(default_factory=list)
    provenance: ProvenanceAnchor
    license_type: str = "unknown"
    borrow_verdict: Literal["BORROW", "COMBINE", "SKIP", "WATCH"] = "WATCH"


class SiloStatus(FrozenContract):
    """Read-only health check receipt for one federated local silo."""

    silo_id: SiloName
    path: str
    available: bool
    read_only_verified: bool
    record_count: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)
    detail: str = ""


class AnswerPacket(FrozenContract):
    """Final token-bounded (<=1,500 tokens) decision artifact for agents & humans."""

    question: str = Field(min_length=3, max_length=512)
    routing_plan: RoutingPlan
    local_hits_used: list[str] = Field(default_factory=list)
    answer_summary: str = Field(min_length=5)
    people_and_repos_to_borrow: list[dict[str, Any]] = Field(default_factory=list)
    skeptic_caveats: list[str] = Field(default_factory=list)
    active_tabu_warnings: list[str] = Field(default_factory=list)
    recommended_next_experiment: str = Field(min_length=5)
    provenance_anchors: list[ProvenanceAnchor] = Field(default_factory=list)
    claim_truth: Literal["not_assessed"] = "not_assessed"
    elapsed_ms: float = Field(ge=0.0)
    token_count: int = Field(ge=1, le=ANSWER_PACKET_MAX_TOKENS)

    @model_validator(mode="after")
    def _enforce_packet_invariants(self) -> "AnswerPacket":
        if self.routing_plan.experts_to_run and not self.skeptic_caveats:
            raise ValueError("TABU-MOE-03: skeptic_caveats cannot be empty when external experts ran")
        if self.token_count > self.routing_plan.max_output_tokens:
            raise ValueError(
                f"AnswerPacket token_count ({self.token_count}) exceeds budget ({self.routing_plan.max_output_tokens})"
            )
        actual = count_json_tokens(self.model_dump(mode="json", exclude={"token_count"}))
        if actual > self.routing_plan.max_output_tokens:
            raise ValueError(
                f"Measured AnswerPacket JSON tokens ({actual}) exceed budget ({self.routing_plan.max_output_tokens})"
            )
        return self
