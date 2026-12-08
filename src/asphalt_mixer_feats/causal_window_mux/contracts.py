"""Contracts for the causal per-(mixer, silo) sliding-window outage source adjudicator.

This module owns the *causal* fallback semantics that the static three-tier
:mod:`pyrometer_outage_mux` cannot express:

* valid frames update a sliding window keyed by ``(mixer_id, silo_id, field)`` and
  only readings with ``event_ts <= decision_ts`` are ever admitted;
* a window is eligible for fallback only when it holds at least
  ``min_window_frames`` non-stale readings (default 3);
* a probe outage right after a silo switch must not borrow the previous silo's
  readings (cross-silo contamination is rejected structurally, not by priority);
* retries are pinned to a frozen window snapshot + winning source digest and a
  retry is refused once the bound contract ``config_hash`` changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

# Fixed arbitration tiers. Lower integer wins. The two window-derived tiers sit
# above the live sensor but strictly below the coarse baselines, so a healthy
# causal window always beats a global/seed default while a plant default still
# terminates the chain when every window is ineligible.
CAUSAL_SOURCE_PRIORITY: dict[str, int] = {
    "live_sensor": 0,
    "causal_nearest_valid": 1,
    "causal_window_baseline": 2,
    "unit_sliding_baseline": 3,
    "plant_global_default": 4,
}

# Default causal window policy. Keys live under outage_policy.causal_window in
# the feature contract; these constants keep the module usable even when an
# older contract does not carry the section.
DEFAULT_MIN_WINDOW_FRAMES: int = 3
DEFAULT_MAX_READING_AGE_S: float = 120.0
DEFAULT_MAX_WINDOW_SIZE: int = 20


class CausalWindowError(ValueError):
    """Raised when causal window inputs, retries, or contract binding are invalid."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class WindowReading:
    """One causally-admitted sensor reading stored inside a sliding window."""

    value: float
    event_ts: str
    event_epoch_s: float
    frame_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "event_ts": self.event_ts,
            "event_epoch_s": self.event_epoch_s,
            "frame_id": self.frame_id,
        }


@dataclass(frozen=True)
class RejectedEvidence:
    """Structured reason a candidate or an entire window was skipped."""

    source: str
    reason: str
    detail: str = ""
    frame_id: str | None = None
    silo_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "source": self.source,
            "reason": self.reason,
            "detail": self.detail,
        }
        if self.frame_id is not None:
            out["frame_id"] = self.frame_id
        if self.silo_id is not None:
            out["silo_id"] = self.silo_id
        return out


@dataclass(frozen=True)
class CausalWindowReport:
    """Verifiable arbitration evidence for one outaged sensor channel."""

    field: str
    mixer_id: str
    silo_id: str
    decision_ts: str
    decision_epoch_s: float
    config_hash: str
    winning_source: str
    tier_index: int
    resolved_value: float
    lag_seconds: float | None
    window_eligible: bool
    window_frame_count: int
    eligible_frame_count: int
    window_mean: float | None
    # Readings that survived causality + age filtering, oldest -> newest.
    eligible_readings: tuple[WindowReading, ...]
    rejected: tuple[RejectedEvidence, ...]
    conflict_notes: tuple[str, ...]
    window_digest: str
    request_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "mixer_id": self.mixer_id,
            "silo_id": self.silo_id,
            "decision_ts": self.decision_ts,
            "decision_epoch_s": self.decision_epoch_s,
            "config_hash": self.config_hash,
            "winning_source": self.winning_source,
            "tier_index": self.tier_index,
            "resolved_value": self.resolved_value,
            "lag_seconds": self.lag_seconds,
            "window_eligible": self.window_eligible,
            "window_frame_count": self.window_frame_count,
            "eligible_frame_count": self.eligible_frame_count,
            "window_mean": self.window_mean,
            "eligible_readings": [r.to_dict() for r in self.eligible_readings],
            "rejected": [r.to_dict() for r in self.rejected],
            "conflict_notes": list(self.conflict_notes),
            "window_digest": self.window_digest,
            "request_digest": self.request_digest,
        }


@dataclass(frozen=True)
class RetryToken:
    """Opaque, content-addressed pin of a decision for an idempotent retry.

    The token freezes the exact window readings admitted at the first decision
    and the winning source. A retry is only honoured while the active contract
    ``config_hash`` still matches and the recomputed digests are unchanged.
    """

    token_id: str
    config_hash: str
    contract_version: int
    mixer_id: str
    silo_id: str
    field: str
    decision_ts: str
    winning_source: str
    resolved_value: float
    window_digest: str
    request_digest: str
    frozen_readings: tuple[WindowReading, ...]
    # Original decision inputs so a retry replays the identical request (no source switch).
    live_value: float | None = None
    explicit_candidates: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_id": self.token_id,
            "config_hash": self.config_hash,
            "contract_version": self.contract_version,
            "mixer_id": self.mixer_id,
            "silo_id": self.silo_id,
            "field": self.field,
            "decision_ts": self.decision_ts,
            "winning_source": self.winning_source,
            "resolved_value": self.resolved_value,
            "window_digest": self.window_digest,
            "request_digest": self.request_digest,
            "frozen_readings": [r.to_dict() for r in self.frozen_readings],
            "live_value": self.live_value,
            "explicit_candidates": [dict(c) for c in self.explicit_candidates],
        }


@dataclass(frozen=True)
class CausalWindowResolution:
    """Whole-frame adjudication result across every outaged canonical channel."""

    mixer_id: str
    silo_id: str
    decision_ts: str
    config_hash: str
    cache_hit: bool
    resolved_sensors: dict[str, float]
    channel_reports: dict[str, CausalWindowReport]
    retry_tokens: dict[str, RetryToken]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mixer_id": self.mixer_id,
            "silo_id": self.silo_id,
            "decision_ts": self.decision_ts,
            "config_hash": self.config_hash,
            "cache_hit": self.cache_hit,
            "resolved_sensors": dict(self.resolved_sensors),
            "channel_reports": {k: v.to_dict() for k, v in self.channel_reports.items()},
            "retry_tokens": {k: v.to_dict() for k, v in self.retry_tokens.items()},
        }


def readings_from_dicts(raw: Any) -> tuple[WindowReading, ...]:
    """Deserialize frozen readings embedded in a retry token payload."""
    if not isinstance(raw, (list, tuple)):
        raise CausalWindowError("INVALID_RETRY_PAYLOAD", "frozen_readings must be a list")
    out: list[WindowReading] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise CausalWindowError("INVALID_RETRY_PAYLOAD", "each frozen reading must be an object")
        try:
            out.append(
                WindowReading(
                    value=float(item["value"]),
                    event_ts=str(item["event_ts"]),
                    event_epoch_s=float(item["event_epoch_s"]),
                    frame_id=str(item["frame_id"]),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CausalWindowError("INVALID_RETRY_PAYLOAD", f"malformed frozen reading: {item!r}") from exc
    return tuple(out)
