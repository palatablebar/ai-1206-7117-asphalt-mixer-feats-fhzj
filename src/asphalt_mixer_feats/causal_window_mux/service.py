"""Causal per-(mixer, silo) sliding-window source adjudication for probe outages.

The service maintains one bounded sliding window per
``(mixer_id, silo_id, field)``. Valid frames are ingested as they arrive, but a
reading can only influence a decision when ``event_ts <= decision_ts``; future
and over-age readings are filtered out at decision time. A window becomes a
legal fallback source only when at least ``min_window_frames`` fresh readings
remain, so an under-filled or stale window is *eliminated* rather than silently
backfilled.

A silo switch is handled structurally: windows never cross the ``silo_id``
boundary and any explicit candidate carrying another silo is rejected with
``CROSS_SILO_READING_REJECTED``. The adjudicator therefore prefers the new
silo's own causal window when it is healthy (preserving the real heating trend)
and otherwise degrades to conservative baselines, never importing the previous
silo's material.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

from .contracts import (
    CAUSAL_SOURCE_PRIORITY,
    DEFAULT_MAX_READING_AGE_S,
    DEFAULT_MAX_WINDOW_SIZE,
    DEFAULT_MIN_WINDOW_FRAMES,
    CausalWindowError,
    CausalWindowReport,
    CausalWindowResolution,
    RejectedEvidence,
    RetryToken,
    WindowReading,
    readings_from_dicts,
)


def parse_ts_epoch(raw_ts: Any) -> float:
    """Parse an ISO-8601 string or numeric epoch into UTC epoch seconds."""
    if raw_ts is None:
        raise CausalWindowError("INVALID_TIMESTAMP", "timestamp is required")
    if isinstance(raw_ts, bool):
        raise CausalWindowError("INVALID_TIMESTAMP", "Boolean is not a valid timestamp")
    if isinstance(raw_ts, (int, float)):
        val = float(raw_ts)
        if not math.isfinite(val):
            raise CausalWindowError("INVALID_TIMESTAMP", f"Non-finite timestamp: {raw_ts}")
        return val
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        raise CausalWindowError("INVALID_TIMESTAMP", f"Empty timestamp: {raw_ts!r}")
    text = raw_ts.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise CausalWindowError("INVALID_TIMESTAMP", f"Unparseable timestamp: {raw_ts!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.timestamp()


def _canonical_digest(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _coerce_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CausalWindowError("INVALID_VALUE", f"{label} must be numeric, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise CausalWindowError("INVALID_VALUE", f"{label} must be finite, got {value!r}")
    return num


class CausalWindowMuxService:
    """Stateful causal sliding-window outage adjudicator bound to a contract hash."""

    def __init__(
        self,
        initial_contract: Mapping[str, Any],
        initial_config_hash: str,
        seed_baselines: Mapping[str, Any] | None = None,
    ) -> None:
        self._contract: dict[str, Any] = dict(initial_contract)
        self._config_hash: str = initial_config_hash
        self._seed_baselines: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in (seed_baselines or {}).get("unit_baselines", {}).items()
        }
        # (mixer_id, silo_id, field) -> deque[WindowReading]
        self._windows: dict[tuple[str, str, str], deque[WindowReading]] = {}
        self._cache: dict[str, CausalWindowResolution] = {}
        self._retry_registry: dict[str, RetryToken] = {}
        self._invalidation_count: int = 0
        self._ingest_count: int = 0

    # ------------------------------------------------------------------ policy
    @property
    def config_hash(self) -> str:
        return self._config_hash

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    @property
    def retry_registry_size(self) -> int:
        return len(self._retry_registry)

    @property
    def ingest_count(self) -> int:
        return self._ingest_count

    def _policy(self) -> dict[str, Any]:
        policy = self._contract.get("outage_policy", {})
        if not isinstance(policy, Mapping):
            return {}
        causal = policy.get("causal_window", {})
        return dict(causal) if isinstance(causal, Mapping) else {}

    def _policy_params(self) -> tuple[int, float, int]:
        policy = self._policy()
        min_frames = int(policy.get("min_window_frames", DEFAULT_MIN_WINDOW_FRAMES))
        max_age = float(policy.get("max_reading_age_s", DEFAULT_MAX_READING_AGE_S))
        max_window = int(policy.get("max_window_size", DEFAULT_MAX_WINDOW_SIZE))
        if min_frames < 1:
            raise CausalWindowError("INVALID_POLICY", "min_window_frames must be >= 1")
        if max_age <= 0.0:
            raise CausalWindowError("INVALID_POLICY", "max_reading_age_s must be > 0")
        if max_window < min_frames:
            raise CausalWindowError("INVALID_POLICY", "max_window_size must be >= min_window_frames")
        return min_frames, max_age, max_window

    def _plant_default(self, field: str) -> float:
        defaults = self._contract.get("outage_policy", {}).get("plant_defaults", {})
        if field not in defaults:
            raise CausalWindowError("MISSING_PLANT_DEFAULT", f"No plant global default configured for '{field}'")
        return float(defaults[field])

    def _unit_seed_baseline(self, mixer_id: str, silo_id: str, field: str) -> float | None:
        unit_entry = self._seed_baselines.get(mixer_id)
        if unit_entry is None:
            for candidate in self._seed_baselines.values():
                if candidate.get("silo_id") == silo_id:
                    unit_entry = candidate
                    break
        if unit_entry is None:
            return None
        series = unit_entry.get(field)
        if not isinstance(series, (list, tuple)) or not series:
            return None
        nums = [float(x) for x in series if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if not nums:
            return None
        return round(sum(nums) / len(nums), 6)

    # ------------------------------------------------------------- invalidation
    def invalidate_cache(
        self,
        new_config_hash: str,
        new_contract: Mapping[str, Any] | None = None,
    ) -> None:
        """Clear decisions and pinned retries on contract change.

        Observed windows are retained, but every cached decision and retry token
        is dropped: a retry token bound to the previous ``config_hash`` can no
        longer be replayed after the contract changes version.
        """
        self._cache.clear()
        self._retry_registry.clear()
        self._config_hash = new_config_hash
        if new_contract is not None:
            self._contract = dict(new_contract)
        self._invalidation_count += 1

    # ---------------------------------------------------------------- ingestion
    def ingest_reading(
        self,
        *,
        mixer_id: str,
        silo_id: str,
        field: str,
        value: Any,
        event_ts: str | float | int,
        frame_id: str,
    ) -> None:
        """Admit one valid frame reading into the bounded per-unit/silo window."""
        mixer = str(mixer_id or "").strip()
        silo = str(silo_id or "").strip()
        fid = str(frame_id or "").strip()
        if not mixer or not silo or not fid:
            raise CausalWindowError("MISSING_UNIT_ID", "mixer_id, silo_id, and frame_id must be non-empty")
        num = _coerce_number(value, "reading value")
        event_epoch = parse_ts_epoch(event_ts)
        _, _, max_window = self._policy_params()

        key = (mixer, silo, field)
        window = self._windows.setdefault(key, deque(maxlen=max_window))
        # Deterministic frame_id dedupe: a re-ingested frame replaces its prior reading.
        for idx, existing in enumerate(window):
            if existing.frame_id == fid:
                del window[idx]
                break
        window.append(WindowReading(value=num, event_ts=str(event_ts), event_epoch_s=event_epoch, frame_id=fid))
        self._ingest_count += 1

    def ingest_frame(self, frame: Any, fields: Sequence[str] | None = None) -> int:
        """Ingest every finite sensor channel of one guarded frame. Returns count ingested.

        Accepts either a raw mapping or a ``GuardedTelemetryFrame``-like object
        exposing ``mixer_id``/``silo_id``/``frame_id``/``event_ts``/``sensors``.
        """
        if isinstance(frame, Mapping):
            mixer = str(frame.get("mixer_id") or "").strip()
            silo = str(frame.get("silo_id") or "").strip()
            fid = str(frame.get("frame_id") or "").strip()
            event_ts = frame.get("event_ts")
            sensors = frame.get("sensors")
        else:
            mixer = str(getattr(frame, "mixer_id", "") or "").strip()
            silo = str(getattr(frame, "silo_id", "") or "").strip()
            fid = str(getattr(frame, "frame_id", "") or "").strip()
            event_ts = getattr(frame, "event_ts", None)
            sensors = getattr(frame, "sensors", None)
        if not isinstance(sensors, Mapping):
            raise CausalWindowError("MISSING_SENSORS", "frame must carry a sensors mapping")
        target_fields = list(fields) if fields is not None else [
            k for k, v in sensors.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
        ]
        count = 0
        for field in target_fields:
            raw = sensors.get(field)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
                self.ingest_reading(
                    mixer_id=mixer,
                    silo_id=silo,
                    field=field,
                    value=raw,
                    event_ts=event_ts,
                    frame_id=fid,
                )
                count += 1
        return count

    def window_snapshot(self, mixer_id: str, silo_id: str, field: str) -> tuple[WindowReading, ...]:
        """Return the currently stored window (oldest -> newest) for a unit/silo/field."""
        return tuple(self._windows.get((mixer_id, silo_id, field), ()))

    def active_window_keys(self) -> tuple[tuple[str, str, str], ...]:
        return tuple(sorted(self._windows.keys()))

    # ------------------------------------------------------------ eligibility
    def _causal_slice(
        self,
        readings: Sequence[WindowReading],
        decision_epoch: float,
    ) -> tuple[list[WindowReading], list[WindowReading]]:
        """Split stored readings into causal (<= decision) and future-rejected."""
        causal: list[WindowReading] = []
        future: list[WindowReading] = []
        for reading in readings:
            if reading.event_epoch_s <= decision_epoch:
                causal.append(reading)
            else:
                future.append(reading)
        return causal, future

    def _eligible_readings(
        self,
        causal: Sequence[WindowReading],
        decision_epoch: float,
        max_age_s: float,
    ) -> tuple[list[WindowReading], list[WindowReading]]:
        """Split causal readings into fresh (within age) and over-age rejected."""
        fresh: list[WindowReading] = []
        stale: list[WindowReading] = []
        for reading in causal:
            if decision_epoch - reading.event_epoch_s <= max_age_s:
                fresh.append(reading)
            else:
                stale.append(reading)
        return fresh, stale

    # ---------------------------------------------------------------- digests
    @staticmethod
    def _readings_digest(readings: Sequence[WindowReading]) -> str:
        # Canonicalize order so the digest is a function of the reading set,
        # not of ingestion/deque order.
        ordered = sorted(readings, key=lambda r: (r.event_epoch_s, r.frame_id))
        payload = [
            {"frame_id": r.frame_id, "event_ts": r.event_ts, "event_epoch_s": r.event_epoch_s, "value": r.value}
            for r in ordered
        ]
        return _canonical_digest(payload)

    def _request_digest(
        self,
        *,
        mixer_id: str,
        silo_id: str,
        field: str,
        decision_ts: str,
        live_value: float | None,
        explicit_candidates: Sequence[Mapping[str, Any]],
        policy_params: tuple[int, float, int],
        seed_baseline: float | None,
        plant_default: float,
    ) -> str:
        # Canonicalize candidate ordering so identical candidate sets in any
        # input order produce the same request digest.
        candidate_payload = sorted(
            (json.dumps(dict(c), sort_keys=True, ensure_ascii=False) for c in explicit_candidates),
        )
        payload = {
            "config_hash": self._config_hash,
            "mixer_id": mixer_id,
            "silo_id": silo_id,
            "field": field,
            "decision_ts": decision_ts,
            "live_value": live_value,
            "explicit_candidates": candidate_payload,
            "policy": {
                "min_window_frames": policy_params[0],
                "max_reading_age_s": policy_params[1],
                "max_window_size": policy_params[2],
            },
            "seed_baseline": seed_baseline,
            "plant_default": plant_default,
        }
        return _canonical_digest(payload)

    # ------------------------------------------------------------ arbitration
    def _adjudicate(
        self,
        *,
        mixer_id: str,
        silo_id: str,
        field: str,
        decision_ts: str,
        decision_epoch: float,
        live_value: float | None,
        explicit_candidates: Sequence[Mapping[str, Any]],
        frozen_snapshot: Sequence[WindowReading] | None,
    ) -> CausalWindowReport:
        min_frames, max_age, _ = self._policy_params()
        rejected: list[RejectedEvidence] = []
        conflict_notes: list[str] = []

        stored = self._windows.get((mixer_id, silo_id, field), ())
        snapshot_readings = tuple(frozen_snapshot) if frozen_snapshot is not None else tuple(stored)
        causal, future_readings = self._causal_slice(snapshot_readings, decision_epoch)
        for reading in future_readings:
            rejected.append(
                RejectedEvidence(
                    source="causal_window",
                    reason="FUTURE_READING_REJECTED",
                    detail=f"event_ts {reading.event_ts} after decision_ts {decision_ts}",
                    frame_id=reading.frame_id,
                    silo_id=silo_id,
                )
            )
        fresh, stale = self._eligible_readings(causal, decision_epoch, max_age)
        for reading in stale:
            rejected.append(
                RejectedEvidence(
                    source="causal_window",
                    reason="READING_OVER_AGE_REJECTED",
                    detail=(
                        f"age {decision_epoch - reading.event_epoch_s:.1f}s exceeds "
                        f"max_reading_age_s {max_age:.1f}s"
                    ),
                    frame_id=reading.frame_id,
                    silo_id=silo_id,
                )
            )

        window_digest = self._readings_digest(causal)  # canonical over the reading set
        window_eligible = len(fresh) >= min_frames
        window_mean: float | None = None
        if window_eligible:
            window_mean = round(sum(r.value for r in fresh) / len(fresh), 6)

        eligible: list[tuple[int, float, str, float, float | None]] = []
        if live_value is not None:
            eligible.append((CAUSAL_SOURCE_PRIORITY["live_sensor"], 0.0, "live_sensor", live_value, 0.0))

        # Explicit candidates: cross-silo readings are structurally forbidden so
        # a just-switched previous silo can never leak into the new material.
        cross_silo_offered = False
        for raw in explicit_candidates:
            if not isinstance(raw, Mapping):
                raise CausalWindowError("INVALID_CANDIDATE", "candidate must be a JSON object")
            source = str(raw.get("source") or "").strip()
            cand_silo = str(raw.get("silo_id") or silo_id).strip()
            frame_id = raw.get("frame_id")
            if not source:
                rejected.append(RejectedEvidence(source="unknown", reason="INVALID_CANDIDATE_SOURCE"))
                continue
            if cand_silo and cand_silo != silo_id:
                cross_silo_offered = True
                rejected.append(
                    RejectedEvidence(
                        source=source,
                        reason="CROSS_SILO_READING_REJECTED",
                        detail=f"candidate silo {cand_silo} != decision silo {silo_id}",
                        frame_id=str(frame_id) if frame_id is not None else None,
                        silo_id=cand_silo,
                    )
                )
                continue
            value = raw.get("value")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                rejected.append(
                    RejectedEvidence(source=source, reason="INVALID_CANDIDATE_VALUE", frame_id=str(frame_id) if frame_id else None)
                )
                continue
            cand_epoch = parse_ts_epoch(raw.get("ts")) if raw.get("ts") is not None else None
            lag = None
            if cand_epoch is not None:
                lag = decision_epoch - cand_epoch
                if lag < 0.0:
                    rejected.append(
                        RejectedEvidence(
                            source=source,
                            reason="FUTURE_CANDIDATE_REJECTED",
                            frame_id=str(frame_id) if frame_id else None,
                            silo_id=cand_silo or None,
                        )
                    )
                    continue
            if source not in CAUSAL_SOURCE_PRIORITY:
                rejected.append(RejectedEvidence(source=source, reason="UNKNOWN_FALLBACK_SOURCE"))
                continue
            eligible.append(
                (CAUSAL_SOURCE_PRIORITY[source], lag if lag is not None else 0.0, source, float(value), lag)
            )

        # Window-derived tiers are only offered when the window survives gating.
        if window_eligible:
            nearest = max(fresh, key=lambda r: r.event_epoch_s)
            nearest_lag = round(decision_epoch - nearest.event_epoch_s, 6)
            eligible.append(
                (
                    CAUSAL_SOURCE_PRIORITY["causal_nearest_valid"],
                    nearest_lag,
                    "causal_nearest_valid",
                    round(nearest.value, 6),
                    nearest_lag,
                )
            )
            newest_lag = round(decision_epoch - max(r.event_epoch_s for r in fresh), 6)
            eligible.append(
                (
                    CAUSAL_SOURCE_PRIORITY["causal_window_baseline"],
                    newest_lag,
                    "causal_window_baseline",
                    float(window_mean),  # type: ignore[arg-type]
                    newest_lag,
                )
            )
        else:
            reasons = sorted({r.reason for r in rejected if r.source == "causal_window"})
            detail = "; ".join(reasons) if reasons else "no causal readings stored"
            rejected.append(
                RejectedEvidence(
                    source="causal_window",
                    reason="WINDOW_INELIGIBLE_NO_FALLBACK",
                    detail=(
                        f"fresh frames {len(fresh)} < min_window_frames {min_frames} ({detail}); "
                        "window tiers eliminated, no window backfill allowed"
                    ),
                    silo_id=silo_id,
                )
            )

        seed_baseline = self._unit_seed_baseline(mixer_id, silo_id, field)
        if seed_baseline is not None:
            eligible.append(
                (CAUSAL_SOURCE_PRIORITY["unit_sliding_baseline"], 0.0, "unit_sliding_baseline", seed_baseline, None)
            )
        plant_default = self._plant_default(field)
        eligible.append(
            (CAUSAL_SOURCE_PRIORITY["plant_global_default"], 0.0, "plant_global_default", plant_default, None)
        )

        # Deterministic total order independent of candidate/ingestion ordering.
        eligible.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        winner = eligible[0]
        distinct = sorted({item[2] for item in eligible})
        if len(distinct) > 1:
            conflict_notes.append(
                f"arbitrated {len(distinct)} sources ({', '.join(distinct)}) -> {winner[2]}"
            )
        if cross_silo_offered and not window_eligible:
            conflict_notes.append(
                "cross-silo readings refused after silo switch; new-silo window ineligible, conservative baseline used"
            )
        elif cross_silo_offered:
            conflict_notes.append(
                "cross-silo readings refused; same-silo causal window retained to preserve heating trend"
            )

        request_digest = self._request_digest(
            mixer_id=mixer_id,
            silo_id=silo_id,
            field=field,
            decision_ts=decision_ts,
            live_value=live_value,
            explicit_candidates=explicit_candidates,
            policy_params=(min_frames, max_age, self._policy_params()[2]),
            seed_baseline=seed_baseline,
            plant_default=plant_default,
        )

        return CausalWindowReport(
            field=field,
            mixer_id=mixer_id,
            silo_id=silo_id,
            decision_ts=decision_ts,
            decision_epoch_s=decision_epoch,
            config_hash=self._config_hash,
            winning_source=winner[2],
            tier_index=winner[0],
            resolved_value=round(winner[3], 6),
            lag_seconds=winner[4],
            window_eligible=window_eligible,
            window_frame_count=len(snapshot_readings),
            eligible_frame_count=len(fresh),
            window_mean=window_mean,
            eligible_readings=tuple(sorted(fresh, key=lambda r: (r.event_epoch_s, r.frame_id))),
            rejected=tuple(sorted(rejected, key=lambda e: (e.source, e.reason, str(e.frame_id or "")))),
            conflict_notes=tuple(conflict_notes),
            window_digest=window_digest,
            request_digest=request_digest,
        )

    # ------------------------------------------------------------- public API
    def resolve_channel(
        self,
        *,
        mixer_id: str,
        silo_id: str,
        field: str,
        decision_ts: str | float | int,
        live_value: float | None = None,
        candidates: Sequence[Mapping[str, Any]] = (),
    ) -> CausalWindowReport:
        """Adjudicate one outaged channel using only causal, same-silo evidence."""
        mixer = str(mixer_id or "").strip()
        silo = str(silo_id or "").strip()
        if not mixer or not silo:
            raise CausalWindowError("MISSING_UNIT_ID", "mixer_id and silo_id are required")
        decision_epoch = parse_ts_epoch(decision_ts)
        finite_live = (
            float(live_value)
            if isinstance(live_value, (int, float)) and not isinstance(live_value, bool) and math.isfinite(float(live_value))
            else None
        )
        return self._adjudicate(
            mixer_id=mixer,
            silo_id=silo,
            field=str(field),
            decision_ts=str(decision_ts),
            decision_epoch=decision_epoch,
            live_value=finite_live,
            explicit_candidates=list(candidates),
            frozen_snapshot=None,
        )

    def issue_retry_token(
        self,
        report: CausalWindowReport,
        *,
        live_value: float | None = None,
        explicit_candidates: Sequence[Mapping[str, Any]] = (),
    ) -> RetryToken:
        """Freeze the admitted causal snapshot, winner, and inputs for a later retry."""
        snapshot = tuple(
            reading
            for reading in self._windows.get((report.mixer_id, report.silo_id, report.field), ())
            if reading.event_epoch_s <= report.decision_epoch_s
        )
        digest = self._readings_digest(snapshot)
        if digest != report.window_digest:
            raise CausalWindowError(
                "RETRY_SNAPSHOT_DRIFT",
                "window changed between decision and token issuance; cannot pin a retry",
            )
        contract_version = int(self._contract.get("version", 1))
        token_id = _canonical_digest(
            {
                "config_hash": report.config_hash,
                "window_digest": report.window_digest,
                "request_digest": report.request_digest,
                "winning_source": report.winning_source,
            }
        )[:16]
        token = RetryToken(
            token_id=token_id,
            config_hash=report.config_hash,
            contract_version=contract_version,
            mixer_id=report.mixer_id,
            silo_id=report.silo_id,
            field=report.field,
            decision_ts=report.decision_ts,
            winning_source=report.winning_source,
            resolved_value=report.resolved_value,
            window_digest=report.window_digest,
            request_digest=report.request_digest,
            frozen_readings=snapshot,
            live_value=live_value,
            explicit_candidates=tuple(dict(c) for c in explicit_candidates),
        )
        self._retry_registry[token.token_id] = token
        return token

    def retry_with_token(self, token: RetryToken | Mapping[str, Any]) -> CausalWindowReport:
        """Replay a decision against its frozen snapshot; refuse on any drift.

        The retry must reuse the exact snapshot and winning source. A contract
        version change (different ``config_hash``), a tampered snapshot, or a
        re-adjudication that selects another source all fail loudly instead of
        silently switching the fallback source.
        """
        if isinstance(token, Mapping):
            try:
                payload = dict(token)
                frozen = readings_from_dicts(payload.get("frozen_readings"))
                token_obj = RetryToken(
                    token_id=str(payload["token_id"]),
                    config_hash=str(payload["config_hash"]),
                    contract_version=int(payload["contract_version"]),
                    mixer_id=str(payload["mixer_id"]),
                    silo_id=str(payload["silo_id"]),
                    field=str(payload["field"]),
                    decision_ts=str(payload["decision_ts"]),
                    winning_source=str(payload["winning_source"]),
                    resolved_value=float(payload["resolved_value"]),
                    window_digest=str(payload["window_digest"]),
                    request_digest=str(payload["request_digest"]),
                    frozen_readings=frozen,
                    live_value=(
                        float(payload["live_value"]) if payload.get("live_value") is not None else None
                    ),
                    explicit_candidates=tuple(
                        dict(c) for c in (payload.get("explicit_candidates") or ())
                    ),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise CausalWindowError("INVALID_RETRY_PAYLOAD", f"malformed retry token: {exc}") from exc
        elif isinstance(token, RetryToken):
            token_obj = token
        else:
            raise CausalWindowError("INVALID_RETRY_PAYLOAD", "retry token must be a RetryToken or mapping")

        if token_obj.config_hash != self._config_hash:
            raise CausalWindowError(
                "RETRY_CONTRACT_VERSION_CHANGED",
                (
                    f"token bound to config_hash {token_obj.config_hash} but active contract is "
                    f"{self._config_hash}; retry invalid after contract version change"
                ),
            )
        recomputed_digest = self._readings_digest(token_obj.frozen_readings)
        if recomputed_digest != token_obj.window_digest:
            raise CausalWindowError("RETRY_SNAPSHOT_TAMPERED", "frozen snapshot digest does not match token")

        decision_epoch = parse_ts_epoch(token_obj.decision_ts)
        report = self._adjudicate(
            mixer_id=token_obj.mixer_id,
            silo_id=token_obj.silo_id,
            field=token_obj.field,
            decision_ts=token_obj.decision_ts,
            decision_epoch=decision_epoch,
            live_value=token_obj.live_value,
            explicit_candidates=token_obj.explicit_candidates,
            frozen_snapshot=token_obj.frozen_readings,
        )
        if report.window_digest != token_obj.window_digest:
            raise CausalWindowError("RETRY_SNAPSHOT_DRIFT", "replayed window digest diverged from pinned snapshot")
        if report.request_digest != token_obj.request_digest:
            raise CausalWindowError(
                "RETRY_REQUEST_DRIFT",
                "retry inputs differ from the pinned decision; retries must not change request inputs",
            )
        if report.winning_source != token_obj.winning_source or report.resolved_value != token_obj.resolved_value:
            raise CausalWindowError(
                "RETRY_SOURCE_SWITCHED",
                (
                    f"retry would switch source {token_obj.winning_source}->{report.winning_source}; "
                    "retry must keep the pinned source"
                ),
            )
        return report

    def resolve_frame(
        self,
        *,
        mixer_id: str,
        silo_id: str,
        decision_ts: str | float | int,
        sensors: Mapping[str, Any],
        extra_candidates: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
        issue_tokens: bool = True,
    ) -> CausalWindowResolution:
        """Adjudicate all canonical channels of one frame with hash-bound caching."""
        mixer = str(mixer_id or "").strip()
        silo = str(silo_id or "").strip()
        if not mixer or not silo:
            raise CausalWindowError("MISSING_UNIT_ID", "mixer_id and silo_id are required")
        defaults = self._contract.get("outage_policy", {}).get("plant_defaults", {})
        target_fields = sorted(defaults.keys())
        sig_obj = {
            "config_hash": self._config_hash,
            "mixer_id": mixer,
            "silo_id": silo,
            "decision_ts": str(decision_ts),
            "sensors": {k: sensors.get(k) for k in target_fields},
            "extra": {
                k: [dict(c) for c in v]
                for k, v in sorted((extra_candidates or {}).items())
            },
        }
        cache_key = self._config_hash + ":" + _canonical_digest(sig_obj)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return CausalWindowResolution(
                mixer_id=cached.mixer_id,
                silo_id=cached.silo_id,
                decision_ts=cached.decision_ts,
                config_hash=cached.config_hash,
                cache_hit=True,
                resolved_sensors=dict(cached.resolved_sensors),
                channel_reports=dict(cached.channel_reports),
                retry_tokens=dict(cached.retry_tokens),
            )

        resolved: dict[str, float] = {}
        reports: dict[str, CausalWindowReport] = {}
        tokens: dict[str, RetryToken] = {}
        for field in target_fields:
            raw = sensors.get(field)
            live = (
                float(raw)
                if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw))
                else None
            )
            cands = (extra_candidates or {}).get(field, ())
            report = self.resolve_channel(
                mixer_id=mixer,
                silo_id=silo,
                field=field,
                decision_ts=decision_ts,
                live_value=live,
                candidates=cands,
            )
            resolved[field] = report.resolved_value
            reports[field] = report
            if issue_tokens and live is None:
                tokens[field] = self.issue_retry_token(
                    report,
                    live_value=live,
                    explicit_candidates=cands,
                )

        result = CausalWindowResolution(
            mixer_id=mixer,
            silo_id=silo,
            decision_ts=str(decision_ts),
            config_hash=self._config_hash,
            cache_hit=False,
            resolved_sensors=resolved,
            channel_reports=reports,
            retry_tokens=tokens,
        )
        self._cache[cache_key] = result
        return result
