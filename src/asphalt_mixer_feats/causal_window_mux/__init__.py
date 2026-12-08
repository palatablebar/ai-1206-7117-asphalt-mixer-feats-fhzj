"""Causal per-(mixer, silo) sliding-window probe outage source adjudicator."""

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
from .service import CausalWindowMuxService, parse_ts_epoch

__all__ = [
    "CAUSAL_SOURCE_PRIORITY",
    "DEFAULT_MAX_READING_AGE_S",
    "DEFAULT_MAX_WINDOW_SIZE",
    "DEFAULT_MIN_WINDOW_FRAMES",
    "CausalWindowError",
    "CausalWindowMuxService",
    "CausalWindowReport",
    "CausalWindowResolution",
    "RejectedEvidence",
    "RetryToken",
    "WindowReading",
    "parse_ts_epoch",
    "readings_from_dicts",
]
