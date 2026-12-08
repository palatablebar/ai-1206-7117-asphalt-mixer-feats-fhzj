"""Unit tests for the causal per-(mixer, silo) sliding-window outage adjudicator."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from asphalt_mixer_feats.causal_window_mux import (
    CAUSAL_SOURCE_PRIORITY,
    CausalWindowError,
    CausalWindowMuxService,
)


def _load_configs() -> tuple[dict, dict]:
    root = Path(__file__).resolve().parents[1]
    contract = json.loads((root / "configs" / "asphalt_feature_contract.json").read_text(encoding="utf-8"))
    seed = json.loads((root / "configs" / "mixer_baseline_seed.json").read_text(encoding="utf-8"))
    return contract, seed


def _ingest_temps(svc: CausalWindowMuxService, mixer: str, silo: str, points: list[tuple[str, float]]) -> None:
    for idx, (ts, val) in enumerate(points):
        svc.ingest_reading(
            mixer_id=mixer,
            silo_id=silo,
            field="discharge_temp_c",
            value=val,
            event_ts=ts,
            frame_id=f"{silo}-F{idx}",
        )


# A healthy same-silo warming sequence (>= 3 fresh frames) before the decision point.
WARMING_SEQUENCE = [
    ("2026-12-06T08:12:00Z", 165.0),
    ("2026-12-06T08:12:30Z", 166.0),
    ("2026-12-06T08:13:00Z", 167.0),
    ("2026-12-06T08:13:30Z", 168.0),
]
DECISION_TS = "2026-12-06T08:14:00Z"


class TestCausalWindowIngestion(unittest.TestCase):
    def setUp(self) -> None:
        self.contract, self.seed = _load_configs()
        self.svc = CausalWindowMuxService(self.contract, "hash-v1", seed_baselines=self.seed)

    def test_windows_are_partitioned_by_mixer_and_silo(self) -> None:
        _ingest_temps(self.svc, "M1", "SILO-A", WARMING_SEQUENCE[:3])
        _ingest_temps(self.svc, "M1", "SILO-B", WARMING_SEQUENCE[:3])
        _ingest_temps(self.svc, "M2", "SILO-A", WARMING_SEQUENCE[:3])
        keys = self.svc.active_window_keys()
        self.assertIn(("M1", "SILO-A", "discharge_temp_c"), keys)
        self.assertIn(("M1", "SILO-B", "discharge_temp_c"), keys)
        self.assertIn(("M2", "SILO-A", "discharge_temp_c"), keys)
        # Each (mixer, silo) window is physically independent.
        self.assertEqual(len(self.svc.window_snapshot("M1", "SILO-A", "discharge_temp_c")), 3)
        self.assertEqual(len(self.svc.window_snapshot("M2", "SILO-A", "discharge_temp_c")), 3)

    def test_deduped_frame_id_replaces_prior_reading(self) -> None:
        self.svc.ingest_reading(
            mixer_id="M1", silo_id="SILO-A", field="discharge_temp_c",
            value=160.0, event_ts="2026-12-06T08:12:00Z", frame_id="F1",
        )
        self.svc.ingest_reading(
            mixer_id="M1", silo_id="SILO-A", field="discharge_temp_c",
            value=170.0, event_ts="2026-12-06T08:12:05Z", frame_id="F1",
        )
        snap = self.svc.window_snapshot("M1", "SILO-A", "discharge_temp_c")
        self.assertEqual(len(snap), 1)
        self.assertEqual(snap[0].value, 170.0)

    def test_future_reading_is_stored_but_never_admitted_at_earlier_decision(self) -> None:
        _ingest_temps(self.svc, "M1", "SILO-FUT", WARMING_SEQUENCE)
        self.svc.ingest_reading(
            mixer_id="M1", silo_id="SILO-FUT", field="discharge_temp_c",
            value=199.0, event_ts="2026-12-06T08:15:00Z", frame_id="FUTURE",
        )
        rep = self.svc.resolve_channel(
            mixer_id="M1", silo_id="SILO-FUT", field="discharge_temp_c",
            decision_ts=DECISION_TS,
        )
        reasons = {r.reason for r in rep.rejected}
        self.assertIn("FUTURE_READING_REJECTED", reasons)
        # The future 199.0 must not leak into the mean or the nearest reading.
        self.assertEqual(rep.resolved_value, 168.0)
        self.assertEqual(rep.window_mean, 166.5)


class TestCausalWindowEligibility(unittest.TestCase):
    def setUp(self) -> None:
        self.contract, self.seed = _load_configs()
        self.svc = CausalWindowMuxService(self.contract, "hash-v1", seed_baselines=self.seed)

    def test_healthy_window_uses_nearest_valid_and_preserves_heating_trend(self) -> None:
        _ingest_temps(self.svc, "M1", "SILO-NEW", WARMING_SEQUENCE)
        rep = self.svc.resolve_channel(
            mixer_id="M1", silo_id="SILO-NEW", field="discharge_temp_c", decision_ts=DECISION_TS,
        )
        self.assertTrue(rep.window_eligible)
        self.assertEqual(rep.winning_source, "causal_nearest_valid")
        self.assertEqual(rep.resolved_value, 168.0)  # newest reading keeps the warming trend
        self.assertEqual(rep.eligible_frame_count, 4)
        self.assertEqual(rep.window_mean, 166.5)

    def test_fewer_than_three_frames_eliminates_window_without_backfill(self) -> None:
        _ingest_temps(self.svc, "M1", "SILO-TWO", WARMING_SEQUENCE[:2])
        rep = self.svc.resolve_channel(
            mixer_id="M1", silo_id="SILO-TWO", field="discharge_temp_c", decision_ts=DECISION_TS,
        )
        self.assertFalse(rep.window_eligible)
        self.assertEqual(rep.eligible_frame_count, 2)
        reasons = {r.reason for r in rep.rejected}
        self.assertIn("WINDOW_INELIGIBLE_NO_FALLBACK", reasons)
        # No window tier may be offered; degrade conservatively, never invent a window value.
        self.assertNotIn(rep.winning_source, ("causal_nearest_valid", "causal_window_baseline"))

    def test_empty_silo_falls_through_to_plant_global_default(self) -> None:
        rep = self.svc.resolve_channel(
            mixer_id="M1", silo_id="SILO-EMPTY", field="discharge_temp_c", decision_ts=DECISION_TS,
        )
        self.assertFalse(rep.window_eligible)
        self.assertEqual(rep.winning_source, "plant_global_default")
        self.assertEqual(rep.resolved_value, 164.5)

    def test_over_age_readings_are_rejected_and_window_is_eliminated(self) -> None:
        # All readings are > 120s older than the 08:14:00 decision point.
        stale_points = [
            ("2026-12-06T08:10:00Z", 160.0),
            ("2026-12-06T08:10:30Z", 161.0),
            ("2026-12-06T08:11:00Z", 162.0),
        ]
        _ingest_temps(self.svc, "M1", "SILO-STALE", stale_points)
        rep = self.svc.resolve_channel(
            mixer_id="M1", silo_id="SILO-STALE", field="discharge_temp_c", decision_ts=DECISION_TS,
        )
        self.assertEqual(rep.eligible_frame_count, 0)
        self.assertFalse(rep.window_eligible)
        reasons = {r.reason for r in rep.rejected}
        self.assertIn("READING_OVER_AGE_REJECTED", reasons)
        self.assertIn("WINDOW_INELIGIBLE_NO_FALLBACK", reasons)

    def test_two_fresh_one_stale_does_not_reach_three_frame_threshold(self) -> None:
        points = [
            ("2026-12-06T08:10:00Z", 160.0),  # stale (>120s)
            ("2026-12-06T08:13:30Z", 167.0),  # fresh
            ("2026-12-06T08:13:45Z", 168.0),  # fresh
        ]
        _ingest_temps(self.svc, "M1", "SILO-MIX", points)
        rep = self.svc.resolve_channel(
            mixer_id="M1", silo_id="SILO-MIX", field="discharge_temp_c", decision_ts=DECISION_TS,
        )
        self.assertEqual(rep.eligible_frame_count, 2)
        self.assertFalse(rep.window_eligible)
        self.assertIn("READING_OVER_AGE_REJECTED", {r.reason for r in rep.rejected})

    def test_window_baseline_loses_to_nearest_valid_but_beats_plant_default(self) -> None:
        _ingest_temps(self.svc, "M1", "SILO-N", WARMING_SEQUENCE)
        rep = self.svc.resolve_channel(
            mixer_id="M1", silo_id="SILO-N", field="discharge_temp_c", decision_ts=DECISION_TS,
        )
        self.assertLess(
            CAUSAL_SOURCE_PRIORITY["causal_nearest_valid"],
            CAUSAL_SOURCE_PRIORITY["causal_window_baseline"],
        )
        self.assertLess(
            CAUSAL_SOURCE_PRIORITY["causal_window_baseline"],
            CAUSAL_SOURCE_PRIORITY["plant_global_default"],
        )
        self.assertEqual(rep.winning_source, "causal_nearest_valid")


class TestSiloSwitchCrossContamination(unittest.TestCase):
    def setUp(self) -> None:
        self.contract, self.seed = _load_configs()
        self.svc = CausalWindowMuxService(self.contract, "hash-v1", seed_baselines=self.seed)

    def test_cross_silo_candidate_is_refused_while_healthy_window_kept(self) -> None:
        # Probe outage right after switching into SILO-NEW; old silo offers a reading.
        _ingest_temps(self.svc, "M1", "SILO-NEW", WARMING_SEQUENCE)
        old_silo_candidate = {
            "source": "causal_nearest_valid",
            "value": 150.0,
            "ts": "2026-12-06T08:13:50Z",
            "silo_id": "SILO-OLD",
            "frame_id": "OLD-1",
        }
        rep = self.svc.resolve_channel(
            mixer_id="M1", silo_id="SILO-NEW", field="discharge_temp_c",
            decision_ts=DECISION_TS, candidates=[old_silo_candidate],
        )
        cross = [r for r in rep.rejected if r.reason == "CROSS_SILO_READING_REJECTED"]
        self.assertEqual(len(cross), 1)
        self.assertEqual(cross[0].silo_id, "SILO-OLD")
        # Same-silo window wins, so the real heating trend is preserved (not flattened).
        self.assertEqual(rep.winning_source, "causal_nearest_valid")
        self.assertEqual(rep.resolved_value, 168.0)
        self.assertTrue(any("cross-silo" in note for note in rep.conflict_notes))

    def test_old_silo_window_cannot_be_read_for_new_silo_after_switch(self) -> None:
        # The previous silo has a healthy window; the freshly switched silo has none.
        _ingest_temps(self.svc, "M1", "SILO-OLD", WARMING_SEQUENCE)
        rep = self.svc.resolve_channel(
            mixer_id="M1", silo_id="SILO-JUST-SWITCHED", field="discharge_temp_c",
            decision_ts=DECISION_TS,
        )
        # The new silo's empty window must not borrow SILO-OLD's 168-ish readings.
        self.assertFalse(rep.window_eligible)
        self.assertEqual(rep.window_frame_count, 0)
        self.assertNotEqual(rep.resolved_value, 168.0)

    def test_underfilled_new_silo_with_cross_silo_candidate_uses_conservative_baseline(self) -> None:
        # New silo only has two frames -> window eliminated; old-silo reading still refused.
        _ingest_temps(self.svc, "M1", "SILO-NEW", WARMING_SEQUENCE[:2])
        rep = self.svc.resolve_channel(
            mixer_id="M1", silo_id="SILO-NEW", field="discharge_temp_c",
            decision_ts=DECISION_TS,
            candidates=[{
                "source": "causal_nearest_valid", "value": 150.0,
                "ts": "2026-12-06T08:13:50Z", "silo_id": "SILO-OLD",
            }],
        )
        reasons = {r.reason for r in rep.rejected}
        self.assertIn("CROSS_SILO_READING_REJECTED", reasons)
        self.assertIn("WINDOW_INELIGIBLE_NO_FALLBACK", reasons)
        self.assertNotIn(rep.winning_source, ("causal_nearest_valid", "causal_window_baseline"))

    def test_future_explicit_candidate_is_rejected(self) -> None:
        _ingest_temps(self.svc, "M1", "SILO-N", WARMING_SEQUENCE)
        rep = self.svc.resolve_channel(
            mixer_id="M1", silo_id="SILO-N", field="discharge_temp_c",
            decision_ts=DECISION_TS,
            candidates=[{
                "source": "causal_nearest_valid", "value": 200.0,
                "ts": "2026-12-06T08:14:30Z", "silo_id": "SILO-N",
            }],
        )
        self.assertIn("FUTURE_CANDIDATE_REJECTED", {r.reason for r in rep.rejected})
        self.assertEqual(rep.resolved_value, 168.0)


class TestOrderIndependenceAndDeterminism(unittest.TestCase):
    def setUp(self) -> None:
        self.contract, self.seed = _load_configs()
        self.svc = CausalWindowMuxService(self.contract, "hash-v1", seed_baselines=self.seed)

    def test_candidate_order_does_not_change_winner(self) -> None:
        _ingest_temps(self.svc, "M1", "SILO-N", WARMING_SEQUENCE)
        candidates = [
            {"source": "plant_global_default", "value": 164.5, "silo_id": "SILO-N", "ts": DECISION_TS},
            {"source": "causal_window_baseline", "value": 166.5, "silo_id": "SILO-N", "ts": "2026-12-06T08:13:30Z"},
        ]
        rep_a = self.svc.resolve_channel(
            mixer_id="M1", silo_id="SILO-N", field="discharge_temp_c",
            decision_ts=DECISION_TS, candidates=candidates,
        )
        rep_b = self.svc.resolve_channel(
            mixer_id="M1", silo_id="SILO-N", field="discharge_temp_c",
            decision_ts=DECISION_TS, candidates=list(reversed(candidates)),
        )
        self.assertEqual(rep_a.winning_source, rep_b.winning_source)
        self.assertEqual(rep_a.resolved_value, rep_b.resolved_value)
        self.assertEqual(rep_a.request_digest, rep_b.request_digest)

    def test_ingestion_order_does_not_change_window_mean(self) -> None:
        # Stable frame ids tied to each physical reading (not ingestion position),
        # so the reading set is identical regardless of arrival order.
        points = [(f"RDG-{idx}", ts, val) for idx, (ts, val) in enumerate(WARMING_SEQUENCE)]
        svc_a = CausalWindowMuxService(self.contract, "h", seed_baselines=self.seed)
        svc_b = CausalWindowMuxService(self.contract, "h", seed_baselines=self.seed)
        for fid, ts, val in points:
            svc_a.ingest_reading(mixer_id="M1", silo_id="SILO-N", field="discharge_temp_c",
                                 value=val, event_ts=ts, frame_id=fid)
        for fid, ts, val in reversed(points):
            svc_b.ingest_reading(mixer_id="M1", silo_id="SILO-N", field="discharge_temp_c",
                                 value=val, event_ts=ts, frame_id=fid)
        ra = svc_a.resolve_channel(mixer_id="M1", silo_id="SILO-N", field="discharge_temp_c", decision_ts=DECISION_TS)
        rb = svc_b.resolve_channel(mixer_id="M1", silo_id="SILO-N", field="discharge_temp_c", decision_ts=DECISION_TS)
        self.assertEqual(ra.window_mean, rb.window_mean)
        self.assertEqual(ra.resolved_value, rb.resolved_value)
        self.assertEqual(ra.window_digest, rb.window_digest)


class TestRetrySnapshotAndContractInvalidation(unittest.TestCase):
    def setUp(self) -> None:
        self.contract, self.seed = _load_configs()
        self.svc = CausalWindowMuxService(self.contract, "hash-v1", seed_baselines=self.seed)

    def _decision_with_token(self) -> tuple:
        _ingest_temps(self.svc, "M1", "SILO-NEW", WARMING_SEQUENCE)
        cands = [{
            "source": "causal_nearest_valid", "value": 150.0,
            "ts": "2026-12-06T08:13:50Z", "silo_id": "SILO-OLD", "frame_id": "OLD-1",
        }]
        report = self.svc.resolve_channel(
            mixer_id="M1", silo_id="SILO-NEW", field="discharge_temp_c",
            decision_ts=DECISION_TS, candidates=cands,
        )
        token = self.svc.issue_retry_token(report, explicit_candidates=cands)
        return report, token, cands

    def test_retry_reuses_snapshot_and_source_identically(self) -> None:
        report, token, _ = self._decision_with_token()
        retried = self.svc.retry_with_token(token)
        self.assertEqual(retried.winning_source, report.winning_source)
        self.assertEqual(retried.resolved_value, report.resolved_value)
        self.assertEqual(retried.window_digest, report.window_digest)
        self.assertEqual(retried.request_digest, report.request_digest)
        # Token can also round-trip through its dict (JSON) form.
        retried_dict = self.svc.retry_with_token(token.to_dict())
        self.assertEqual(retried_dict.resolved_value, report.resolved_value)

    def test_retry_refused_after_contract_version_change(self) -> None:
        _, token, _ = self._decision_with_token()
        new_contract = json.loads(json.dumps(self.contract))
        new_contract["version"] = 2
        self.svc.invalidate_cache("hash-v2", new_contract)
        with self.assertRaises(CausalWindowError) as ctx:
            self.svc.retry_with_token(token)
        self.assertEqual(ctx.exception.code, "RETRY_CONTRACT_VERSION_CHANGED")
        self.assertEqual(self.svc.retry_registry_size, 0)

    def test_retry_refuses_tampered_snapshot(self) -> None:
        _, token, _ = self._decision_with_token()
        payload = token.to_dict()
        payload["frozen_readings"][0]["value"] = 999.0
        with self.assertRaises(CausalWindowError) as ctx:
            self.svc.retry_with_token(payload)
        self.assertEqual(ctx.exception.code, "RETRY_SNAPSHOT_TAMPERED")

    def test_retry_does_not_switch_source_when_window_grows(self) -> None:
        report, token, cands = self._decision_with_token()
        # A newer same-silo reading arrives after the pinned decision; the retry must
        # still replay the frozen snapshot rather than re-adjudicating on the new data.
        self.svc.ingest_reading(
            mixer_id="M1", silo_id="SILO-NEW", field="discharge_temp_c",
            value=180.0, event_ts="2026-12-06T08:13:55Z", frame_id="LATER",
        )
        retried = self.svc.retry_with_token(token)
        self.assertEqual(retried.resolved_value, report.resolved_value)
        self.assertEqual(len(retried.eligible_readings), len(report.eligible_readings))

    def test_frame_resolution_caches_and_issues_tokens_only_for_outaged_channels(self) -> None:
        _ingest_temps(self.svc, "M1", "SILO-N", WARMING_SEQUENCE)
        sensors = {"discharge_temp_c": None, "bitumen_ratio": 0.048}
        first = self.svc.resolve_frame(
            mixer_id="M1", silo_id="SILO-N", decision_ts=DECISION_TS, sensors=sensors,
        )
        second = self.svc.resolve_frame(
            mixer_id="M1", silo_id="SILO-N", decision_ts=DECISION_TS, sensors=sensors,
        )
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        # Only the outaged temperature channel gets a retry token.
        self.assertIn("discharge_temp_c", first.retry_tokens)
        self.assertNotIn("bitumen_ratio", first.retry_tokens)

    def test_invalidation_clears_decision_cache(self) -> None:
        _ingest_temps(self.svc, "M1", "SILO-N", WARMING_SEQUENCE)
        sensors = {"discharge_temp_c": None}
        self.svc.resolve_frame(mixer_id="M1", silo_id="SILO-N", decision_ts=DECISION_TS, sensors=sensors)
        self.assertGreater(self.svc.cache_size, 0)
        self.svc.invalidate_cache("hash-v2", self.contract)
        self.assertEqual(self.svc.cache_size, 0)
        self.assertEqual(self.svc.invalidation_count, 1)
        self.assertEqual(self.svc.config_hash, "hash-v2")


class TestCausalWindowInputValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.contract, self.seed = _load_configs()
        self.svc = CausalWindowMuxService(self.contract, "hash-v1", seed_baselines=self.seed)

    def test_non_numeric_and_non_finite_readings_rejected(self) -> None:
        for bad in ("offline", float("nan"), float("inf"), True):
            with self.assertRaises(CausalWindowError):
                self.svc.ingest_reading(
                    mixer_id="M1", silo_id="SILO-N", field="discharge_temp_c",
                    value=bad, event_ts=DECISION_TS, frame_id="BAD",
                )

    def test_missing_unit_identifiers_rejected(self) -> None:
        with self.assertRaises(CausalWindowError):
            self.svc.ingest_reading(
                mixer_id="", silo_id="SILO-N", field="discharge_temp_c",
                value=165.0, event_ts=DECISION_TS, frame_id="F",
            )

    def test_unknown_field_without_plant_default_raises(self) -> None:
        with self.assertRaises(CausalWindowError) as ctx:
            self.svc.resolve_channel(
                mixer_id="M1", silo_id="SILO-N", field="nonexistent_channel", decision_ts=DECISION_TS,
            )
        self.assertEqual(ctx.exception.code, "MISSING_PLANT_DEFAULT")

    def test_live_sensor_takes_precedence_over_window(self) -> None:
        _ingest_temps(self.svc, "M1", "SILO-N", WARMING_SEQUENCE)
        rep = self.svc.resolve_channel(
            mixer_id="M1", silo_id="SILO-N", field="discharge_temp_c",
            decision_ts=DECISION_TS, live_value=172.5,
        )
        self.assertEqual(rep.winning_source, "live_sensor")
        self.assertEqual(rep.resolved_value, 172.5)


if __name__ == "__main__":
    unittest.main()
