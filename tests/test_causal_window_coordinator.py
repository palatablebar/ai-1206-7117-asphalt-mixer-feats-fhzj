"""Integration tests for causal window mux wiring through the coordinator and vault."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from asphalt_mixer_feats.causal_window_mux.contracts import CausalWindowError
from asphalt_mixer_feats.feat_coordinator import build_default_coordinator


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


class TestCausalWindowCoordinator(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = _project_root()
        self.root = root
        self.coord = build_default_coordinator(
            db_path=Path(self._tmp.name) / "causal.sqlite3",
            contract_path=root / "configs" / "asphalt_feature_contract.json",
            seed_path=root / "configs" / "mixer_baseline_seed.json",
            audit_export_path=Path(self._tmp.name) / "audit.json",
        )
        self.scenario = json.loads(
            (root / "sample_data" / "causal_window_silo_switch.json").read_text(encoding="utf-8")
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_extract_ingests_causal_windows_and_emits_verifiable_resolution(self) -> None:
        result = self.coord.extract_features(
            {
                "decision_ts": self.scenario["decision_ts"],
                "frames": self.scenario["frames"],
                "causal_candidates": {
                    "SWITCH-OUTAGE-004": self.scenario["cross_silo_candidates"],
                },
            }
        )
        outage_frame = next(
            f for f in result["processed_frames"] if f["frame_id"] == "SWITCH-OUTAGE-004"
        )
        causal = outage_frame["causal_window_resolution"]
        report = causal["channel_reports"]["discharge_temp_c"]

        # The three pre-outage same-silo readings form an eligible window.
        self.assertTrue(report["window_eligible"])
        self.assertEqual(report["eligible_frame_count"], 3)
        # Old-silo reading is structurally refused; new-silo nearest reading keeps warming trend.
        self.assertTrue(
            any(r["reason"] == "CROSS_SILO_READING_REJECTED" for r in report["rejected"])
        )
        self.assertEqual(report["winning_source"], "causal_nearest_valid")
        self.assertEqual(report["resolved_value"], 168.6)
        # A retry token is attached and replays to the identical source/value.
        token = causal["retry_tokens"]["discharge_temp_c"]
        retried = self.coord.resolve_causal_window({"retry_token": token})
        self.assertEqual(retried["channel"]["winning_source"], "causal_nearest_valid")
        self.assertEqual(retried["channel"]["resolved_value"], 168.6)

    def test_underfilled_new_silo_eliminates_window_and_uses_conservative_default(self) -> None:
        under = self.scenario["underfilled_silo"]
        # Ingest only two frames for the freshly switched silo, then adjudicated outage.
        self.coord.ingest_causal_frames(
            {"decision_ts": self.scenario["decision_ts"], "frames": under["frames"]}
        )
        res = self.coord.resolve_causal_window(
            {
                "mixer_id": under["mixer_id"],
                "silo_id": under["silo_id"],
                "decision_ts": self.scenario["decision_ts"],
                "sensors": {"discharge_temp_c": None},
                "extra_candidates": {
                    "discharge_temp_c": self.scenario["cross_silo_candidates"],
                },
            }
        )
        report = res["channel_reports"]["discharge_temp_c"]
        self.assertFalse(report["window_eligible"])
        self.assertEqual(report["eligible_frame_count"], 2)
        reasons = {r["reason"] for r in report["rejected"]}
        self.assertIn("WINDOW_INELIGIBLE_NO_FALLBACK", reasons)
        self.assertIn("CROSS_SILO_READING_REJECTED", reasons)
        # Must not import the old silo's 152.0 nor fabricate a window mean.
        self.assertNotIn(report["winning_source"], ("causal_nearest_valid", "causal_window_baseline"))
        self.assertNotEqual(report["resolved_value"], 152.0)

    def test_contract_publish_invalidates_retry_tokens_and_caches(self) -> None:
        self.coord.ingest_causal_frames(
            {"decision_ts": self.scenario["decision_ts"], "frames": self.scenario["frames"]}
        )
        decision = self.coord.resolve_causal_window(
            {
                "mixer_id": "MIXER-A1",
                "silo_id": "SILO-EAST-03",
                "field": "discharge_temp_c",
                "decision_ts": self.scenario["decision_ts"],
                "candidates": self.scenario["cross_silo_candidates"],
            }
        )
        token = decision["retry_token"]
        self.assertEqual(self.coord.causal_window_mux.retry_registry_size, 1)

        # Publish a new contract version; the vault broadcasts invalidation to the causal mux.
        state_before = self.coord.contract_vault.current_state()
        self.coord.publish_contract(
            {
                "expected_version": state_before.active_version,
                "contract_patch": {"outage_policy": {"causal_window": {"min_window_frames": 4}}},
            }
        )
        self.assertEqual(self.coord.causal_window_mux.retry_registry_size, 0)
        with self.assertRaises(CausalWindowError) as ctx:
            self.coord.resolve_causal_window({"retry_token": token})
        self.assertEqual(ctx.exception.code, "RETRY_CONTRACT_VERSION_CHANGED")

        # The new policy (4 frames) is now active: the same 3-frame window is no longer eligible.
        after = self.coord.resolve_causal_window(
            {
                "mixer_id": "MIXER-A1",
                "silo_id": "SILO-EAST-03",
                "field": "discharge_temp_c",
                "decision_ts": self.scenario["decision_ts"],
            }
        )
        self.assertFalse(after["channel"]["window_eligible"])
        self.assertEqual(after["config_hash"], self.coord.causal_window_mux.config_hash)

    def test_contract_state_reports_causal_window_cache_epoch(self) -> None:
        state = self.coord.contract_state()
        self.assertIn("causal_window_mux", state["downstream_caches"])
        info = state["downstream_caches"]["causal_window_mux"]
        self.assertEqual(info["invalidation_count"], 0)
        self.assertEqual(info["config_hash"], state["config_hash"])


if __name__ == "__main__":
    unittest.main()
