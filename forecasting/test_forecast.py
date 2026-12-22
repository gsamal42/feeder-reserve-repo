"""Regression tests for issue-time isolation and the committee export."""
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from forecasting.evaluation import score
from forecasting.features import Snapshot, causal_lookup
from forecasting.model import train_data
from forecasting.panel import EPOCH, KEYS, Panel, slot
from forecasting.run import gap_stress, gather, write_prediction_file
from forecasting.seasonal import seasonal_predictions


class ForecastContract(unittest.TestCase):
    def setUp(self):
        self.issue = date(2025, 11, 1)
        self.cutoff = slot(self.issue)
        values = np.ones((2, self.cutoff + 193), "float32")
        values[1, :self.cutoff + 1] = np.nan
        self.panel = Panel(np.array(["test-a", "test-b"]), np.zeros(2, int), np.zeros(2, int), values)

    def test_frozen_features_ignore_future_observations(self):
        state = Snapshot.build(self.panel, self.cutoff)
        before = state.day(8)
        seasonal = seasonal_predictions(self.panel, state)
        self.panel.values[:, self.cutoff + 1:] = 1e6
        after = Snapshot.build(self.panel, self.cutoff)
        for left, right in zip(before, after.day(8)):
            np.testing.assert_array_equal(left, right)
        for name, profile in seasonal_predictions(self.panel, after).items():
            np.testing.assert_array_equal(seasonal[name], profile)
        requests = np.array([self.cutoff + 7 * 96, self.cutoff + 7 * 96 + 1])
        lookup = causal_lookup(self.panel.values, self.cutoff, requests, 7)
        self.assertEqual(lookup[0, 0], 1.0)  # End-of-previous-day reading.
        self.assertTrue(np.isnan(lookup[:, 1]).all())

    def test_training_months_must_be_fully_resolved(self):
        shape = (1, 2)
        data = (np.zeros(shape), np.zeros(1), np.ones(1))
        with patch("forecasting.model.training_month", return_value=data) as build:
            cache = {}
            train_data(self.panel, date(2026, 1, 1), cache=cache)
            train_data(self.panel, date(2026, 2, 1), cache=cache)
        self.assertEqual([call.args[1] for call in build.call_args_list], [
            date(2025, 11, 1), date(2025, 12, 1), date(2026, 1, 1),
        ])

    def test_export_keys_values_and_order(self):
        test = {
            KEYS[0]: np.array(["test-b", "test-a"]),
            KEYS[1]: EPOCH + np.array([self.cutoff + 2, self.cutoff + 1]) * np.timedelta64(15, "m"),
        }
        point = np.array([[2.0, 3.0], [5.0, 7.0]], "float32")
        answers = gather(self.panel, self.issue, point, test)
        np.testing.assert_array_equal(answers, [7, 2])
        with TemporaryDirectory() as root:
            path = Path(root) / "TEST_S1_predictions.csv"
            write_prediction_file(path, test, answers)
            rows = path.read_text().splitlines()
            self.assertEqual(rows[0], "METER_CODE,INTERVAL_END_TIME,pred_kwh_import")
            self.assertEqual(rows[1], "test-b,2025-11-01 00:30:00,7.0")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            gather(self.panel, self.issue, point, {k: np.repeat(v[:1], 2) for k, v in test.items()})

    def test_wape_uses_pooled_actual_energy(self):
        self.assertAlmostEqual(score([0, 9, 1], [2, 7, 2])["wape"], .5)
        self.assertIsNone(score([0], [1])["wape"])

    def test_gap_stress_masks_trend_history(self):
        issue = date(2026, 8, 1)
        end = slot(date(2026, 9, 1))
        begin = slot(issue)
        values = np.ones((4, end + 1), "float32")
        values[:, begin - 7 * 96 + 1:begin + 1] = 2.0
        panel = Panel(
            np.array([f"m-{i}" for i in range(4)]),
            np.arange(4),
            np.zeros(4, int),
            values,
        )
        result = gap_stress(panel, months=(issue,))["2026-08"]
        # With the last 7 days masked, affected feeders have 0% recent coverage
        # and must fall back cleanly to the baseline with identical affected scores.
        self.assertEqual(result["slot_trend"]["affected"], result["baseline"]["affected"])


if __name__ == "__main__":
    unittest.main()
