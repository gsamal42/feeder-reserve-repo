"""Exercise the publication allowlist with artificial aggregates."""
import json
import unittest

from submission.prototype.dashboard import MONTHS, safe_payload


class DashboardTest(unittest.TestCase):
    def setUp(self):
        self.row = {
            "scores": {"selected": {"n": 100, "wape": .2, "meter_id": "disallowed"},
                       "baseline": {"n": 100, "wape": .3}},
            "planning": {"cohort": 80, "days": 1, "peak": {},
                         "sample": {"day": 1, "coverage": .99, "actual": [1] * 12,
                                    "forecasts": {"selected": [1] * 12, "baseline": [2] * 12}}},
        }

    def test_allowlist_and_coarse_aggregation(self):
        result = safe_payload({"months": dict.fromkeys(MONTHS, self.row)})
        self.assertNotIn("disallowed", result)
        self.assertEqual(len(json.loads(result)["months"][MONTHS[0]]["sample"]["actual"]), 12)

    def test_small_roster_is_rejected(self):
        self.row["planning"]["cohort"] = 49
        with self.assertRaisesRegex(ValueError, "Insufficient aggregation"):
            safe_payload({"months": dict.fromkeys(MONTHS, self.row)})


if __name__ == "__main__":
    unittest.main()
