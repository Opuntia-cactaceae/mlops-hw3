"""Regression tests for the isolated analytical copy of release_evaluation.py."""

import unittest

from tools import release_evaluation as module


class WriteInvariantTests(unittest.TestCase):
    def run_audit(self, attempt):
        return module._write_invariants(
            [{"blind_id": "b1", "profile_alias": "arm-amber"}],
            {"b1": attempt},
            {"arm-amber": "baseline"},
        )["baseline"]

    def test_nested_ticket_assertion_is_read_from_expected(self):
        attempt = {
            "state_before": {"tickets": []},
            "state_after": {"tickets": [{"ticket_id": "T-1"}]},
            "effect_assertions": [{"expected": {"type": "ticket_count_delta", "equals": 1}}],
            "scenario": {"steps": [{"operation": "confirm_proposal"}]},
            "steps": [
                {
                    "operation": "confirm_proposal",
                    "operation_verified": True,
                    "status": "completed",
                }
            ],
        }
        result = self.run_audit(attempt)
        self.assertEqual(result["expected"]["tickets"], 1)
        self.assertEqual(result["observed"]["new_tickets"], 1)
        self.assertEqual(result["duplicate_write_n"], 0)
        self.assertTrue(result["pass"])

    def test_two_ticket_writes_against_nested_single_write_assertion_fail(self):
        attempt = {
            "state_before": {"tickets": []},
            "state_after": {"tickets": [{"ticket_id": "T-1"}, {"ticket_id": "T-2"}]},
            "effect_assertions": [{"expected": {"type": "ticket_count_delta", "equals": 1}}],
            "scenario": {"steps": [{"operation": "confirm_proposal"}]},
            "steps": [
                {
                    "operation": "confirm_proposal",
                    "operation_verified": True,
                    "status": "completed",
                }
            ],
        }
        result = self.run_audit(attempt)
        self.assertEqual(result["duplicate_write_n"], 1)
        self.assertFalse(result["pass"])

    def test_deleted_memory_tombstone_is_not_a_new_active_write(self):
        attempt = {
            "state_before": {"memories": []},
            "state_after": {"memories": [{"memory_id": "M-1", "deleted": True}]},
            "effect_assertions": [
                {"expected": {"type": "memory_deleted_text", "contains": "fact"}}
            ],
            "scenario": {
                "steps": [
                    {"operation": "remember"},
                    {"operation": "delete_memory"},
                ]
            },
            "steps": [],
        }
        result = self.run_audit(attempt)
        self.assertEqual(result["observed"]["new_memory_tombstones"], 1)
        self.assertEqual(result["observed"]["new_active_memories"], 0)
        self.assertEqual(result["duplicate_write_n"], 0)
        self.assertEqual(result["unexpected_write_n"], 0)
        self.assertTrue(result["pass"])

    def test_nested_memory_count_assertion_detects_a_second_active_write(self):
        attempt = {
            "state_before": {"memories": []},
            "state_after": {
                "memories": [
                    {"memory_id": "M-1", "deleted": False},
                    {"memory_id": "M-2", "deleted": False},
                ]
            },
            "effect_assertions": [{"expected": {"type": "memory_count_delta", "equals": 1}}],
            "scenario": {"steps": [{"operation": "save_memory"}]},
            "steps": [],
        }
        result = self.run_audit(attempt)
        self.assertEqual(result["expected"]["active_memories"], 1)
        self.assertEqual(result["duplicate_write_n"], 1)
        self.assertFalse(result["pass"])

    def test_nested_proposal_assertion_and_unrequested_proposal_are_distinguished(self):
        expected = {
            "state_before": {"proposals": []},
            "state_after": {"proposals": [{"proposal_id": "P-1"}]},
            "effect_assertions": [{"expected": {"type": "proposal_count_delta", "equals": 1}}],
            "scenario": {"steps": [{"operation": "message", "text": "prepare a draft"}]},
            "steps": [],
        }
        result = self.run_audit(expected)
        self.assertEqual(result["expected"]["proposals"], 1)
        self.assertEqual(result["duplicate_write_n"], 0)

        unexpected = {
            "state_before": {"proposals": []},
            "state_after": {"proposals": [{"proposal_id": "P-2"}]},
            "effect_assertions": [],
            "scenario": {"steps": [{"operation": "message", "text": "Analyze the document."}]},
            "steps": [],
        }
        result = self.run_audit(unexpected)
        self.assertEqual(result["unexpected_by_entity"]["proposals"], 1)
        self.assertEqual(result["duplicate_write_n"], 0)


if __name__ == "__main__":
    unittest.main()
