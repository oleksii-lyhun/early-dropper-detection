import unittest

from src.method_b_trustnet.rule_validation import (
    ReceiverRuleCounts,
    RuleState,
    SourceState,
    SpecificityCounts,
    assess_source,
    count_rule_states,
    evaluate_rule,
    validate_policy,
    wilson_one_sided,
)


PARAMS = dict(
    kappa_b_min=0.8,
    kappa_m_min=0.7,
    delta_kappa=0.1,
    alpha_kappa=0.05,
    min_benign=10,
    min_other_malware=10,
)


class RuleValidationTests(unittest.TestCase):
    def test_wilson_interval_contains_observed_rate(self):
        interval = wilson_one_sided(SpecificityCounts(18, 20), alpha=0.05)
        self.assertLessEqual(interval.lower, 0.9)
        self.assertGreaterEqual(interval.upper, 0.9)

    def test_incompatible_precedes_local_evaluation(self):
        decision = evaluate_rule(
            SpecificityCounts(0, 0), SpecificityCounts(0, 0),
            compatible=False, **PARAMS)
        self.assertEqual(decision.state, RuleState.INCOMPATIBLE)
        self.assertIsNone(decision.benign)

    def test_insufficient_negative_subclass_is_deferred(self):
        decision = evaluate_rule(
            SpecificityCounts(9, 9), SpecificityCounts(50, 50),
            compatible=True, **PARAMS)
        self.assertEqual(decision.state, RuleState.DEFERRED)
        self.assertIsNone(decision.benign)

    def test_clear_acceptance_and_rejection(self):
        accepted = evaluate_rule(
            SpecificityCounts(100, 100), SpecificityCounts(100, 100),
            compatible=True, **PARAMS)
        rejected = evaluate_rule(
            SpecificityCounts(0, 100), SpecificityCounts(100, 100),
            compatible=True, **PARAMS)
        self.assertEqual(accepted.state, RuleState.ACCEPTED)
        self.assertEqual(rejected.state, RuleState.REJECTED)

    def test_crossing_interval_is_deferred(self):
        decision = evaluate_rule(
            SpecificityCounts(8, 10), SpecificityCounts(7, 10),
            compatible=True, **PARAMS)
        self.assertEqual(decision.state, RuleState.DEFERRED)
        self.assertIsNotNone(decision.benign)

    def test_source_minima_exclude_nondecisive_states(self):
        counts = count_rule_states([
            RuleState.ACCEPTED, RuleState.REJECTED,
            RuleState.DEFERRED, RuleState.INCOMPATIBLE,
        ])
        self.assertEqual(counts.evaluated, 2)
        assessment = assess_source(
            {0: counts, 1: ReceiverRuleCounts(rejected=2)},
            min_evaluated_rules=2, min_receivers=2)
        self.assertEqual(assessment.state, SourceState.FLAGGED)
        self.assertEqual(assessment.median_rejection_fraction, 0.75)

    def test_empty_or_below_minimum_source_is_undefined(self):
        empty = assess_source({}, min_evaluated_rules=1, min_receivers=1)
        deferred_only = assess_source(
            {0: ReceiverRuleCounts(deferred=100)},
            min_evaluated_rules=1, min_receivers=1)
        self.assertEqual(empty.state, SourceState.UNDEFINED)
        self.assertEqual(deferred_only.state, SourceState.UNDEFINED)
        self.assertIsNone(deferred_only.median_rejection_fraction)

    def test_sufficient_nonflagged_source_is_still_undefined(self):
        assessment = assess_source(
            {0: ReceiverRuleCounts(accepted=4),
             1: ReceiverRuleCounts(accepted=3, rejected=1)},
            min_evaluated_rules=4, min_receivers=2)
        self.assertEqual(assessment.state, SourceState.UNDEFINED)
        self.assertEqual(assessment.median_rejection_fraction, 0.125)

    def test_policy_rejects_nonpositive_source_minima(self):
        with self.assertRaises(ValueError):
            validate_policy(**PARAMS, min_evaluated_rules=0, min_receivers=1)


if __name__ == "__main__":
    unittest.main()
