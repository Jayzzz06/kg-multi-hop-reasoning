import math
import random
import unittest

from src.diagnosis import (FAULTS, RULES, Rule, bayes_posterior, combine_bba,
                           diagnostic_report, ds_masses, ds_predict,
                           forward_chain, hybrid_predict, rule_predict)
from src.experiments import corrupt, evaluate, make_dataset


class DiagnosisTests(unittest.TestCase):
    def setUp(self):
        self.case = {"vibration": "high", "temperature": "normal", "current": "normal"}

    def test_bayes_normalized_and_partial_input(self):
        for observation in (self.case, {"temperature": "high"}, {}):
            posterior = bayes_posterior(observation)
            self.assertAlmostEqual(sum(posterior.values()), 1.0)
            self.assertEqual(set(posterior), set(FAULTS))

    def test_invalid_sensor_input_rejected(self):
        for observation in ({"humidity": "high"}, {"temperature": "extreme"}):
            with self.assertRaises(ValueError):
                bayes_posterior(observation)
            with self.assertRaises(ValueError):
                forward_chain(observation)

    def test_rule_engines_agree(self):
        observation = {"vibration": "high", "temperature": "high", "current": "high"}
        naive = forward_chain(observation, indexed=False)
        indexed = forward_chain(observation, indexed=True)
        self.assertEqual(naive[0], indexed[0])
        self.assertEqual(set(naive[1]), set(indexed[1]))
        self.assertLess(indexed[2], naive[2])
        self.assertIn("shutdown", indexed[0])

    def test_rule_chains_and_cycles(self):
        rules = (Rule(frozenset({"vibration_high"}), "stage_a", "r1"),
                 Rule(frozenset({"stage_a"}), "stage_b", "r2"),
                 Rule(frozenset({"stage_b"}), "stage_a", "cycle"))
        naive = forward_chain({"vibration": "high"}, False, rules)
        indexed = forward_chain({"vibration": "high"}, True, rules)
        self.assertEqual(naive[:2], indexed[:2])
        self.assertIn("stage_b", indexed[0])

    def test_empty_antecedent_rule_fires(self):
        rules = (Rule(frozenset(), "always_true", "fact rule"),
                 Rule(frozenset({"always_true"}), "downstream", "downstream rule"))
        for indexed in (False, True):
            facts, trace, _ = forward_chain({}, indexed, rules)
            self.assertIn("always_true", facts)
            self.assertIn("downstream", facts)
            self.assertEqual(set(trace), {"fact rule", "downstream rule"})

    def test_rule_classifier_handles_unknown_and_ambiguity(self):
        self.assertEqual(rule_predict({"vibration": "low", "temperature": "low", "current": "low"}), "unknown")
        ambiguous = RULES + (Rule(frozenset({"vibration_high"}), "motor_suspect", "ambiguous"),)
        self.assertEqual(rule_predict(self.case, ambiguous), "unknown")

    def test_dempster_combination_normalized(self):
        left = {frozenset({"a"}): 0.7, frozenset({"a", "b"}): 0.3}
        right = {frozenset({"b"}): 0.6, frozenset({"a", "b"}): 0.4}
        combined, conflict = combine_bba(left, right)
        self.assertTrue(math.isclose(sum(combined.values()), 1.0))
        self.assertAlmostEqual(conflict, 0.42)

    def test_yager_transfers_total_conflict_to_frame(self):
        left, right = {frozenset({"a"}): 1.0}, {frozenset({"b"}): 1.0}
        combined, conflict = combine_bba(left, right, "yager")
        self.assertEqual(conflict, 1.0)
        self.assertEqual(combined, {frozenset(FAULTS): 1.0})

    def test_ds_partial_and_empty_observations(self):
        masses, _ = ds_masses({})
        self.assertEqual(masses, {frozenset(FAULTS): 1.0})
        self.assertEqual(ds_predict({}), "unknown")
        with self.assertRaises(ValueError):
            ds_masses(self.case, reliability=1.1)

    def test_hybrid_diagnosis_and_safety_action_separate(self):
        diagnosis, action, trace = hybrid_predict({"vibration": "high", "temperature": "high", "current": "high"})
        self.assertIn(diagnosis, FAULTS)
        self.assertEqual(action, "shutdown")
        self.assertTrue(trace)
        report = diagnostic_report(self.case)
        self.assertIn("rule_diagnosis", report)
        self.assertIn("safety_action", report)
        self.assertIn(hybrid_predict(self.case, rule_weight=10_000)[0], FAULTS)
        with self.assertRaises(ValueError):
            hybrid_predict(self.case, rule_weight=float("inf"))

    def test_noise_and_dataset_reproducible(self):
        self.assertEqual(corrupt(self.case, 0.5, random.Random(17)), corrupt(self.case, 0.5, random.Random(17)))
        self.assertEqual(make_dataset(9, 50), make_dataset(9, 50))

    def test_metrics_include_rule_coverage(self):
        metrics = evaluate(make_dataset(9, 50), rule_predict, 0.0, 11)
        self.assertGreaterEqual(metrics["coverage"], 0.0)
        self.assertLessEqual(metrics["coverage"], 1.0)
        self.assertGreaterEqual(metrics["macro_f1"], 0.0)


if __name__ == "__main__":
    unittest.main()
