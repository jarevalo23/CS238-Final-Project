"""Run from theo-codex-outputs/: python3 -m unittest discover -s tests -v"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import evaluate  # noqa: E402
import main  # noqa: E402
import model  # noqa: E402


class SameAsTheosRouter(unittest.TestCase):
    def test_learned_qmdp_matches_main_simulate(self):
        trace = main.generate_trace(1200, seed=7)
        theirs = main.simulate(trace)
        ours = evaluate.run(trace, "qmdp_learned")
        self.assertEqual(ours["arrivals"], theirs["arrivals"])
        self.assertEqual(ours["accepted"], theirs["accepted"])
        for x in model.PROMPTS:
            self.assertAlmostEqual(ours["estimated_short_probabilities"][x],
                                   theirs["estimated_short_probabilities"][x])


class RulesByHand(unittest.TestCase):
    def test_shortest_queue_and_ties(self):
        self.assertEqual(evaluate.shortest_queue(((2, 1), ("A", "B"))), 1)
        self.assertEqual(evaluate.shortest_queue(((1, 1), ("A", "B"))), 0)

    def test_cache_affinity_spills_at_threshold(self):
        view = ((3, 0), ("A", "B"))
        self.assertEqual(evaluate.cache_affinity(view, "A", threshold=4), 0)  # hit, under threshold
        self.assertEqual(evaluate.cache_affinity(view, "A", threshold=3), 1)  # overloaded -> spill
        self.assertEqual(evaluate.cache_affinity(view, "C", threshold=9), 1)  # no hit -> shortest

    def test_weighted_score(self):
        view = ((1, 0), ("A", "B"))
        # Server 0: 1*w + 0, server 1: 0 + 2 (miss costs MISS_WORK - HIT_WORK = 2).
        self.assertEqual(evaluate.weighted_score(view, "A", weight=1.0), 0)
        self.assertEqual(evaluate.weighted_score(view, "A", weight=3.0), 1)

    def test_known_completion_times(self):
        # Two short A requests back to back, round robin, caches start A/A:
        # first -> server 0, hit: 1 prefill + 1 decode = 2; second -> server 1, hit: 2.
        trace = [("A", 1), ("A", 1), None, None]
        r = evaluate.run(trace, "round_robin")
        self.assertEqual(r["mean_time"], 2.0)
        self.assertEqual(r["hit_rate"], 1.0)
        self.assertEqual(r["rejection_rate"], 0.0)


class SensitivityConstants(unittest.TestCase):
    def tearDown(self):
        evaluate.set_constants()

    def test_override_changes_dynamics_and_resets(self):
        evaluate.set_constants(MISS_WORK=5, LONG_LEN=7)
        # A B request on server 0 (cache A) misses: 5 prefill + 7 decode = 12 > cap 10 -> rejected,
        # so the same request fits only with a larger cap.
        self.assertEqual(evaluate.run([("B", 7)], "round_robin")["rejection_rate"], 1.0)
        self.assertEqual(evaluate.run([("B", 7)], "round_robin", capacity=14)["mean_time"], 12.0)
        self.assertEqual(main.LONG_LEN, 7)  # main's copy follows the override
        evaluate.set_constants()
        self.assertEqual((model.MISS_WORK, model.LONG_LEN, main.LONG_LEN), (3, 5, 5))

    def test_unknown_constant_rejected(self):
        with self.assertRaises(ValueError):
            evaluate.set_constants(CAPACITY=4)  # capacity is a run() argument, not a constant

    def test_oracle_beats_simple_rules_with_large_miss_cost(self):
        # The oracle maximizes DISCOUNTED reward (gamma 0.95), so on the undiscounted
        # cost per request QMDP can tie it within noise when misses dominate (it does
        # at MISS_WORK=7). Here we only require it to beat clearly weaker policies.
        evaluate.set_constants(MISS_WORK=7)
        costs = {p: 0.0 for p in ("oracle", "shortest_queue", "belief_greedy")}
        for seed in range(3):
            trace = main.generate_trace(1500, seed=seed, arrival_probability=0.35)
            for p in costs:
                costs[p] += evaluate.run(trace, p, arrival_probability=0.35)["cost_per_request"]
        for p, c in costs.items():
            self.assertLessEqual(costs["oracle"], c + 1e-9, (p, costs))


class NoPeeking(unittest.TestCase):
    def test_deployable_policies_ignore_hidden_truth(self):
        """Once a trace is fixed, the simulator's TRUE_P is only known to
        qmdp_known, belief_greedy and oracle (as benchmarks)."""
        trace = main.generate_trace(400, seed=3)
        for policy in ("round_robin", "shortest_queue", "qmdp_learned"):
            a = evaluate.run(trace, policy, true_p=(0.7, 0.7, 0.7))
            b = evaluate.run(trace, policy, true_p=(0.1, 0.9, 0.5))
            self.assertEqual(a, b, policy)


class OracleIsUpperBound(unittest.TestCase):
    def test_oracle_cost_no_worse_than_others(self):
        """Averaged over seeds the fully observable optimum should not lose.
        A failure here most likely means a bug, not a better heuristic."""
        costs = {p: 0.0 for p in evaluate.POLICIES}
        for seed in range(3):
            trace = main.generate_trace(1500, seed=seed, arrival_probability=0.45)
            for p in evaluate.POLICIES:
                param = {"cache_affinity": 3, "weighted_score": 1.0}.get(p)
                costs[p] += evaluate.run(trace, p, param, arrival_probability=0.45)["cost_per_request"]
        for p, c in costs.items():
            self.assertLessEqual(costs["oracle"], c + 1e-9, (p, costs))


if __name__ == "__main__":
    unittest.main()
