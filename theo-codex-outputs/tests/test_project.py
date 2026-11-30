"""Run: python3 -m unittest discover -s final_project/tests -v"""

import unittest
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

# The application uses the simple `import model` for direct execution.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main
import model as planning


EMPTY = ((), (), "A", "A")


class FilterTests(unittest.TestCase):
    def test_predict_then_learn_from_noncompletion(self):
        _, _, o = planning.transition(EMPTY, "A", 5, 0)
        b = planning.update({EMPTY: 1}, "A", 0, o, (0.7,) * 3)
        short, long = (((1, 1),), (), "A", "A"), (((5, 5),), (), "A", "A")
        self.assertAlmostEqual(b[short], 0.7)
        self.assertAlmostEqual(b[long], 0.3)
        actual, _, o = planning.transition(long, None, None, None)
        b = planning.update(b, None, None, o, (0.7,) * 3)
        self.assertEqual(b, {actual: 1.0})  # Four units left, definitely long.

    def test_completion_rules_out_long(self):
        _, _, o = planning.transition(EMPTY, "A", 1, 0)
        b = planning.update({EMPTY: 1}, "A", 0, o, (0.7,) * 3)
        _, _, o = planning.transition((((1, 1),), (), "A", "A"), None, None, None)
        self.assertEqual(planning.update(b, None, None, o, (0.7,) * 3), {EMPTY: 1})

    def test_rejection_reveals_information(self):
        s = (((5, 5),), (), "A", "A")
        next_s, reward, o = planning.transition(s, "A", 5, 0)
        self.assertEqual(reward, -30)
        self.assertEqual(planning.update({s: 1}, "A", 0, o, (0.7,) * 3), {next_s: 1})

    def test_impossible_observation_fails_visibly(self):
        with self.assertRaises(ValueError):
            planning.update({EMPTY: 1}, None, None,
                            (None, (1, 0), ("A", "A"), (None, None)), (0.7,) * 3)

    def test_true_state_stays_in_support(self):
        s, b = EMPTY, {EMPTY: 1}
        for t, request in enumerate(main.generate_trace(400, 13, 1)):
            x, decode = request
            a = t % 2
            s, _, o = planning.transition(s, x, decode, a)
            b = planning.update(b, x, a, o, main.TRUE_P)
            self.assertIn(s, b)
            self.assertAlmostEqual(sum(b.values()), 1)
            self.assertTrue(all(m > 0 for m in b.values()))

    def test_learning_eligibility_does_not_depend_on_realized_decode(self):
        fits = (((4, 5),), (), "A", "A")
        selective = (((5, 5),), (), "A", "A")
        self.assertTrue(planning.guaranteed_fit({fits: 1}, "A", 0, 10))
        self.assertFalse(planning.guaranteed_fit({fits: 0.9, selective: 0.1}, "A", 0, 10))


class PlanningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = planning.make_model()
        cls.solution = planning.solve(cls.model)

    def test_bellman_residual_and_initialization(self):
        self.assertLess(self.solution["residual"], 1e-8)
        self.assertEqual(len(self.solution["U"]), 11 * 11 * 3 * 3)
        self.assertTrue(np.all(self.solution["U"] <= 0))

    def test_two_backups_match_independent_recursive_enumeration(self):
        model = self.model

        def expected(s, depth):
            if depth == 0:
                return 0
            idle, _, _ = planning.transition(s, None, None, None)
            value = (1 - model["arrival_probability"]) * model["gamma"] * expected(idle, depth - 1)
            for j, x in enumerate(main.PROMPTS):
                for decode, probability in ((1, model["p"][j]), (5, 1 - model["p"][j])):
                    choices = []
                    for a in (0, 1):
                        nxt, reward, _ = planning.transition(s, x, decode, a)
                        choices.append(reward + model["gamma"] * expected(nxt, depth - 1))
                    value += model["arrival_probability"] * model["frequencies"][j] * probability * max(choices)
            return value

        U = np.zeros(len(model["idle"]))
        U = planning.backup(model, planning.backup(model, U))
        for s in (EMPTY, (((6, 5),), (), "B", "C"), (((4, 1),), ((3, 5),), "C", "A")):
            self.assertAlmostEqual(U[planning.aggregate_index(s, 10)], expected(s, 2))

    def test_aggregate_transitions_match_fifo_dynamics(self):
        s = EMPTY
        for request in main.generate_trace(100, 2, 1):
            x, decode = request
            index = planning.aggregate_index(s, 10)
            for a in (0, 1):
                nxt, reward, _ = planning.transition(s, x, decode, a)
                slot = (index, main.PROMPTS.index(x), 0 if decode == 1 else 1, a)
                self.assertEqual(self.model["rewards"][slot], reward)
                self.assertEqual(self.model["successors"][slot], planning.aggregate_index(nxt, 10))
            s, _, _ = planning.transition(s, x, decode, 0)

    def test_qmdp_scores_are_belief_weighted_action_values(self):
        other = (((5, 5),), (), "B", "A")
        b = {EMPTY: 0.7, other: 0.3}
        scores = planning.scores(b, "A", self.model, self.solution["Gamma"])
        expected = np.zeros(2)
        for s, mass in b.items():
            p_short = self.model["p"][0]
            for k, probability in ((0, p_short), (1, 1 - p_short)):
                expected += mass * probability * self.solution["Gamma"][planning.aggregate_index(s, 10), 0, k]
        np.testing.assert_allclose(scores, expected)

    def test_no_arrivals_and_zero_discount(self):
        model = planning.make_model(arrival_probability=0)
        self.assertTrue(np.all(planning.solve(model)["U"] == 0))
        model = planning.make_model(gamma=0)
        np.testing.assert_allclose(planning.solve(model)["Gamma"], model["rewards"])


class SimulationTests(unittest.TestCase):
    def test_drain_completes_all_accepted_jobs(self):
        result = main.simulate([("A", 5), ("A", 1)])
        self.assertEqual(result["arrivals"], 2)
        self.assertEqual(result["completed"], result["accepted"])
        self.assertEqual(result["learning_samples"], 2)

    def test_empty_traffic(self):
        result = main.simulate([None] * 5)
        self.assertEqual(result["completed"], 0)
        self.assertEqual(result["estimated_short_probabilities"], dict.fromkeys(main.PROMPTS, 0.5))

    def test_adaptive_replanning(self):
        result = main.simulate(main.generate_trace(600, 5), replan_every=200)
        self.assertEqual(result["accepted"] + result["rejected"], result["arrivals"])
        self.assertEqual(result["completed"], result["accepted"])
        self.assertGreater(result["planning_solves"], 1)
        self.assertGreater(result["learning_samples"], 0)
        self.assertLess(result["bellman_residual"], 1e-8)

    def test_completion_beta_update(self):
        beta = {x: [1, 1] for x in main.PROMPTS}
        main.update(beta, {"prompt": "A", "decode": 1})
        self.assertEqual(beta["A"], [2, 1])
        main.update(beta, {"prompt": "A", "decode": 5})
        self.assertEqual(beta["A"], [2, 2])

    def test_trace_is_reproducible_and_probability_edges_work(self):
        self.assertEqual(main.generate_trace(100, seed=42), main.generate_trace(100, seed=42))
        self.assertEqual(main.generate_trace(10, arrival_probability=0), [None] * 10)
        trace = main.generate_trace(10, arrival_probability=1, frequencies=(0, 1, 0), true_p=(0, 1, 0))
        self.assertEqual(trace, [("B", main.SHORT_LEN)] * 10)

    def test_no_hidden_true_probability_input_to_router(self):
        trace = main.generate_trace(80, seed=4)
        first = main.simulate(trace, replan_every=40)
        with patch.object(main, "TRUE_P", (0.1, 0.2, 0.3)):
            second = main.simulate(trace, replan_every=40)
        self.assertEqual(first, second)

    def test_alternative_response_lengths_are_used_consistently(self):
        with patch.object(planning, "SHORT_LEN", 2), patch.object(planning, "LONG_LEN", 7), \
             patch.object(main, "SHORT_LEN", 2), patch.object(main, "LONG_LEN", 7):
            trace = main.generate_trace(30, arrival_probability=1, true_p=(1, 1, 1))
            self.assertTrue(all(decode == 2 for x, decode in trace))
            result = main.simulate(trace)
            self.assertEqual(result["completed"], result["accepted"])
            self.assertTrue(all(v["long"] == 0 for v in result["training_counts"].values()))

    def test_invalid_settings_fail_before_simulation(self):
        for kwargs in ({"frequencies": (0.5, 0.5, 0.5)}, {"true_p": (0.7, float("nan"), 0.7)},
                       {"arrival_probability": -0.1}, {"steps": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                main.generate_trace(**kwargs)
        with self.assertRaises(ValueError):
            main.simulate([("A", 4)])
        with self.assertRaises(ValueError):
            main.simulate([], replan_every=0)


class DynamicsTests(unittest.TestCase):
    def test_latency_and_reward_for_hit_short_and_miss_long(self):
        for prompt, decode, duration in (("A", 1, 2), ("B", 5, 8)):
            s, reward, o = planning.transition(EMPTY, prompt, decode, 0)
            self.assertEqual(reward, -duration)
            elapsed = 1
            while s[0]:
                s, _, o = planning.transition(s, None, None, None)
                elapsed += 1
            self.assertEqual(elapsed, duration)
            self.assertEqual(o[3][0], decode)

    def test_exact_cap_admission_and_rejection_preserve_cache(self):
        s = (((6, 5),), (), "B", "A")
        next_s, reward, o = planning.transition(s, "A", 1, 0)
        self.assertTrue(o[0])  # 6 + miss 3 + short 1 = 10, accepted.
        self.assertEqual(reward, -10)
        self.assertEqual(sum(r for r, d in next_s[0]), 9)  # Then one unit served.
        next_s, reward, o = planning.transition(s, "A", 5, 0)
        self.assertFalse(o[0])
        self.assertEqual(next_s[2], "B")
        self.assertEqual(sum(r for r, d in next_s[0]), 5)

    def test_fifo_and_parallel_processing(self):
        s = (((1, 1), (2, 1)), ((2, 1),), "A", "B")
        new_s, _, o = planning.transition(s, None, None, None)
        self.assertEqual(new_s[0], ((2, 1),))  # Next job doesn't start this step.
        self.assertEqual(new_s[1], ((1, 1),))
        self.assertEqual(o[3], (1, None))

    def test_value_iteration_guards_and_probability_refresh(self):
        problem = planning.make_model()
        old = planning.solve(problem)
        problem["p"][:] = (0.2, 0.4, 0.8)
        warm = planning.solve(problem, U=old["U"])
        fresh = planning.solve(planning.make_model((0.2, 0.4, 0.8)))
        np.testing.assert_allclose(warm["U"], fresh["U"], atol=1e-6)
        with self.assertRaises(ValueError):
            planning.solve(problem, U=np.zeros(3))
        with self.assertRaises(RuntimeError):
            planning.solve(problem, k_max=1)
        for kwargs in ({"gamma": 1}, {"capacity": 0}, {"p": (1, -1, 1)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                planning.make_model(**kwargs)



if __name__ == "__main__":
    unittest.main()
