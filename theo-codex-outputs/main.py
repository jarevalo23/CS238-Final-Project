"""Run with: python3 final_project/main.py. Requires NumPy.

One learned QMDP router: simulation, filtering, value iteration, Beta learning.
Servers are numbered 0 and 1. Work is measured in time steps.
"""

import random
import model


SEED = 42
STEPS = 10000
REPLAN_EVERY = 10
PROMPTS = model.PROMPTS
FREQUENCIES = (0.6, 0.3, 0.1)
TRUE_P = (0.7, 0.7, 0.7)  # Simulator truth; hidden from the router.
ARRIVAL_PROBABILITY = 0.25
CAPACITY = model.CAPACITY
SHORT_LEN, LONG_LEN = model.SHORT_LEN, model.LONG_LEN


def generate_trace(steps=STEPS, seed=SEED, arrival_probability=ARRIVAL_PROBABILITY,
                   frequencies=FREQUENCIES, true_p=TRUE_P):
    """Generate a reproducible sequence of incoming requests."""
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a nonnegative integer.")
    if not 0 <= arrival_probability <= 1:
        raise ValueError("Arrival probability must be in [0, 1].")
    model.validate_probabilities(frequencies, "Prompt frequencies", sum_to_one=True)
    model.validate_probabilities(true_p, "True short-response probabilities")
    rng = random.Random(seed)
    trace = []
    for _ in range(steps):
        if rng.random() < arrival_probability:
            x = rng.choices(PROMPTS, weights=frequencies)[0]
            p_short = true_p[PROMPTS.index(x)]
            if rng.random() < p_short:
                decode = SHORT_LEN
            else:
                decode = LONG_LEN
            trace.append((x, decode))
        else:
            trace.append(None)
    return trace


def update(beta, finished_request):
    # Algorithms for Decision Making, §4.2.1: Beta-Bernoulli update.
    # Called once per eligible completion; beta[x] holds [alpha, beta].
    x = finished_request["prompt"]
    if finished_request["decode"] == SHORT_LEN:
        beta[x][0] += 1
    elif finished_request["decode"] == LONG_LEN:
        beta[x][1] += 1
    else:
        raise ValueError("Completed response must be short or long.")


def simulate(trace, arrival_probability=ARRIVAL_PROBABILITY, replan_every=REPLAN_EVERY,
             frequencies=FREQUENCIES, capacity=CAPACITY, gamma=model.GAMMA):
    """Run one QMDP router, learning response probabilities at completion."""
    if type(replan_every) is not int or replan_every <= 0:
        raise ValueError("Replanning interval must be a positive integer.")
    for request in trace:
        if request is not None:
            if len(request) != 2 or request[0] not in PROMPTS or request[1] not in (SHORT_LEN, LONG_LEN):
                raise ValueError("Trace entries must be None or (prompt, short/long decode).")
    # Only learned estimates enter the planner; TRUE_P is not an input here.
    problem = model.make_model((0.5, 0.5, 0.5), arrival_probability,
                               frequencies, capacity, gamma)
    solution = model.solve(problem)
    # Initial belief: both queues empty and both caches A, with probability 1.
    s = ((), (), *model.INITIAL_CACHES)
    b = {s: 1.0}
    pending = [[], []]  # Observable prompt type and learning eligibility.
    beta = {x: [1, 1] for x in PROMPTS}
    arrivals = accepted = completed_count = learning_samples = 0
    planning_solves = 1
    max_belief_states = 1
    t = 0

    # Finish outstanding jobs after arrivals stop so they can update Beta counts.
    while t < len(trace) or s[0] or s[1]:
        if t and t < len(trace) and t % replan_every == 0:
            p = tuple(beta[x][0] / sum(beta[x]) for x in PROMPTS)
            if any(abs(p[j] - problem["p"][j]) > 1e-12 for j in range(3)):
                # Only probabilities changed. Reuse transition/reward tables.
                problem["p"][:] = p
                solution = model.solve(problem, U=solution["U"])
                planning_solves += 1

        request = trace[t] if t < len(trace) else None
        x, decode = request if request else (None, None)
        a, eligible = None, False
        if request:
            a = int(model.scores(b, x, problem, solution["Gamma"]).argmax())
            eligible = model.guaranteed_fit(b, x, a, capacity)
            arrivals += 1

        # Hidden decode/work are used only by the simulator, after the decision.
        s, _, observation = model.transition(s, x, decode, a, capacity)
        admitted, _, _, completed = observation
        b = model.update(b, x, a, observation, problem["p"], capacity)
        max_belief_states = max(max_belief_states, len(b))
        if request and admitted:
            pending[a].append({"prompt": x, "learn": eligible})
            accepted += 1

        for i, finished_decode in enumerate(completed):
            if finished_decode is not None:
                job = pending[i].pop(0)
                job["decode"] = finished_decode  # Revealed only at completion.
                completed_count += 1
                if job["learn"]:
                    update(beta, job)
                    learning_samples += 1
        t += 1

    if completed_count != accepted:
        raise RuntimeError("Every accepted request must finish after draining.")
    return {
        "arrivals": arrivals,
        "accepted": accepted,
        "rejected": arrivals - accepted,
        "completed": completed_count,
        "estimated_short_probabilities": {x: beta[x][0] / sum(beta[x]) for x in PROMPTS},
        "learning_samples": learning_samples,
        "training_counts": {x: {"short": beta[x][0] - 1, "long": beta[x][1] - 1}
                            for x in PROMPTS},
        "planning_solves": planning_solves,
        "max_belief_states": max_belief_states,
        "bellman_residual": solution["residual"],
    }


if __name__ == "__main__":
    result = simulate(generate_trace())
    for name, value in result.items():
        print(f"{name}: {value}")
