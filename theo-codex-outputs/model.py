"""Textbook algorithms, with sparse queue beliefs and NumPy Bellman updates.

Reference: Kochenderfer, Wheeler, Wray, Algorithms for Decision Making (2022).
"""

import numpy as np

PROMPTS = ("A", "B", "C")
SHORT_LEN, LONG_LEN = 1, 5
HIT_WORK, MISS_WORK = 1, 3
CAPACITY = 10
GAMMA = 0.95
REJECTION_PENALTY = 30
INITIAL_CACHES = ("A", "A")


def validate_probabilities(values, name, sum_to_one=False):
    """Catch invalid settings before constructing a model or generating traffic."""
    if len(values) != len(PROMPTS):
        raise ValueError(f"{name} must contain one value for each prompt type.")
    if any(not np.isfinite(v) or not 0 <= v <= 1 for v in values):
        raise ValueError(f"{name} must contain finite probabilities in [0, 1].")
    if sum_to_one and not np.isclose(sum(values), 1.0, rtol=0, atol=1e-12):
        raise ValueError(f"{name} must sum to 1.")


def transition(s, x, decode, a, capacity=CAPACITY):
    """Project dynamics: admit, replace cache, serve, observe.

    s=(queue0, queue1, cache0, cache1). Each queued job is
    (remaining total work, original decode length). All states are immutable.
    Observation=(accepted, counts, caches, completed decode per server).
    """
    if x is None:
        if a is not None or decode is not None:
            raise ValueError("A step without an arrival has no action or decode length.")
    elif x not in PROMPTS or type(a) is not int or a not in (0, 1) or decode not in (SHORT_LEN, LONG_LEN):
        raise ValueError("An arrival needs a valid prompt, server index, and decode length.")
    queues = [list(s[0]), list(s[1])]
    caches = list(s[2:])
    admitted = None
    reward = 0
    if x is not None:
        prefill = HIT_WORK if caches[a] == x else MISS_WORK
        work = sum(r for r, d in queues[a]) + prefill + decode
        admitted = work <= capacity
        reward = -work if admitted else -REJECTION_PENALTY
        if admitted:
            queues[a].append((prefill + decode, decode))
            caches[a] = x
    completed = [None, None]
    for i in range(2):
        if queues[i]:
            remaining, d = queues[i][0]
            if remaining == 1:
                completed[i] = d
                queues[i].pop(0)
            else:
                queues[i][0] = (remaining - 1, d)
    new_s = (tuple(queues[0]), tuple(queues[1]), *caches)
    observation = (admitted, tuple(map(len, queues)), tuple(caches), tuple(completed))
    return new_s, reward, observation


def update(b, x, a, o, p, capacity=CAPACITY):
    # Algorithm 19.2, Eq. 19.7: discrete state filter (sparse form).
    # T and O are combined by enumerating successor/observation outcomes.
    # Here O is 1 for matching deterministic observations, otherwise 0.
    new_b = {}
    if x is None:
        outcomes = [(None, 1.0)]
    else:
        p_short = p[PROMPTS.index(x)]
        outcomes = [(SHORT_LEN, p_short), (LONG_LEN, 1 - p_short)]
    for s, mass in b.items():
        for decode, probability in outcomes:
            if probability == 0:
                continue
            new_s, _, predicted_o = transition(s, x, decode, a, capacity)
            if predicted_o == o:
                new_b[new_s] = new_b.get(new_s, 0.0) + mass * probability
    total = sum(new_b.values())
    if not np.isfinite(total) or total <= 0:
        # Fail visibly rather than silently replacing an inconsistent model.
        raise ValueError("Observation impossible under the current belief/model.")
    return {s: mass / total for s, mass in new_b.items()}


def state_index(work0, work1, cache0, cache1, capacity):
    return ((work0 * (capacity + 1) + work1) * 3 + cache0) * 3 + cache1


def make_model(p=(0.5, 0.5, 0.5), arrival_probability=0.25,
               frequencies=(0.6, 0.3, 0.1), capacity=CAPACITY, gamma=GAMMA):
    """Exact workload MDP, before the next arrival is sampled.

    The fully observable reference model sees x and decode before acting.
    The actual router does NOT: scores() averages over the hidden quantities.
    Arrival events are integrated in backup, avoiding duplicated U entries.
    """
    if type(capacity) is not int or capacity < 1:
        raise ValueError("Capacity must be a positive integer.")
    if any(type(w) is not int or w <= 0 for w in (SHORT_LEN, LONG_LEN, HIT_WORK, MISS_WORK)):
        raise ValueError("Work lengths must be positive integers.")
    if SHORT_LEN >= LONG_LEN:
        raise ValueError("SHORT_LEN must be less than LONG_LEN.")
    if not np.isfinite(REJECTION_PENALTY) or REJECTION_PENALTY < 0:
        raise ValueError("Rejection penalty must be finite and nonnegative.")
    if len(INITIAL_CACHES) != 2 or any(c not in PROMPTS for c in INITIAL_CACHES):
        raise ValueError("Specify two valid initial cache types.")
    if not 0 <= arrival_probability <= 1 or not 0 <= gamma < 1:
        raise ValueError("Invalid arrival probability or discount.")
    validate_probabilities(p, "Short-response probabilities")
    validate_probabilities(frequencies, "Prompt frequencies", sum_to_one=True)
    states = []
    for w0 in range(capacity + 1):
        for w1 in range(capacity + 1):
            for c0 in range(3):
                for c1 in range(3):
                    states.append((w0, w1, c0, c1))
    shape = (len(states), 3, 2, 2)  # state, prompt, decode outcome, action
    successors = np.empty(shape, dtype=int)
    rewards = np.empty(shape, dtype=float)
    idle = np.empty(len(states), dtype=int)
    for j, s in enumerate(states):
        w0, w1, c0, c1 = s
        idle[j] = state_index(max(0, w0 - 1), max(0, w1 - 1), c0, c1, capacity)
        for x in range(3):
            for k, decode in enumerate((SHORT_LEN, LONG_LEN)):
                for a in (0, 1):
                    work, caches = [w0, w1], [c0, c1]
                    prefill = HIT_WORK if caches[a] == x else MISS_WORK
                    total = work[a] + prefill + decode
                    if total <= capacity:
                        rewards[j, x, k, a] = -total
                        work[a] = total
                        caches[a] = x
                    else:
                        rewards[j, x, k, a] = -REJECTION_PENALTY
                    successors[j, x, k, a] = state_index(
                        max(0, work[0] - 1), max(0, work[1] - 1), *caches, capacity)
    return {"p": np.array(p, dtype=float), "arrival_probability": arrival_probability,
            "frequencies": np.array(frequencies, dtype=float), "capacity": capacity, "gamma": gamma,
            "successors": successors, "rewards": rewards, "idle": idle}


def lookahead(model, U):
    # Textbook §7.3: R(s,a) + gamma * expected successor utility.
    return model["rewards"] + model["gamma"] * U[model["successors"]]


def backup(model, U):
    # Algorithm 7.7: Bellman backup; max is inside the observed-arrival average.
    Q = lookahead(model, U)
    decode_probabilities = np.stack((model["p"], 1 - model["p"]), axis=1)
    # Axis 3 is the server choice; axis 2 is short/long decode.
    best_for_each_arrival = Q.max(axis=3)
    expected_by_prompt = (best_for_each_arrival * decode_probabilities[None, :, :]).sum(axis=2)
    arrivals = (expected_by_prompt * model["frequencies"]).sum(axis=1)
    lam = model["arrival_probability"]
    return (1 - lam) * model["gamma"] * U[model["idle"]] + lam * arrivals


def solve(model, tolerance=1e-8, k_max=10000, U=None):
    # Algorithm 7.8: value iteration, initialized to U(s)=0.
    # Algorithm 21.2 / Eq. 21.1: converged action values are QMDP alpha entries.
    if not np.isfinite(tolerance) or tolerance <= 0 or type(k_max) is not int or k_max < 1:
        raise ValueError("Tolerance and iteration limit must be positive.")
    U = np.zeros(len(model["idle"])) if U is None else np.array(U, dtype=float, copy=True)
    if U.shape != (len(model["idle"]),) or not np.all(np.isfinite(U)):
        raise ValueError("U must have one finite value per model state.")
    for k in range(k_max):
        new_U = backup(model, U)
        change = np.max(np.abs(new_U - U))
        U = new_U
        if change < tolerance:
            return {"U": U, "Gamma": lookahead(model, U), "iterations": k + 1,
                    "residual": float(np.max(np.abs(backup(model, U) - U)))}
    raise RuntimeError("Value iteration did not converge.")


def aggregate_index(s, capacity):
    return state_index(sum(r for r, d in s[0]), sum(r for r, d in s[1]),
                       PROMPTS.index(s[2]), PROMPTS.index(s[3]), capacity)


def scores(b, x, model, Gamma):
    # Algorithm 21.2: b^T alpha_a; average over the hidden incoming decode too.
    j = PROMPTS.index(x)
    probabilities = np.array((model["p"][j], 1 - model["p"][j]))
    result = np.zeros(2)
    for s, mass in b.items():
        index = aggregate_index(s, model["capacity"])
        for k, probability in enumerate(probabilities):
            result += mass * probability * Gamma[index, j, k]
    return result


def guaranteed_fit(b, x, a, capacity):
    """Choose learning samples before seeing this request's decode length.

    Both possible lengths must fit in every state the router considers possible.
    Selection then cannot favor short incoming responses over long ones.
    """
    for s in b:
        queued_work = sum(remaining for remaining, decode in s[a])
        prefill = HIT_WORK if s[2 + a] == x else MISS_WORK
        if queued_work + prefill + LONG_LEN > capacity:
            return False
    return True
