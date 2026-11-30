"""Policy evaluation for the cache-aware routing POMDP.

Run with: python3 evaluate.py            (full study, a few minutes on a laptop)
          python3 evaluate.py --quick    (small smoke version, under a minute)

What this adds on top of main.py / model.py (which it does not modify):
  * fixed-rule baselines the proposal compares against,
  * the fully observable optimal policy (the proposal's upper bound),
  * a one-step greedy policy that uses the same belief as QMDP (isolates lookahead),
  * QMDP with known p (isolates the cost of learning p),
  * multi-seed runs on identical traces, mean / p99 completion time, rejection rate,
  * a sweep over arrival rate and a heterogeneous-response-length scenario,
  * results/results.csv, results/summary.md and results/*.png figures.

The simulation loop below mirrors main.simulate step for step, so the learned QMDP
router here is Theo's router; tests/test_evaluate.py checks they produce the same run.
"""

import argparse
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

import main
import model

PROMPTS = model.PROMPTS
SHORT_LEN, LONG_LEN = model.SHORT_LEN, model.LONG_LEN

# Policies in a fixed order: this order is also the color order in every figure.
POLICIES = (
    "round_robin",      # alternate servers; ignores queues and caches
    "shortest_queue",   # fewest queued requests (observable)
    "cache_affinity",   # OpenAI-style: go to the server caching x unless it is overloaded
    "weighted_score",   # Dynamo-style: queue length * w + prefill-miss cost
    "belief_greedy",    # minimize expected immediate completion time under the belief (no lookahead)
    "qmdp_known",       # QMDP with the true p (no learning)
    "qmdp_learned",     # Theo's router: QMDP + Beta learning of p
    "oracle",           # fully observable MDP optimum: sees queued work and this request's length
)
OBSERVABLE_BASELINES = ("round_robin", "shortest_queue", "cache_affinity", "weighted_score")
TUNABLE = {  # parameter grids for the industry-style rules, tuned on separate seeds
    "cache_affinity": [1, 2, 3, 4, 5, 6],          # spill threshold on the cached server's queue count
    "weighted_score": [0.5, 1.0, 1.5, 2.0, 3.0, 4.0],  # weight on queue count vs. miss cost
}


# ---------------------------------------------------------------------------
# Routing rules. Each returns a server index 0 or 1.
# `view` is what the router observes: (queued request counts, cached prompt types).
# ---------------------------------------------------------------------------

def round_robin(arrival_number):
    return arrival_number % 2


def shortest_queue(view):
    counts, _ = view
    if counts[0] <= counts[1]:
        return 0
    return 1


def cache_affinity(view, x, threshold):
    """Send x to a server already caching x; spill to the shorter queue when
    that server has `threshold` or more queued requests (OpenAI's prompt-caching
    description: same prefix -> same machine, overflow spills)."""
    counts, caches = view
    matches = [i for i in (0, 1) if caches[i] == x]
    if matches:
        best = min(matches, key=lambda i: counts[i])
        if counts[best] < threshold:
            return best
    return shortest_queue(view)


def weighted_score(view, x, weight):
    """Dynamo-style cost: weight * queued requests + extra prefill on a miss."""
    counts, caches = view
    cost = []
    for i in (0, 1):
        miss = model.MISS_WORK - model.HIT_WORK if caches[i] != x else 0
        cost.append(weight * counts[i] + miss)
    if cost[0] <= cost[1]:
        return 0
    return 1


def belief_greedy(b, x, problem):
    """Maximize expected immediate reward R(b, a) (textbook Eq. 20.1 style),
    averaging over the belief and the hidden length of this request."""
    j = PROMPTS.index(x)
    probabilities = (problem["p"][j], 1 - problem["p"][j])
    expected = np.zeros(2)
    for s, mass in b.items():
        index = model.aggregate_index(s, problem["capacity"])
        for k, probability in enumerate(probabilities):
            expected += mass * probability * problem["rewards"][index, j, k]
    return int(expected.argmax())


def qmdp(b, x, problem, solution):
    return int(model.scores(b, x, problem, solution["Gamma"]).argmax())


def oracle(s, x, decode, problem, solution):
    """Fully observable optimum. Reads the TRUE state and this request's TRUE
    length, so it is a benchmark, never a deployable router. With full
    observability the aggregate (work0, work1, cache0, cache1) state is exact:
    service is one unit per step whatever the job mix, and reward depends only
    on total queued work."""
    index = model.aggregate_index(s, problem["capacity"])
    k = 0 if decode == SHORT_LEN else 1
    return int(solution["Gamma"][index, PROMPTS.index(x), k].argmax())


# ---------------------------------------------------------------------------
# One run of one policy on one trace.
# ---------------------------------------------------------------------------

def run(trace, policy, param=None, true_p=main.TRUE_P,
        arrival_probability=main.ARRIVAL_PROBABILITY, frequencies=main.FREQUENCIES,
        capacity=model.CAPACITY, gamma=model.GAMMA, replan_every=main.REPLAN_EVERY):
    """Simulate `policy` on `trace` and return metrics plus per-request times.

    Mirrors main.simulate. Only "oracle" reads simulator truth (s, decode) when
    choosing; only "qmdp_known", "belief_greedy" and "oracle" are given true p.
    """
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy {policy!r}.")
    learning = policy == "qmdp_learned"
    uses_belief = policy in ("belief_greedy", "qmdp_known", "qmdp_learned")
    planner_p = (0.5, 0.5, 0.5) if learning else tuple(true_p)
    problem = solution = None
    if policy in ("belief_greedy", "qmdp_known", "qmdp_learned", "oracle"):
        problem = model.make_model(planner_p, arrival_probability, frequencies, capacity, gamma)
    if policy in ("qmdp_known", "qmdp_learned", "oracle"):
        solution = model.solve(problem)

    s = ((), (), *model.INITIAL_CACHES)
    b = {s: 1.0}
    view = ((0, 0), tuple(model.INITIAL_CACHES))
    pending = [[], []]
    beta = {x: [1, 1] for x in PROMPTS}
    completion_times, hits = [], 0
    arrivals = accepted = 0
    total_cost = 0.0
    t = 0

    while t < len(trace) or s[0] or s[1]:
        if learning and t and t < len(trace) and t % replan_every == 0:
            p = tuple(beta[x][0] / sum(beta[x]) for x in PROMPTS)
            if any(abs(p[j] - problem["p"][j]) > 1e-12 for j in range(3)):
                problem["p"][:] = p
                solution = model.solve(problem, U=solution["U"])

        request = trace[t] if t < len(trace) else None
        x, decode = request if request else (None, None)
        a, eligible = None, False
        if request:
            if policy == "round_robin":
                a = round_robin(arrivals)
            elif policy == "shortest_queue":
                a = shortest_queue(view)
            elif policy == "cache_affinity":
                a = cache_affinity(view, x, param)
            elif policy == "weighted_score":
                a = weighted_score(view, x, param)
            elif policy == "belief_greedy":
                a = belief_greedy(b, x, problem)
            elif policy in ("qmdp_known", "qmdp_learned"):
                a = qmdp(b, x, problem, solution)
            else:
                a = oracle(s, x, decode, problem, solution)
            if learning:
                eligible = model.guaranteed_fit(b, x, a, capacity)
            arrivals += 1
            hit = view[1][a] == x

        s, reward, observation = model.transition(s, x, decode, a, capacity)
        admitted, counts, caches, completed = observation
        view = (counts, caches)
        if uses_belief:
            b = model.update(b, x, a, observation, problem["p"], capacity)
        if request:
            total_cost += -reward
            if admitted:
                accepted += 1
                completion_times.append(-reward)  # FIFO, 1 unit/step: time = queued work + own work
                hits += hit
                pending[a].append({"prompt": x, "learn": eligible})

        for i, finished_decode in enumerate(completed):
            if finished_decode is not None:
                job = pending[i].pop(0)
                job["decode"] = finished_decode
                if learning and job["learn"]:
                    main.update(beta, job)
        t += 1

    times = np.array(completion_times, dtype=float)
    result = {
        "arrivals": arrivals,
        "accepted": accepted,
        "rejection_rate": (arrivals - accepted) / arrivals if arrivals else 0.0,
        "mean_time": float(times.mean()) if len(times) else float("nan"),
        "p99_time": float(np.percentile(times, 99)) if len(times) else float("nan"),
        "hit_rate": hits / accepted if accepted else float("nan"),
        # Undiscounted version of the proposal's objective: completion time per
        # request, with REJECTION_PENALTY for a rejected request.
        "cost_per_request": total_cost / arrivals if arrivals else 0.0,
    }
    if learning:
        result["estimated_short_probabilities"] = {x: beta[x][0] / sum(beta[x]) for x in PROMPTS}
    return result


# ---------------------------------------------------------------------------
# Experiments.
# ---------------------------------------------------------------------------

def _job(args):
    scenario, policy, param, seed, steps, settings = args
    trace = main.generate_trace(steps, seed, settings["arrival_probability"],
                                main.FREQUENCIES, settings["true_p"])
    result = run(trace, policy, param, settings["true_p"], settings["arrival_probability"])
    row = {"scenario": scenario, "policy": policy, "param": param, "seed": seed,
           "arrival_probability": settings["arrival_probability"],
           "true_p": "/".join(map(str, settings["true_p"]))}
    row.update({k: v for k, v in result.items() if k != "estimated_short_probabilities"})
    return row


def tune(settings, seeds, steps, pool):
    """Pick each tunable rule's parameter by lowest cost per request on tuning seeds."""
    jobs = [("tune", policy, param, seed, steps, settings)
            for policy, grid in TUNABLE.items() for param in grid for seed in seeds]
    rows = pool.map(_job, jobs)
    best = {}
    for policy, grid in TUNABLE.items():
        def cost(param):
            return np.mean([r["cost_per_request"] for r in rows
                            if r["policy"] == policy and r["param"] == param])
        best[policy] = min(grid, key=cost)
    return best


def scenarios(quick):
    rates = (0.25, 0.45) if quick else (0.15, 0.25, 0.35, 0.45, 0.55)
    out = [(f"rate_{r}", {"arrival_probability": r, "true_p": main.TRUE_P}) for r in rates]
    # Different response-length mix per prompt type: tests whether per-type learning matters.
    out.append(("heterogeneous_p", {"arrival_probability": main.ARRIVAL_PROBABILITY,
                                    "true_p": (0.9, 0.5, 0.2)}))
    return out


def summarize(rows):
    """Mean and standard error across seeds, per scenario and policy."""
    summary = []
    keys = sorted({(r["scenario"], r["policy"]) for r in rows},
                  key=lambda k: (k[0], POLICIES.index(k[1])))
    for scenario, policy in keys:
        group = [r for r in rows if r["scenario"] == scenario and r["policy"] == policy]
        entry = {"scenario": scenario, "policy": policy, "param": group[0]["param"],
                 "arrival_probability": group[0]["arrival_probability"], "seeds": len(group)}
        for metric in ("mean_time", "p99_time", "rejection_rate", "hit_rate", "cost_per_request"):
            values = np.array([r[metric] for r in group], dtype=float)
            entry[metric] = float(values.mean())
            entry[metric + "_se"] = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
        summary.append(entry)
    return summary


def write_summary_md(summary, best, path, steps, seeds):
    lines = ["# Policy evaluation", "",
             f"{len(seeds)} independent seeds x {steps} steps per run; every policy sees the same traces.",
             f"Tuned parameters (on separate seeds): {best}.",
             "Values are mean ± standard error across seeds (each seed is one independent run).", ""]
    for scenario in dict.fromkeys(e["scenario"] for e in summary):
        lines += [f"## {scenario}", "",
                  "| policy | cost/request | mean time | p99 time | rejection rate | hit rate |",
                  "|---|---:|---:|---:|---:|---:|"]
        for e in summary:
            if e["scenario"] != scenario:
                continue
            lines.append(
                f"| {e['policy']} | {e['cost_per_request']:.3f} ± {e['cost_per_request_se']:.3f}"
                f" | {e['mean_time']:.3f} ± {e['mean_time_se']:.3f}"
                f" | {e['p99_time']:.2f} ± {e['p99_time_se']:.2f}"
                f" | {e['rejection_rate']:.4f} ± {e['rejection_rate_se']:.4f}"
                f" | {e['hit_rate']:.3f} |")
        lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))


COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")


def plot(summary, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rate_rows = [e for e in summary if e["scenario"].startswith("rate_")]
    metrics = (("cost_per_request", "Cost per request (time steps, rejection = 30)"),
               ("mean_time", "Mean completion time (time steps)"),
               ("p99_time", "p99 completion time (time steps)"),
               ("rejection_rate", "Rejection rate"))
    for metric, label in metrics:
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for i, policy in enumerate(POLICIES):
            pts = sorted((e["arrival_probability"], e[metric], e[metric + "_se"])
                         for e in rate_rows if e["policy"] == policy)
            if not pts:
                continue
            xs, ys, se = zip(*pts)
            ax.errorbar(xs, ys, yerr=se, color=COLORS[i], marker=MARKERS[i], markersize=6,
                        linewidth=2, capsize=3, label=policy)
        ax.set_xlabel("Arrival probability per time step (λ)")
        ax.set_ylabel(label)
        ax.grid(True, color="#e6e5e1", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{metric}_vs_rate.png"), dpi=200)
        plt.close(fig)


def main_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="few seeds, short traces")
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--out", default="results")
    args = parser.parse_args(argv)
    seeds = list(range(args.seeds or (3 if args.quick else 10)))
    steps = args.steps or (1500 if args.quick else 5000)
    tuning_seeds = [1000 + i for i in range(2 if args.quick else 5)]  # never used for evaluation
    os.makedirs(args.out, exist_ok=True)

    with Pool() as pool:
        default = {"arrival_probability": main.ARRIVAL_PROBABILITY, "true_p": main.TRUE_P}
        best = tune(default, tuning_seeds, steps, pool)
        print(f"tuned parameters: {best}", flush=True)
        jobs = []
        for scenario, settings in scenarios(args.quick):
            for policy in POLICIES:
                for seed in seeds:
                    jobs.append((scenario, policy, best.get(policy), seed, steps, settings))
        # Slowest (learned QMDP replans often) first, so cores stay busy.
        jobs.sort(key=lambda j: j[1] != "qmdp_learned")
        rows = pool.map(_job, jobs, chunksize=1)

    with open(os.path.join(args.out, "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    write_summary_md(summary, best, os.path.join(args.out, "summary.md"), steps, seeds)
    plot(summary, args.out)
    print(open(os.path.join(args.out, "summary.md")).read())


if __name__ == "__main__":
    sys.exit(main_cli())
