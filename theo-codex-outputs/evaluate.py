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

# Model constants the sensitivity study varies. model.py reads them as module
# globals at call time, so set_constants() changes them without editing model.py.
DEFAULT_CONSTANTS = {name: getattr(model, name) for name in
                     ("HIT_WORK", "MISS_WORK", "SHORT_LEN", "LONG_LEN", "REJECTION_PENALTY")}


def set_constants(**overrides):
    """Set model constants (defaults for any not given). Call before every run:
    worker processes are reused, so a previous run's values must not leak."""
    unknown = set(overrides) - set(DEFAULT_CONSTANTS)
    if unknown:
        raise ValueError(f"Unknown constants: {sorted(unknown)}")
    for name, value in {**DEFAULT_CONSTANTS, **overrides}.items():
        setattr(model, name, value)
    main.SHORT_LEN, main.LONG_LEN = model.SHORT_LEN, model.LONG_LEN  # main copies these at import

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
    "cache_affinity": [1, 2, 3, 4, 5, 6, 8, 10],  # spill threshold on the cached server's queue count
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
    k = 0 if decode == model.SHORT_LEN else 1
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
    set_constants(**settings.get("constants", {}))
    capacity = settings.get("capacity", model.CAPACITY)
    trace = main.generate_trace(steps, seed, settings["arrival_probability"],
                                main.FREQUENCIES, settings["true_p"])
    result = run(trace, policy, param, settings["true_p"], settings["arrival_probability"],
                 capacity=capacity)
    row = {"scenario": scenario, "policy": policy, "param": param, "seed": seed,
           "arrival_probability": settings["arrival_probability"],
           "true_p": "/".join(map(str, settings["true_p"])), "capacity": capacity}
    row.update({name.lower(): getattr(model, name) for name in DEFAULT_CONSTANTS})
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


def write_main_latex(summary, path):
    """LaTeX rows for the report's main table: cost per request by load."""
    rates = sorted({e["arrival_probability"] for e in summary if e["scenario"].startswith("rate_")})
    cols = [("rate_" + str(r), f"$\\lambda={r}$") for r in rates] + [("heterogeneous_p", "het.\\ $p$")]
    cell = {(e["scenario"], e["policy"]): e for e in summary}
    lines = ["\\begin{tabular}{l" + "r" * len(cols) + "}", "\\toprule",
             "Policy & " + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule"]
    for policy in POLICIES:
        row = [f"{cell[(c, policy)]['cost_per_request']:.2f} $\\pm$ {cell[(c, policy)]['cost_per_request_se']:.2f}"
               for c, _ in cols]
        lines.append(policy.replace("_", "\\_") + " & " + " & ".join(row) + " \\\\")
    closed = []
    for c, _ in cols:
        rule = min(cell[(c, p)]["cost_per_request"] for p in OBSERVABLE_BASELINES)
        q, o = cell[(c, "qmdp_learned")]["cost_per_request"], cell[(c, "oracle")]["cost_per_request"]
        closed.append(f"{100 * (rule - q) / (rule - o):.0f}\\%")
    lines += ["\\midrule", "Gap closed & " + " & ".join(closed) + " \\\\", "\\bottomrule", "\\end{tabular}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Sensitivity study: vary one model parameter at a time around the default.
# ---------------------------------------------------------------------------

SENSITIVITY_RATE = 0.35  # moderately loaded: where the policies differ most clearly
SENSITIVITY_POLICIES = ("cache_affinity", "weighted_score", "belief_greedy",
                        "qmdp_known", "qmdp_learned", "oracle")
SENSITIVITY = {
    # parameter: (label, values, how to apply one value to the settings)
    "miss_work": ("Prefill work on a cache miss (hit = 1)", (2, 3, 5, 7),
                  lambda v: {"constants": {"MISS_WORK": v}}),
    "long_len": ("Long response length (short = 1)", (3, 5, 7),
                 lambda v: {"constants": {"LONG_LEN": v}}),
    "capacity": ("Per-server work cap", (6, 8, 10, 14, 20),
                 lambda v: {"capacity": v}),
    "rejection_penalty": ("Rejection penalty", (10, 30, 100),
                          lambda v: {"constants": {"REJECTION_PENALTY": v}}),
}


def sensitivity_settings(quick):
    out = []
    for parameter, (_, values, apply) in SENSITIVITY.items():
        if quick:
            values = (values[0], values[-1])
        for value in values:
            settings = {"arrival_probability": SENSITIVITY_RATE, "true_p": main.TRUE_P}
            settings.update(apply(value))
            out.append((parameter, value, settings))
    return out


def gap_table(rows):
    """Per (parameter, value): each policy's cost above the oracle, paired by seed
    (same trace), as a percentage of the oracle's cost, with standard error; plus
    the fraction of the best-rule-to-oracle gap that learned QMDP closes."""
    table = []
    for key in dict.fromkeys((r["parameter"], r["value"]) for r in rows):
        group = [r for r in rows if (r["parameter"], r["value"]) == key]
        by = {(r["policy"], r["seed"]): r["cost_per_request"] for r in group}
        seeds = sorted({r["seed"] for r in group})
        oracle_cost = np.array([by[("oracle", s)] for s in seeds])
        entry = {"parameter": key[0], "value": key[1], "oracle_cost": float(oracle_cost.mean())}
        best_rule = np.minimum([by[("cache_affinity", s)] for s in seeds],
                               [by[("weighted_score", s)] for s in seeds])
        series = {"best_rule": best_rule}
        for policy in ("belief_greedy", "qmdp_known", "qmdp_learned"):
            series[policy] = np.array([by[(policy, s)] for s in seeds])
        for name, cost in series.items():
            gap = 100 * (cost - oracle_cost) / oracle_cost
            entry[name + "_gap_pct"] = float(gap.mean())
            entry[name + "_gap_pct_se"] = float(gap.std(ddof=1) / np.sqrt(len(gap))) if len(gap) > 1 else 0.0
        closed = (best_rule.mean() - series["qmdp_learned"].mean()) / (best_rule.mean() - oracle_cost.mean())
        entry["gap_closed"] = float(closed)
        entry["qmdp_learned_rejection"] = float(np.mean([r["rejection_rate"] for r in group
                                                         if r["policy"] == "qmdp_learned"]))
        entry["oracle_rejection"] = float(np.mean([r["rejection_rate"] for r in group
                                                   if r["policy"] == "oracle"]))
        table.append(entry)
    return table


def write_sensitivity_md(table, tuned, path, steps, seeds):
    lines = ["# Sensitivity analysis", "",
             f"Arrival probability {SENSITIVITY_RATE}, p = {main.TRUE_P}; one parameter varied at a time,",
             "others at their defaults (miss work 3, long length 5, cap 10, rejection penalty 30).",
             f"{len(seeds)} seeds x {steps} steps. Rules re-tuned for every setting: {tuned}.",
             "Gap = % cost per request above the fully observable optimum, paired by seed (mean ± SE).",
             "Gap closed = share of the best rule's gap to the optimum that learned QMDP removes.", "",
             "| parameter | value | oracle cost | best rule gap | belief-greedy gap | QMDP known gap"
             " | QMDP learned gap | gap closed | QMDP rejection | oracle rejection |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for e in table:
        cells = [f"{e[n + '_gap_pct']:.1f}% ± {e[n + '_gap_pct_se']:.1f}"
                 for n in ("best_rule", "belief_greedy", "qmdp_known", "qmdp_learned")]
        lines.append(f"| {e['parameter']} | {e['value']} | {e['oracle_cost']:.2f} | " + " | ".join(cells)
                     + f" | {100 * e['gap_closed']:.0f}% | {e['qmdp_learned_rejection']:.3f}"
                     f" | {e['oracle_rejection']:.3f} |")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Figures. One color and marker per policy, in POLICIES order, in every figure.
# ---------------------------------------------------------------------------

COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
GRID = "#e6e5e1"
RULE_COLOR, RULE_MARKER = "#52514e", "D"  # "best tuned rule" is a composite, drawn in neutral ink


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _rate_series(summary, policy, metric):
    pts = sorted((e["arrival_probability"], e[metric], e[metric + "_se"])
                 for e in summary if e["scenario"].startswith("rate_") and e["policy"] == policy)
    return zip(*pts) if pts else None


def plot(summary, out_dir):
    plt = _pyplot()
    metrics = (("cost_per_request", "Cost per request (time steps; rejection = 30)"),
               ("mean_time", "Mean completion time, accepted (time steps)"),
               ("p99_time", "p99 completion time, accepted (time steps)"),
               ("rejection_rate", "Rejection rate"))
    for metric, label in metrics:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        for i, policy in enumerate(POLICIES):
            series = _rate_series(summary, policy, metric)
            if series:
                xs, ys, se = series
                ax.errorbar(xs, ys, yerr=se, color=COLORS[i], marker=MARKERS[i], markersize=5,
                            linewidth=1.8, capsize=2, label=policy)
        _style(ax, "Arrival probability per time step (λ)", label)
        ax.legend(frameon=False, fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{metric}_vs_rate.png"), dpi=200)
        plt.close(fig)

    # p99 beside rejection rate: two panels, one y-axis each (never a dual axis).
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
    for ax, (metric, label) in zip(axes, (("p99_time", "p99 completion time (time steps)"),
                                          ("rejection_rate", "Rejection rate"))):
        for i, policy in enumerate(POLICIES):
            series = _rate_series(summary, policy, metric)
            if series:
                xs, ys, se = series
                ax.errorbar(xs, ys, yerr=se, color=COLORS[i], marker=MARKERS[i], markersize=5,
                            linewidth=1.8, capsize=2, label=policy)
        _style(ax, "Arrival probability per time step (λ)", label)
    axes[0].axhline(model.CAPACITY, color="#52514e", linewidth=1, linestyle=":")
    axes[0].annotate("work cap = 10", (0.16, model.CAPACITY), xytext=(0, -12),
                     textcoords="offset points", fontsize=7, color="#52514e")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(os.path.join(out_dir, "p99_and_rejection_vs_rate.png"), dpi=200)
    plt.close(fig)

    # Headline: % above the fully observable optimum vs. load.
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    oracle = {e["arrival_probability"]: e["cost_per_request"] for e in summary
              if e["scenario"].startswith("rate_") and e["policy"] == "oracle"}
    for i, policy in enumerate(POLICIES[:-1]):
        series = _rate_series(summary, policy, "cost_per_request")
        if series:
            xs, ys, _ = series
            gaps = [100 * (y - oracle[x]) / oracle[x] for x, y in zip(xs, ys)]
            ax.plot(xs, gaps, color=COLORS[i], marker=MARKERS[i], markersize=5, linewidth=1.8, label=policy)
    _style(ax, "Arrival probability per time step (λ)", "Cost above fully observable optimum (%)")
    ax.axhline(0, color="#52514e", linewidth=1)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "gap_to_optimum_vs_rate.png"), dpi=200)
    plt.close(fig)


def plot_sensitivity(table, out_dir):
    plt = _pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.2))
    lines = (("best_rule", "best tuned rule", RULE_COLOR, RULE_MARKER),
             ("belief_greedy", "belief_greedy", COLORS[4], MARKERS[4]),
             ("qmdp_learned", "qmdp_learned", COLORS[6], MARKERS[6]))
    for ax, (parameter, (label, _, _)) in zip(axes.flat, SENSITIVITY.items()):
        rows = sorted((e for e in table if e["parameter"] == parameter), key=lambda e: e["value"])
        xs = [e["value"] for e in rows]
        for name, legend, color, marker in lines:
            ax.errorbar(xs, [e[name + "_gap_pct"] for e in rows], yerr=[e[name + "_gap_pct_se"] for e in rows],
                        color=color, marker=marker, markersize=5, linewidth=1.8, capsize=2, label=legend)
        ax.axhline(0, color="#52514e", linewidth=1)
        _style(ax, label, "Cost above optimum (%)")
        if parameter == "rejection_penalty":
            ax.set_xscale("log")
            ax.set_xticks(xs, [str(x) for x in xs])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(out_dir, "sensitivity_gap.png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Command line.
# ---------------------------------------------------------------------------

def _read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v) if any(c in v for c in ".en") and k not in ("scenario", "policy", "parameter", "true_p") else int(v)
            except (ValueError, TypeError):
                pass
    return rows


def _write_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_main_study(pool, seeds, steps, tuning_seeds, quick, out):
    default = {"arrival_probability": main.ARRIVAL_PROBABILITY, "true_p": main.TRUE_P}
    best = tune(default, tuning_seeds, steps, pool)
    print(f"tuned parameters: {best}", flush=True)
    jobs = [(scenario, policy, best.get(policy), seed, steps, settings)
            for scenario, settings in scenarios(quick) for policy in POLICIES for seed in seeds]
    jobs.sort(key=lambda j: j[1] != "qmdp_learned")  # slowest first keeps cores busy
    rows = pool.map(_job, jobs, chunksize=1)
    _write_csv(rows, os.path.join(out, "results.csv"))
    summary = summarize(rows)
    write_summary_md(summary, best, os.path.join(out, "summary.md"), steps, seeds)
    write_main_latex(summary, os.path.join(out, "table_main.tex"))
    plot(summary, out)


def run_sensitivity(pool, seeds, steps, tuning_seeds, quick, out):
    settings_list = sensitivity_settings(quick)
    tuned, jobs = {}, []
    for parameter, value, settings in settings_list:
        tuned[(parameter, value)] = tune(settings, tuning_seeds, steps, pool)
        for policy in SENSITIVITY_POLICIES:
            for seed in seeds:
                jobs.append(((parameter, value), policy, tuned[(parameter, value)].get(policy),
                             seed, steps, settings))
    print(f"tuned parameters: {tuned}", flush=True)
    jobs.sort(key=lambda j: j[1] != "qmdp_learned")
    rows = pool.map(_job, jobs, chunksize=1)
    for r in rows:
        r["parameter"], r["value"] = r.pop("scenario")
    _write_csv(rows, os.path.join(out, "sensitivity.csv"))
    table = gap_table(rows)
    write_sensitivity_md(table, {f"{p}={v}": t for (p, v), t in tuned.items()},
                         os.path.join(out, "sensitivity.md"), steps, seeds)
    plot_sensitivity(table, out)


def main_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="few seeds, short traces")
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--out", default="results")
    parser.add_argument("--only", choices=("main", "sensitivity"), default=None,
                        help="run just one of the two studies")
    parser.add_argument("--plots-only", action="store_true",
                        help="redraw figures from existing CSVs without rerunning")
    args = parser.parse_args(argv)
    seeds = list(range(args.seeds or (3 if args.quick else 10)))
    steps = args.steps or (1500 if args.quick else 5000)
    tuning_seeds = [1000 + i for i in range(2 if args.quick else 5)]  # never used for evaluation
    os.makedirs(args.out, exist_ok=True)

    if args.plots_only:
        summary = summarize(_read_csv(os.path.join(args.out, "results.csv")))
        write_main_latex(summary, os.path.join(args.out, "table_main.tex"))
        plot(summary, args.out)
        sens = os.path.join(args.out, "sensitivity.csv")
        if os.path.exists(sens):
            plot_sensitivity(gap_table(_read_csv(sens)), args.out)
        return 0

    with Pool() as pool:
        if args.only in (None, "main"):
            run_main_study(pool, seeds, steps, tuning_seeds, args.quick, args.out)
            print(open(os.path.join(args.out, "summary.md")).read(), flush=True)
        if args.only in (None, "sensitivity"):
            run_sensitivity(pool, seeds, steps, tuning_seeds, args.quick, args.out)
            print(open(os.path.join(args.out, "sensitivity.md")).read(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main_cli())
