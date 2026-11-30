# Evaluation (Josue's part)

`evaluate.py` runs the comparison the proposal promises: how far fixed routing rules
are from the fully observable optimum, and how much of that gap the POMDP router closes.
It imports `model.py` and `main.py` and does not change them.

```sh
python3 -m pip install -r requirements.txt
python3 evaluate.py --quick        # smoke run, under a minute
python3 evaluate.py                # both studies: about 40 min on 4 cores
python3 evaluate.py --only main    # load sweep only (~9 min)
python3 evaluate.py --only sensitivity
python3 evaluate.py --plots-only   # redraw figures/tables from the CSVs
python3 -m unittest discover -s tests -v
```

Outputs go to `results/`:

| File | What |
|---|---|
| `results.csv`, `summary.md` | load sweep + heterogeneous p: one row per scenario x policy x seed; mean ± SE |
| `table_main.tex` | the report's main table (cost per request, gap closed) |
| `sensitivity.csv`, `sensitivity.md` | one-at-a-time sensitivity, gaps to the oracle paired by seed |
| `cost_per_request_vs_rate.png`, `gap_to_optimum_vs_rate.png` | headline figures |
| `p99_and_rejection_vs_rate.png` | p99 beside rejection rate (p99 saturates at the cap) |
| `mean_time_vs_rate.png`, `p99_time_vs_rate.png`, `rejection_rate_vs_rate.png` | single metrics |
| `sensitivity_gap.png` | gap to the oracle vs. each varied parameter |

## Policies

| Policy | Sees | Why it is here |
|---|---|---|
| `round_robin` | nothing | load-only floor |
| `shortest_queue` | queue counts | classic load balancer |
| `cache_affinity` | counts, caches | OpenAI-style prefix affinity with spill threshold (tuned) |
| `weighted_score` | counts, caches | Dynamo-style `w * queue + miss cost` (w tuned) |
| `belief_greedy` | belief, true p | same belief as QMDP but no lookahead: isolates the value of planning |
| `qmdp_known` | belief, true p | QMDP without learning: isolates the cost of learning p |
| `qmdp_learned` | belief, learned p | Theo's router (identical run to `main.simulate`, checked by a test) |
| `oracle` | true queued work and this request's length | fully observable MDP optimum, the proposal's upper bound (Ch. 7, value iteration) |

The oracle uses the aggregate state (work0, work1, cache0, cache1), which is exact
under full observability: service is one unit per step whatever the job mix, and the
reward depends only on total queued work.

## Method

- Every policy runs on the same traces (`main.generate_trace`), fresh queues per run.
- `cache_affinity` and `weighted_score` are tuned by grid search on seeds 1000+,
  which are never used for evaluation.
- Scenarios: arrival probability λ ∈ {0.15, 0.25, 0.35, 0.45, 0.55} with p = 0.7 for
  all types, and a heterogeneous case p = (0.9, 0.5, 0.2) at λ = 0.25.
- Metrics: cost per request (completion time, 30 for a rejection: the proposal's
  reward, undiscounted), mean and p99 completion time of accepted requests,
  rejection rate, cache-hit rate. Uncertainty is the standard error across seeds,
  not across requests (requests within a run are not independent).

## Sensitivity study

At λ = 0.35, one parameter at a time, the others at defaults: miss prefill work
{2, 3, 5, 7} (cache-hit benefit), long response length {3, 5, 7} (length spread), per-server
cap {6, 8, 10, 14, 20}, rejection penalty {10, 30, 100}. The two rules are re-tuned for
every setting. Constants are overridden with `set_constants()`, which sets `model.py`'s
module globals at run time (and resets them before every run), so `model.py` stays unchanged.
Server count is not varied: `model.py` is written for exactly two servers.

## Caveats to state in the report

- The oracle maximizes *discounted* reward (γ = 0.95), so on a finite run it is an
  upper bound in expectation, not per seed or on every metric. The test
  `OracleIsUpperBound` checks it is not beaten on cost per request averaged over seeds.
- p99 is capped by CAPACITY = 10 for accepted requests (README Finding E), so read it
  together with the rejection rate.
- λ and prompt frequencies are known to every planner; only p is learned.

## Not done

- More than two servers (needs a generalized model; rollout / POMCP, Ch. 9 and 22).
- Discount-factor sensitivity.
