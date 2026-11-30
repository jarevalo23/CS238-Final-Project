# Evaluation (Josue's part)

`evaluate.py` runs the comparison the proposal promises: how far fixed routing rules
are from the fully observable optimum, and how much of that gap the POMDP router closes.
It imports `model.py` and `main.py` and does not change them.

```sh
python3 -m pip install -r requirements.txt
python3 evaluate.py --quick        # smoke run, under a minute
python3 evaluate.py                # full study: 10 seeds x 5000 steps, 6 scenarios
python3 -m unittest discover -s tests -v
```

Outputs go to `results/`: `results.csv` (one row per scenario x policy x seed),
`summary.md` (mean ± standard error across seeds) and four figures vs. arrival rate.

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

## Caveats to state in the report

- The oracle maximizes *discounted* reward (γ = 0.95), so on a finite run it is an
  upper bound in expectation, not per seed or on every metric. The test
  `OracleIsUpperBound` checks it is not beaten on cost per request averaged over seeds.
- p99 is capped by CAPACITY = 10 for accepted requests (README Finding E), so read it
  together with the rejection rate.
- λ and prompt frequencies are known to every planner; only p is learned.

## Not done yet

- Rollout / forward search for larger server counts (Ch. 9), from the original plan.
- Capacity and discount sensitivity.
