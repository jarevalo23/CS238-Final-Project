# Cache-aware LLM routing: working Python version

**Context checkpoint: November 30, 2026.** This README is both usage documentation
and a detailed handoff record. Sections 1--11 describe the current implementation;
sections 12 onward preserve the proposal, conversation decisions, mathematical
details, writing context, historical experiments, and remaining work. Read the
actual files before editing: the conversation includes older implementations and
draft paragraphs that are no longer the current source of truth.

This is a small, end-to-end simulation of **one learned QMDP router**. The two
implementation files are `main.py` and `model.py`. There is no framework, server,
GPU dependency, or real LLM call. NumPy is the only external dependency.

The implementation follows the problem we developed from the proposal, including
probabilistic arrivals, hidden decode lengths, Beta learning, discrete filtering,
and QMDP. We are still leaving alternative policies and formal policy evaluation
out of the active code, as requested earlier. Correctness tests are separate from
policy evaluation: they check that the implementation follows its rules, not
whether QMDP is better than another routing method.

## 1. Run it

From the CS 238 workspace root:

```sh
python3 -m pip install -r final_project/requirements.txt
python3 final_project/main.py
```

Or, from the project directory:

```sh
cd final_project
python3 main.py
```

Python 3.10 or later is required. The application intentionally uses the simple
`import model`: run it with one of the commands above, rather than as
`python3 -m final_project.main`.

Run the correctness checks from the workspace root:

```sh
python3 -m unittest discover -s final_project/tests -v
```

No files are downloaded and no external API is called during a simulation.
The default run generates 10,000 time steps and considers replanning every 10
steps. It may take longer than a small smoke run because it solves many small
MDPs. For a quick run, change `STEPS` in `main.py` to 500.

### Files

| File | Responsibility |
|---|---|
| `main.py` | Generate traffic, run the router, update Beta counts, print diagnostics |
| `model.py` | Queue/cache dynamics, discrete state filter, MDP tables, value iteration, QMDP scoring |
| `tests/test_project.py` | Independent correctness checks; not needed to run the simulation |
| `requirements.txt` | NumPy dependency |

The LaTeX files in this folder belong to the earlier status update; they are not
inputs to the Python program. Earlier comparison code in `../tmp/` is historical
and is not used or imported by this version. **Two implementation files are
sufficient here**; splitting each algorithm into its own module would add
navigation without making this particular model easier to understand.

## 2. Background and question

Two replicas serve the same LLM. Each replica has its own first-in, first-out
(FIFO) queue and a cached prompt prefix. A request with a matching prefix has
less input-processing work. However, always choosing a cache hit can concentrate
traffic on one replica and increase waiting time.

The question is: **which server should receive this request, considering both
its completion time and the effect on future queues and cache contents?**

A prompt type represents a shared prefix, not an identical full user message.
Types A, B, and C have different arrival frequencies. The code models a cache hit
as exact type equality; it does not perform text matching or measure prefix length.

This is a POMDP because the router cannot directly observe each request's decode
length or the servers' exact remaining work. The router knows the current prompt
type and receives observations that help narrow down the hidden workload.

## 3. Settings and what they mean

Runtime/traffic settings are near the top of `main.py`. Shared work constants are
near the top of `model.py`; `main.py` imports their values rather than inventing
another set of work costs.

| Setting | Default | Meaning |
|---|---:|---|
| `SEED` | 42 | Seed used to generate reproducible traffic |
| `STEPS` | 10,000 | Number of time steps during which arrivals can occur |
| `REPLAN_EVERY` | 10 | Check for changed parameter estimates every 10 steps |
| `FREQUENCIES` | (0.6, 0.3, 0.1) | Probability of A/B/C **given that an arrival occurs** |
| `TRUE_P` | (0.7, 0.7, 0.7) | Simulator's actual short-response probabilities for A/B/C |
| `ARRIVAL_PROBABILITY` | 0.25 | Probability of one arrival in a step |
| `SHORT_LEN`, `LONG_LEN` | 1, 5 | Short and long decode work |
| `HIT_WORK`, `MISS_WORK` | 1, 3 | Prefill work for a matching/nonmatching cache |
| `CAPACITY` | 10 | Maximum admitted total work per server |
| `GAMMA` | 0.95 | Discount factor per physical time step |
| `REJECTION_PENALTY` | 30 | Cost assigned to rejecting an arrival |
| `INITIAL_CACHES` | (A, A) | Known initial cache types; queues start empty |

Change constants before starting a fresh run. This is a two-server, three-type
implementation: adding a third server or fourth prompt type requires changing
state/index/table logic, not just editing one tuple. Positive integer work costs,
a positive work cap, probabilities, and the discount are checked when building
the planning model. Keep the initial cache tuple to exactly two valid prompt types.

### Two different kinds of probability

`FREQUENCIES` must sum to one: an arrival is A, B, or C.

The three entries of `TRUE_P` do **not** sum to one. For example, `TRUE_P[0] = 0.7`
means an A request has a 70% chance of short decode and a 30% chance of long
decode. B and C have their own short/long distributions.

The router does not receive `TRUE_P`. It starts with three Beta(1,1) distributions,
one per type, so its initial short-response estimates are all 0.5. Simulator truth
is used to generate the trace; the router only gets the observations described
below. Giving the trace to the simulation does not give the routing calculation
access to all its hidden values or future entries.

## 4. Exact rules for one time step

At time `t`, before service occurs:

1. Either no request arrives or one request arrives. A trace entry is `None` or
   `(prompt_type, decode_work)`.
2. If a request arrives, the router sees its prompt type and selects server 0 or 1.
   The selected action has no delivery randomness.
3. The simulator computes prefill cost from the selected server's current cache.
4. The request is accepted if existing work + prefill + decode is **at most** the
   work cap. Otherwise it is rejected with reward -30. There is no automatic retry
   on the other server.
5. An accepted request joins the selected FIFO queue and immediately changes that
   server's cache to the incoming type. A rejection changes neither cache nor queue.
6. Each busy server processes **one unit**, simultaneously, during `[t, t+1]`.
7. At `t+1`, the router observes the resulting counts, caches, admission outcome,
   and any completed response lengths, then updates its workload belief.
8. Eligible completions update the relevant Beta counts. Those parameter updates
   become inputs to a new planning/filter model at the next replanning boundary.

A request currently in service is included in its server's queue count. Service
continues on steps with no arrivals and on steps with a rejection. Only the head
job is served; if it finishes, the next job does not also receive work that step.
There is no preemption, batching, migration, or work stealing.

An idle cache-hit short request takes 1 + 1 = 2 steps. A cache-miss long request
has 3 + 5 = 8 units of its own work. If it waits behind two units, its latency is
10. Because admission is checked before service, a request can be rejected even
if serving one unit first would have made enough room.

After the arrival sequence ends, the simulator runs no-arrival steps until every
accepted request finishes. This ensures eligible pending requests contribute
their completion observations and learning updates.

### Cache simplification

Immediate cache replacement at admission follows the proposal's abstract rule.
We are **not** claiming a real server can reuse an unfinished request's computed
KV cache immediately. Prefill cost is fixed when a job is admitted; later cache
changes do not change its remaining work. Each replica holds one abstract prefix
label, not a memory-sized collection of cached prefixes.

## 5. Information the router can and cannot use

| Available | Hidden until revealed or inferred |
|---|---|
| Current incoming prompt type | Current incoming decode length |
| Queue counts, including jobs in service | Exact remaining work per request/server |
| Each server's cached type | Future request arrivals and types |
| Whether its routing action was accepted | The true short-response probabilities |
| Which server completed a request and its original decode length | Unfinished requests' decode lengths, except when observations determine them |
| Its own routing and prompt history | The simulator's full state |

The model assumes exact observations and deterministic processing speeds. FIFO
order lets the router associate a completion with the prompt type it previously
sent. Completion may reveal length; non-completion can also reveal length. For
example, if a lone cache-hit request is still unfinished after two service steps,
it must be long. The workload filter uses that evidence immediately, while Beta
updates deliberately wait for completion.

`transition` returns a numeric reward, but `simulate` discards it before updating
the router. Revealing `-(queued work + own work)` immediately would leak hidden
work. The filter uses admission/rejection and completion observations, not reward.

The cap is checked using simulator truth even though the router cannot see it.
This models an admission mechanism outside the router. It is a simplifying rule,
not a claim that production routers can check unknown future decode work.

## 6. Data representations

### Actual queue state and belief

```python
s = (queue0, queue1, cache0, cache1)
# A queued request is (remaining_total_work, original_decode_length).
# Example: (((4, 5), (2, 1)), (), "A", "B")
```

The original decode tag stays with a request so the simulator can reveal it at
completion even after some decoding work has been done. Separate prefill and
decode progress fields are unnecessary because both consume the same service
rate and we do not model time-to-first-token.

The belief `b` is one dictionary mapping possible queue states to probabilities.
For example, `{s1: 0.7, s2: 0.3}` is one belief with two possible states. All
probabilities sum to one. Immutable tuples make states usable as dictionary keys.
The actual state is held separately from the belief.

The incoming type `x` is passed separately, rather than stored as a fifth tuple
entry. Its decode length is also passed separately to simulator transitions and
averaged over in routing calculations. Omitting `x` from the four-entry tuple
therefore does not omit it from the decision.

`pending` stores prompt types and learning eligibility in known FIFO order. It
does not store hidden work. This small metadata queue identifies which prompt's
Beta counts to update when a server reports a completion.

### Smaller planning state

For the fully observable reference MDP, the planner only needs
`(work0, work1, cache0, cache1)`. There are `(CAPACITY + 1)^2 * 3^2 = 1089` such
combinations at capacity 10. Some entries are unreachable at the chosen phase of
a time step; keeping the small rectangular table makes indexing simpler.

Individual job boundaries affect observations, but they do not affect total-work
service, admission, cache changes, or the reward. That is why the filter needs
detailed queues while this reference MDP can use aggregate work.

`U` is measured before sampling the next arrival event. `Gamma` has shape
`(1089, 3, 2, 2)`: aggregate state, incoming prompt, short/long decode, server
choice. A fully observable comparison would see both prompt and current decode
before selecting an action. Our QMDP router averages over the unseen decode.

## 7. Methods and textbook connection

Source: Kochenderfer, Wheeler, and Wray, *Algorithms for Decision Making* (2022).
The code contains short attribution comments at the adapted methods. The Python
is adapted for this project's dynamics; it is not a verbatim Julia translation.

| Function | Method / purpose |
|---|---|
| `main.generate_trace` | Project-specific independent arrival and response sampling |
| `main.update` | Beta-Bernoulli count update, section 4.2.1 |
| `main.simulate` | Project-specific orchestration of learning, filtering, and routing |
| `model.transition` | Project-specific queue/cache dynamics and observations |
| `model.update` | Discrete state filter, Algorithm 19.2 / Eq. 19.7 |
| `model.validate_probabilities` | Input validation, not a textbook algorithm |
| `model.state_index` | Bookkeeping: flatten a workload/cache combination into an array index |
| `model.make_model` | Construct the reference MDP's deterministic event tables |
| `model.lookahead` | Immediate reward plus discounted continuation, section 7.3 |
| `model.backup` | Bellman backup, Algorithm 7.7 |
| `model.solve` | Value iteration, Algorithm 7.8 |
| `model.aggregate_index` | Convert a detailed queue state to its reference MDP index |
| `model.scores` | QMDP belief-weighted action values, Algorithm 21.2 / Eq. 21.1 |
| `model.guaranteed_fit` | Project-specific selection of uncensored learning samples |

### Discrete filtering: predict, match, normalize

For each state currently considered possible, `model.update` tries short and long
incoming decode lengths, weighted by the current estimates. Each possibility goes
through `transition`. If its predicted observation does not match the real one,
its weight is discarded. Identical successor states have their weights added.
Finally, weights are divided by their total.

This implements `b'(s') proportional to O(o|a,s') * sum_s T(s'|s,a)b(s)`.
Here observations are deterministic given the transition outcome, so the
observation likelihood is 1 for a match and 0 otherwise. Combining T and O by
enumerating outcomes also handles completion events that depend on the old queue.

For fixed known response probabilities, this sparse filtering is exact up to
floating-point arithmetic. It does not sample particles or prune small nonzero
weights. If no possible outcome explains the observation, it raises an error
rather than silently replacing the belief with a uniform distribution.

### Value iteration and action values

Accepted-arrival reward is `-(selected queued work + prefill + decode)`; rejection
reward is `-REJECTION_PENALTY`. No-arrival steps have reward zero. This optimizes
expected discounted total cost, not cache-hit rate or p99 directly.

`solve` initially uses `U=0`. `lookahead` computes `reward + gamma * U[next_state]`.
`backup` first takes the best action for each fully observed arrival event, then
averages over prompt/decode probabilities and the no-arrival event. The maximum
is inside this average because the fully observable reference knows that event
before acting. Discounting happens every physical time step, not only arrivals.

Backups continue until the largest value change is below `1e-8`. The returned
Bellman residual is checked separately using the final U. It measures numerical
convergence for the current reference model, not whether the traffic model is
accurate or whether QMDP is optimal for the POMDP.

### QMDP: use the belief to choose a server

`Gamma` contains fully observable action values. For each candidate server,
`scores` averages them over the queue belief and the unknown incoming decode
length. The router selects the higher score; exact ties choose server 0.

This is the alpha-vector calculation `sum_s b(s) * alpha_a(s)`, with the incoming
prompt/decode axes stored separately. Reusing the MDP action values is equivalent
to the converged QMDP update; a second independent alpha-vector solver is not
needed. QMDP assumes hidden state becomes observable after the current action.
That approximation can undervalue information-gathering behavior and does not
make the resulting partially observable policy optimal.

## 8. Learning p and the admission-bias correction

Each type's counts begin at `[alpha, beta] = [1, 1]`. An eligible short completion
increments alpha; an eligible long completion increments beta. The mean estimate
is `alpha / (alpha + beta)` (textbook Eq. 4.27). The uniform prior is over the
short-response probability, not over arbitrary response lengths. Decode still
has exactly two possible lengths.

Why not count every completed request? Suppose a server has five work units
already queued and the new request is a cache hit:

- Short: `5 + 1 + 1 = 7`, accepted.
- Long: `5 + 1 + 5 = 11`, rejected.

Learning only from such completions would favor short responses even if the
original incoming stream had equal short/long probabilities.

`guaranteed_fit` marks a learning sample **before its decode is revealed**. Long
must fit on the selected server in every state with positive belief. Consequently
both lengths can be admitted for a selected sample. Eligible requests are counted
once when they finish; other completions still inform the workload filter.
This addresses length-dependent admission selection without needing to infer
lengths of rejected requests. It is our project-specific correction, not a new
textbook algorithm. It is conservative and can discard many useful observations.

### Different update schedules

| Event | Work performed |
|---|---|
| Every physical step | Update workload belief from observations |
| Every arrival | Score both servers and select an action |
| Every eligible completion | Update the relevant Beta counts |
| Every 10 steps, if estimates changed | Refresh p and recompute action values |

Ten steps is our chosen scheduling interval, not a textbook requirement. The
existing transition/reward tables do not depend on p, so replanning replaces only
the probability vector and starts value iteration from the previous U. The
planning/filter probabilities remain fixed between those boundaries.

This learned version is a **posterior-mean plug-in approximation**, not an exact
Bayes-adaptive POMDP. It does not represent a joint belief over all parameters and
pending lengths, does not retrospectively reweight old jobs when p changes, and
does not use every inference about p implicit in rejection/non-completion events.
The Beta counts describe the deliberately selected training sample. It would be
misleading to call them the exact posterior given the router's entire history.
Under persistent overload, eligible samples may become rare and learning can
slow or stop. Inspect training counts per type before trusting an estimate.

## 9. Assumptions, limits, and guardrails

- Servers are identical and each serves one work unit per step. Work units are
  abstract; no conversion to milliseconds or GPU cost is claimed.
- Arrival events, prompt types, and response lengths are independent draws with
  fixed distributions (decode is conditional on type). No bursts, correlations,
  changing popularity, or parameter drift are modeled.
- The known arrival probability and type frequencies are supplied to the planner.
  Future realized events remain unknown. Their parameters are not learned.
- Both queues start empty; caches A/A are known. Initial physical-state belief is
  concentrated even though the parameter priors are uncertain.
- A finite physical queue state does not make the belief space finite: its
  probabilities vary continuously. Parameter learning is kept outside the finite
  tabular reference MDP.
- With one arrival every step, even hit/short work uses all two-server capacity;
  any sustained extra work causes rejection pressure. At lambda 0.25, even the
  worst mean prefill of 3 plus default mean decode of 2.2 gives offered work 1.3
  units/step, below total capacity 2. This does not guarantee zero rejection:
  routing imbalance, short bursts, and the finite cap still matter.
- The cap bounds accepted latency by CAPACITY in this FIFO model. A future p99
  comparison may mostly measure the cap. Always report rejection alongside any
  accepted-request latency results; rejecting work can make latency look better.
- An optimal fully observable reference bounds expected discounted reward for the
  same model. It does not automatically bound p99 or beat every sampled trace's
  accepted-only mean. There is currently no separate benchmark policy runner.
- The router cannot explicitly reject, retry, defer, or duplicate a request. It
  must choose a server; the admission rule decides rejection afterward.
- Input probabilities and work settings are checked. Solver convergence has a
  finite iteration limit, and malformed traces and impossible observations fail
  visibly. Accepted/completed totals must agree after draining.
- The filter keeps all supported states. Increasing capacity or adding jobs/types
  may make exact filtering expensive. There is no hidden particle approximation,
  clipping, arbitrary workload rounding, or silent belief reset to hide that cost.
- NumPy accelerates the small tabular calculations; there are no neural networks,
  policy gradients, asynchronous workers, persistence layers, or model training
  frameworks.

## 10. Reading output and changing settings

The result dictionary contains diagnostic counters, not a policy-comparison study:

| Output | Interpretation |
|---|---|
| `arrivals` | Requests actually generated, including rejected ones |
| `accepted`, `rejected` | Admission outcomes |
| `completed` | Accepted requests that finished, including final draining |
| `estimated_short_probabilities` | Final Beta means, one per prompt type |
| `learning_samples` | Eligible completions used for parameter learning |
| `training_counts` | Observed eligible short/long counts, excluding the prior's ones |
| `planning_solves` | Initial solve plus actual replans |
| `max_belief_states` | Largest number of supported detailed queue states |
| `bellman_residual` | Residual for the most recently solved reference model |

Final Beta means can differ from the probabilities used by the last plan, since
additional completions can arrive between the last replan and the end of draining.
A type with no eligible samples retains estimate 0.5. These counters can be
removed without changing actions; they are retained to make runs inspectable.

For a different arrival rate from inside `final_project`:

```python
import main

rate = 0.4
trace = main.generate_trace(steps=1000, seed=42, arrival_probability=rate)
result = main.simulate(trace, arrival_probability=rate, replan_every=10)
print(result)
```

Pass the same arrival rate to generation and planning. Likewise, when changing
`frequencies`, pass the same tuple to both functions. Changing `true_p` affects
only the simulator's stream; do not pass it to `simulate`. You can supply a
`capacity` or `gamma` to `simulate` without changing generation. To change work
costs, edit the shared constants in `model.py` and start a fresh Python process.
Constants are copied into main at import time, so changing a live imported module
in a notebook is not the supported configuration workflow.

## 11. Tests and remaining project work

The tests check small concrete cases, not just that functions return something:

- Known completion times and rewards; admission at exactly the cap; FIFO and
  simultaneous service; rejection preserving caches while service advances.
- Belief prediction, normalization, completion/non-completion evidence, informative
  rejection, impossible observations, and actual state remaining in support.
- Aggregate transition tables agreeing with detailed queue dynamics; two Bellman
  backups agreeing with independent recursive enumeration; convergence and QMDP
  scores agreeing with manually weighted action values.
- Reproducible traffic, boundary probabilities, non-default decode lengths,
  completion-based Beta updates, replanning, and complete queue draining.
- Changing hidden TRUE_P after a trace is fixed not changing the router's output.

This is a complete working implementation of the current single-router scope.
A final empirical project still needs comparison policies, a fully observable
benchmark run, independent-seed experiments, latency/rejection metrics, sensitivity
analysis, and a report interpreting results. Those were deliberately deferred in
our earlier scope discussion; passing the tests is not evidence of policy quality.

The supplied status-update prompt asks for a one-page PDF reintroducing the
problem, reporting progress, and giving a revised timeline, submitted by one group
member on Gradescope. It does not supply the final report rubric. Check the
actual final-project instructions for final submission requirements; this README
does not invent additional course rules or substitute for a report.

## 12. Handoff: read this before continuing the project

### Current task and user preferences

The user wants a full working implementation of the agreed routing model and
extensive documentation, with intuitive code taking priority over architecture
or small efficiency gains. The preferred implementation organization is exactly
**`main.py` and `model.py`**, plus a README, dependency file, and separate tests.
More implementation files are not forbidden, but should be justified by a real
clarity benefit, not introduced automatically.

Preferences established repeatedly in the conversation:

- Use Python; a Julia-only solution is not acceptable.
- Follow textbook algorithms and familiar names such as `update`, `solve`,
  `lookahead`, and `backup`, with brief source comments identifying adaptations.
- Use `U` for state utility, matching the textbook. An earlier explanation used
  `V` interchangeably; this was a notation change, not a different algorithm.
- Prefer explicit `if/else` when it makes code easier to follow. The user rewrote
  the decode sampling and Beta updates into expanded forms for that reason.
- Prefer meaningful names such as `finished_request` over unexplained `job`
  where possible. A job in this project is just an accepted request in a queue.
- Prefer `SHORT_LEN` and `LONG_LEN` over scattered literal 1/5 checks.
- The user questioned `itertools.product`; it was a Python convenience, not a
  textbook requirement. Current state enumeration uses ordinary nested loops.
- `trace` was explained as a standard simulation term for an arrival sequence;
  it was retained and was explicitly requested in the status-update wording.
- `import model` is intentional. Do not add package machinery solely to support
  another invocation style; tests handle their import path separately.
- Avoid adding classes, broad configuration frameworks, elaborate command-line
  interfaces, persistence, or a separate module for every small function.
- Diagnostics are not part of the policy. The user questioned why counters were
  needed; we explained that they inspect behavior and could be removed. They
  currently remain as a small return dictionary, not a reporting framework.
- Alternative policies and policy evaluation were explicitly deferred. Do not
  silently reintroduce a large experiment suite when making a local model edit.
- When explaining or editing prose, prefer concrete descriptions over vague
  phrases such as "processes completions" or "defines transitions."
- For a requested small wording change, return the small wording change. When
  asked for cuts, list before/after pairs rather than silently rewriting a whole
  section and making the user compare versions manually.
- The README may be much longer than the report. It is intended to preserve
  detailed context for future work, not to be a polished one-page summary.

The current routing scope should not be confused with a finished final-course
submission. All core algorithm components are implemented, but the active code
has no comparison-policy runner or final empirical conclusions.

### Source-of-truth order for continuation

1. New explicit user instructions and edits.
2. Current `main.py`, `model.py`, tests, and settings.
3. This README's current-model sections and dated decision record.
4. The proposal and status-update drafts as background, with their differences
   from the implementation called out below.
5. Archived experiments as historical references only.

The user may type changes in their editor between messages. Read before editing
and preserve their work. Do not overwrite a current file with an older version
copied from a conversation or archive.

## 13. Proposal and artifact provenance

### Project identity

- Course: Stanford AA228/CS238, Decision Making Under Uncertainty.
- Group: Josue Arevalo and Theo Chiang.
- Proposal title: "Final Project Proposal: Cache-Aware LLM Routing as a POMDP."
- Core problem: sequential routing between replicas with separate prompt caches,
  uncertain response lengths, and queueing costs.
- Original planned outcome: compute a fully observable policy and compare a
  partially observable routing policy with fixed routing rules using mean and
  99th-percentile request completion times.

### Files supplied or created during the conversation

| Artifact | Location / significance |
|---|---|
| Original proposal | `/Users/theochiang/Downloads/CS238_FINAL_PROJECT (1).pdf` |
| Course textbook | `/Users/theochiang/Downloads/dm.pdf` |
| Extracted proposal text | `../tmp/pdfs/proposal.txt` |
| Extracted textbook text | `../tmp/pdfs/textbook.txt` |
| Working status-update source | `status_update.tex` |
| Status-update style | `aa228-jmlr2e.sty` |
| Initial modular prototype | `../tmp/final_project_original/` |
| Later comparison version | `../tmp/final_project_with_comparisons/` |

These local paths are historical locations, not dependencies of the simulator.
Check that a source exists before using it. The extracted textbook uses markers
such as `--- PDF PAGE 401 ---`; those are physical PDF pages, not printed pages.
Printed Chapter 19 starts at page 379. Do not cite physical page 401 as printed
page 401.

The style file was found in the user's downloaded proposal-template directory
and copied alongside the existing LaTeX source. The user requested the AA228/JMLR
style rather than the initially generated plain article format. The source was
successfully compiled by the desktop editor at that point. This is a historical
compile result, not a guarantee that every later prose draft was saved or compiled.

When the LaTeX source is open in the editor and the user requests edits, edit that
file in place, preserve the current editor, and use the editor's compile tool to
check the saved source. Do not replace it with a separate document. A request
about Python or the README does not authorize unrelated changes to the LaTeX.

### Research motivation mentioned in the proposal

The proposal motivated the problem using prefix reuse in distributed LLM serving
and cited SGLang, Preble, prompt-caching documentation, and the course textbook.
Those references establish motivation, not a claim that this abstract simulator
reproduces any one production implementation. Do not convert the proposal's
industry discussion into newly verified claims about current products without
checking the sources. The numerical costs and traffic distributions here are
synthetic modeling choices, not measurements from those papers or a production
trace.

## 14. Original proposal versus the agreed implementation

| Topic | Proposal / early discussion | Current decision and reason |
|---|---|---|
| Replicas | Two servers | Still two; Python labels are 0/1 instead of mathematical 1/2 |
| Prompt types | A/B/C, example frequencies 0.6/0.3/0.1 | Those became the initial default probabilities |
| Work state | Aggregate `w_i` in 0..10 | Still used for the reference MDP; detailed queues added for filtering observations |
| Incoming prompt | Included as `x` in state notation | Passed separately to event functions and represented on the action-value array |
| Current incoming decode | Hidden from router; visible in fully observable benchmark | Explicitly averaged over by QMDP; visible only to the reference MDP calculation and simulator |
| Arrivals | Initially one request each step | Known Bernoulli arrival probability 0.25 each physical step |
| Discount clock | Proposal described one decision per arrival | Current discount is per physical time step, including no-arrival steps |
| Initial physical state | Not fully specified | Empty queues, A/A caches, known with probability one |
| Initial parameter beliefs | Beta distributions mentioned | Separate uniform Beta(1,1) prior for each prompt type |
| Initial utility | Not specified | U=0 for first solve; warm-start later solves |
| Discount factor | Not specified | Gamma=0.95, a chosen starting value rather than a learned parameter |
| Partial-observation solver | General POMDP policy | QMDP plus discrete filtering as the first practical approximation |
| Learning schedule | Update when a request finishes | Still completion-based, but only preselected uncensored requests train p |
| Replanning | Not specified | Originally arbitrarily 500 steps, explicitly changed by user to 10 |
| Capacity rejection | Reject when true added work exceeds 10 | Preserved; its observation is informative and its learning bias is addressed separately |
| Cache replacement | Incoming type replaces chosen cache | Preserved on admission; rejected requests leave cache unchanged |
| Evaluation | Compare with fixed rules and fully observable policy | Deferred from the active code by explicit user request; still a final-project objective |
| Code organization | No required language/framework initially | Python with two implementation files; previous modular scaffolding removed |

Changing arrival timing was a meaningful model refinement, not just an
implementation detail. It changes which transitions occur between decisions and
what a discount step means. Any final report comparing variants should state
which clock and arrival process it uses.

### Why total queued work was not enough for observations

Two work units can be one nearly finished job or part of several different queue
configurations. More generally, equal workload totals do not determine which job
finishes next, how the queue count changes, or the original decode length a
completion reveals. A model that stores only total work cannot generate the
chosen observation process consistently without extra information.

The remedy was not to abandon aggregate MDP planning. Instead:

- The simulator and belief filter track ordered requests.
- The reference MDP aggregates their remaining work because its rewards and
  physical workload transitions do not need request boundaries.
- Public prompt metadata identifies which type's learning counts a completion
  belongs to.

This separation is an important design decision. Do not collapse the belief
state back to just `(w0,w1,c0,c1)` while retaining the same completion observations
unless a valid sufficient observation/state representation is derived.

### State-count clarification

The early explanation quoted `11^2 * 3^2 * 3 = 3267` combinations for workloads,
caches, and incoming prompt. That did not include current incoming decode or
individual request queues. It was not an enumeration of the full queue POMDP.

Current reference U has `11^2 * 3^2 = 1089` aggregate entries. Factoring the prompt
and two possible current decode lengths back in would give 6,534 event-conditioned
state combinations; factoring the two actions gives 13,068 Gamma entries. These
are different representations of the reference calculation, not conflicting
counts of a single stored object. The sparse detailed-queue belief has its own
support size and is not restricted to 1,089 possibilities.

## 15. Conversation decision ledger and conceptual clarifications

This section records questions the user asked, so future explanations do not
repeat earlier ambiguities or accidentally change agreed meanings.

### Work, response length, and latency

1. A response's **decode length** is generated output represented as work, not
   the request's prompt length or its cache-match status.
2. **Prefill** and **decode** are separate. A hit changes prefill, not decode.
3. Own work is prefill + decode. With defaults: hit/short=2, miss/short=4,
   hit/long=6, miss/long=8.
4. Completion latency is existing selected-server work + own work under FIFO.
5. Adding a request adds own work only. Existing work is not added again to the
   queue; it is already present. The sum is used for cap checks and latency.
6. `w_i` means remaining work on arbitrary server i; `w_a` means the same quantity
   on the server selected by action a. They are consistent subscripts.
7. A shorter **request count** does not necessarily mean a smaller **workload**.
   Two long requests can require more remaining work than three short ones.
8. "Queue length" in the write-up should mean request count unless explicitly
   labeled workload. Include the in-service request in the count.

### What causes uncertainty

1. The chosen destination is deterministic: select replica 0 and that is where
   the attempt goes. Uncertainty does not randomly redirect it.
2. Decode is hidden at admission, so the router cannot exactly track remaining
   work merely because it assigned every request.
3. If all realized decode lengths were known at admission, deterministic service
   and known actions would let it track total remaining work exactly.
4. Uncertain remaining work is a consequence of hidden response lengths, not an
   independent third random draw.
5. Future arrival times and types are random. The **current** prompt type is
   observed before the action. Do not say all prompt types are hidden.
6. Knowing a probability such as lambda does not reveal the next realized event.
7. Random future events alone would also occur in an ordinary fully observable
   MDP. Hidden current workloads are what make this a partial-observation problem.
8. The router is deliberately given lambda and type frequencies to avoid adding
   traffic-parameter learning to the project's response-learning problem.

### What p_x and the Beta distributions mean

1. `p_A`, `p_B`, `p_C` are three separate probabilities of short decode conditional
   on type. They do not sum to one; each p_x and its own 1-p_x sum to one.
2. The simulator's actual p values are fixed synthetic truths. The router's
   distributions and point estimates describe uncertainty about those truths.
3. A Beta prior is over p in [0,1], not over decode values from 1 to 5. Decode
   remains restricted to exactly SHORT_LEN or LONG_LEN.
4. Beta(1,1) gives equal prior density to each possible p in [0,1]; its mean is
   0.5. It does not assert the true probability is known to be 0.5.
5. Beta is the two-category special case of Dirichlet. "Beta(1,1) prior" is the
   most precise term here; mentioning the Dirichlet connection is optional.
6. A point estimate is the posterior mean alpha/(alpha+beta), not a replacement
   for retaining the counts. For Beta(7,3), that mean is 0.7.
7. Beta(7,3) and a much more concentrated Beta with the same mean produce the same
   current plug-in routing probability, though their parameter uncertainty differs.
8. The code does not exploit that variance directly in planning. Do not describe
   it as integrating the whole Beta distribution in every routing score.
9. Finishing a short eligible request increments alpha; finishing a long eligible
   request increments beta. Each request is counted at most once.
10. Completion-only updates were selected for simplicity even though non-completion
    can sometimes identify a long request earlier. The workload filter still uses
    that earlier information; parameter counts wait.

### What a belief is and how it moves through time

1. `b(s)` is the probability the physical system is in candidate state s given
   information available to the router. One vector/dictionary holds all states'
   probabilities, rather than one vector for every state.
2. Since states are discrete, these are probability **masses** (a PMF), not a
   continuous probability density. "One bucket per state" was the user's intuition.
3. `b_0` means the belief at time zero. `b_0(s_initial)=1` means the physical
   starting configuration is known with certainty. Parameter uncertainty can
   exist at the same time.
4. The initial state is not unknown just because this is a POMDP. Uncertainty
   appears as hidden request lengths enter the queues.
5. A transition does not reset the belief: predict how every old candidate evolves,
   then use the new observation to obtain the new current-state distribution.
6. This is recursive Bayesian estimation. The previous belief summarizes history
   relevant to filtering under a fixed model; there is no need to replay all old
   observations each step for the fixed-p filter.
7. Finite state and observation spaces permit a discrete state filter; their finite
   size does not make the continuous-valued probability simplex finite.
8. State uncertainty can temporarily vanish. For one idle hit request with p=0.7,
   after admission/service the remaining-work belief is 0.7 on 1 and 0.3 on 5.
   If it is still unfinished after the next service step, it is definitely long
   with 4 units left. Future arrivals can introduce uncertainty again.

### Conditional likelihood versus prior probability

The user spent time on the distinction below; use concrete examples if it comes
up again rather than saying "once the state is known" without qualification.

- `O(o|a,s')` is the same probability notation as `P(o|a,s')`, named as an
  observation model. It asks how likely o would be **for that candidate s'**.
- It does not claim the router knows s' is the actual state.
- The prediction term separately says how likely that candidate state was before
  the new observation.
- Multiplying them gives an unnormalized updated weight.
- Example: predicted probability 0.7 that a server is empty, multiplied by
  likelihood 0 of observing an unfinished request if it were empty, gives weight 0.
- With weights 0.2 and 0.3, divide each by total 0.5 to get probabilities 0.4/0.6.
- Do not suggest conditioning on s' discards its predicted probability. That
  probability remains in the other multiplicative term.

### Filtering, value iteration, and QMDP are different jobs

1. Beta learning estimates response probabilities from selected completions.
2. Discrete filtering estimates the current hidden physical state.
3. Value iteration solves a supplied fully observable model; it does not learn p.
4. A Bellman backup updates U by comparing immediate reward plus discounted future
   utility across actions. Initial U=0 means the first pass contains immediate
   rewards only; later passes propagate future consequences.
5. U(s) stores the value after choosing the best action. Q(s,a) retains a value
   for each particular action. QMDP needs the latter to compare one common action
   across the states in a belief.
6. QMDP has one alpha vector per action in this approximation, with an entry for
   every underlying state. It does not have one alpha vector per state.
7. The two server scores are belief-weighted action values. Higher is better,
   including with negative rewards: -5.8 beats -6.4.
8. The reference-model U and derived Q values already supply the QMDP entries;
   do not add a second solver merely because the textbook names alpha vectors.
9. Standard QMDP's fixed known model can be solved offline and reused. Learning
   p changes our model, which motivates occasional replanning on top of QMDP.
10. Gamma is a chosen preference/horizon parameter, not a probability to learn.
    Gamma=0.95 was selected as a starting value, with 0.9/0.99 suggested for later
    sensitivity studies. It is not claimed to be uniquely correct.
11. The user initially understood replanning as filtering every step. Preserve
    the separate schedules rather than implying the workload belief waits 10 steps.

### Why 10 steps, not 500

An earlier implementation used a 500-step interval to save repeated solving.
When asked for its basis, it was acknowledged to be arbitrary and not from the
textbook. The user then explicitly chose 10. Current code checks at steps
10,20,... before processing that step; unchanged means cause no solve. This is a
physical-step interval, not 10 arrivals, 10 completions, or 10 action decisions.

If an eligible completion happens during step 9, its counts are available at the
step-10 replan. If it happens during step 10, the next scheduled opportunity is
step 20. The initial plan is computed before step zero. There are no scheduled
replans during the drain-only phase after the trace ends.

The simplified learned filter also uses the planning model's frozen p vector
between replans. Thus a Beta count can change before the sampling probability
used by `model.update` changes. This is an explicit current implementation choice,
not a claim that the textbook requires a delayed filter model. A future change
to refresh filtering probabilities immediately should be documented and tested
separately from changes to the QMDP replanning schedule.

## 16. Mathematical specification for reproducing the implementation

These definitions make the current calculation reproducible without reconstructing
it from array broadcasts. They describe the implementation, not a richer physical
serving model.

### Event distributions

Let `f_x` be the probability of prompt type x conditional on an arrival. Given
x and an estimated short probability `p_x`, define:

```text
q_x(SHORT_LEN) = p_x
q_x(LONG_LEN)  = 1 - p_x
P(no arrival in a physical step) = 1 - lambda
P(arrival with x and decode d)  = lambda * f_x * q_x(d)
```

The current event is observed at decision time only to the extent specified:
arrival and x are known, d is hidden. These event probabilities are needed for
future planning. The filter conditions on the already observed arrival/type, so
it does not multiply in lambda or f_x again when conditioning that same step.
This relies on the assumed independence of arrival/type from the current queues.

### Admission, reward, and service

For aggregate state `z=(w0,w1,c0,c1)` and action a:

```text
prefill(z,x,a) = HIT_WORK if c_a == x, else MISS_WORK
own(z,x,d,a)   = prefill(z,x,a) + d
accepted      = [w_a + own(z,x,d,a) <= CAPACITY]
reward        = -(w_a + own) if accepted, else -REJECTION_PENALTY
```

On acceptance add own work to the selected server and replace its cache with x.
Then subtract one from each positive workload. On rejection only that service
subtraction happens. Let `F(z,x,d,a)` denote this post-service aggregate successor;
let `F0(z)` mean post-service with no new arrival. The reward is charged at routing
rather than completion, but numerically equals that request's eventual latency
under FIFO. Rejected requests incur the penalty instead of latency.

### Reference Bellman backup

The reference value U is defined immediately before sampling an arrival event:

```text
Q_U(z,x,d,a) = reward(z,x,d,a) + gamma * U(F(z,x,d,a))

B(U)(z) = (1-lambda) * gamma * U(F0(z))
          + lambda * sum_x f_x * sum_d q_x(d) * max_a Q_U(z,x,d,a)
```

This is a fully observable reference: the action inside the maximum is allowed
to depend on current x and d. The real partially observable policy does not get
to do that. Placing `max_a` outside the decode expectation would instead define a
reference decision that cannot see current d, and would not be the same calculation.

Iteration uses `U_{k+1}=B(U_k)`. Positive bounded work and rejection costs plus
`0 <= gamma < 1` give a bounded discounted finite-MDP problem. The residual
reported by the code is `max_z |B(U)(z)-U(z)|`, recomputed after stopping.
`Gamma` is the final `Q_U` table. No separate stochastic model of service speed
is included; randomness is in arrival/type/decode selection.

### Detailed filtering with event observations

Let s be a detailed queue state, `T_event(s,x,d,a)` its post-service state, and
`H_event(s,x,d,a)` the emitted observation. For an already observed arrival x:

```text
weight(s') = sum_s sum_d b(s) * q_x(d)
             * 1[T_event(s,x,d,a) == s']
             * 1[H_event(s,x,d,a) == observed_o]

b'(s') = weight(s') / sum_u weight(u)
```

For no arrival, use one deterministic no-decode outcome with probability one.
The observation kernel here is naturally joint with the transition outcome:
a completion can depend on the old head job even if that completed job is absent
from s'. Enumerating state/outcome/observation together avoids incorrectly assuming
that an insufficient post-state alone determines the emitted completion tag.
This is the sparse event-kernel form of recursive Bayesian filtering.

### QMDP scoring

Let `g(s)` map a detailed queue state to aggregate work/cache state z:

```text
score(a | b,x) = sum_s b(s) * sum_d q_x(d) * Gamma(g(s), x, d, a)
a_chosen = argmax_a score(a | b,x)
```

One action is selected for the whole belief. Averaging the individually optimal
actions or taking `sum_s b(s) * max_a Q(s,a)` as an executable score would be
incorrect because the router cannot choose different actions for indistinguishable
hidden states. This is why retaining both action values matters.

### Learning eligibility

For an action chosen from the belief and observed x:

```text
eligible = for every s with b(s) > 0:
               w_a(s) + prefill(s,x,a) + LONG_LEN <= CAPACITY
```

If eligible, both lengths fit because LONG_LEN > SHORT_LEN. Mark this bit at
routing time and retain it with public metadata. Update the chosen prompt's
counts only when that accepted request completes. Eligibility cannot look at the
actual incoming decode, true queue workload, or the eventual completion latency.

We use this conditional admissibility rule to avoid a systematic selection effect,
not to claim exact parameter inference given all information. Other observations
can carry information about p that this approximate learner deliberately ignores.

## 17. Significant findings, limitations, and rejected alternatives

### Finding A: the original arrival rate leaves no slack

With one arrival each physical step, even the smallest request costs two units.
The two servers together process two units. There is no spare capacity even in
the all-hit/all-short case, and any sustained misses or long responses push offered
load above that capacity. The finite cap prevents unlimited queue growth by
forcing rejections; it does not eliminate overload.

This motivated lambda=0.25 rather than adding arrival-rate estimation. It is more
accurate to say we chose an arrival regime with headroom than to claim it
"guarantees no penalties." The inequality `lambda * E[own work] < 2` is an aggregate
load condition, not an exact per-server guarantee under every routing policy.
The right-hand side is combined service capacity in units/step, not intrinsically
"number of replicas"; the numerical equality depends on the unit service rates.

### Finding B: cache hits alone are the wrong reward

Example for an incoming short A request:

| Candidate | Existing work | Prefill | Decode | Predicted completion time |
|---|---:|---:|---:|---:|
| Server caching A | 7 | 1 | 1 | 9 |
| Idle server caching B | 0 | 3 | 1 | 4 |

A pure hit reward chooses the first server even though it is slower. A latency
reward favors the second immediate outcome. The actual planner also considers
future cache placements and queues; this example explains the immediate tradeoff,
not the whole sequential policy.

### Finding C: cap-based admission skews completed samples

Early overload smoke runs with true p=0.7 and naive all-completions Beta counting
produced short estimates above 0.9 for some policy/type combinations. Long requests
were more often rejected and never reached the completion-based learner. These
were implementation diagnostics, not evidence of a changing underlying response
process. The problem is admission selection, not simply too few samples.

Options considered conceptually:

- Learn p from all offered true lengths: simple but leaks hidden information.
- Pretend completion samples are representative: wrong under selective rejection.
- Admit only when a worst-case length fits: removes this selection mechanism but
  changes the proposal's actual admission rule and increases conservative rejection.
- Explicitly model the censored information in every rejection: more complete
  inference, but more complex than the chosen initial prototype.
- Keep original admission and train on the guaranteed-admissible subset: selected
  as the simpler correction used by the current code.

A request being "guaranteed" is relative to all supported states in the router's
belief, not to peeking at the actual server state. Correct model support matters.
Do not silently replace this check with actual `w_a` from the simulator.

### Finding D: the learned policy is not the optimal POMDP solution

The code has two approximation layers:

1. QMDP assumes full state observability after the current action.
2. Parameter learning uses selected Beta counts and posterior-mean replanning,
   rather than a joint physical-state/parameter Bayesian model.

Passing Bellman convergence checks proves neither approximation is accurate on
all traffic regimes. Report these limitations explicitly when drawing conclusions.
A result should not be labeled "optimal router" merely because value iteration
converged for the reference MDP.

### Finding E: p99 can be dominated by the cap

For accepted requests, predicted latency at admission is at most CAPACITY.
With capacity 10, many early runs produced p99 exactly 10 across policies.
That does not demonstrate identical tail behavior in an unbounded queue; it
reflects the model's bounded admitted-work distribution. Rejection rate, accepted
mean, and cap sensitivity should accompany future p99 claims.

### Finding F: no extra complexity is currently justified

The textbook also covers Kalman filters, EKF, UKF, particle filtering, exact
belief-state planning, point-based methods, forward search, and POMCP. We did not
implement all methods mentioned during brainstorming:

- Kalman/EKF/UKF do not match the discrete short/long queue model naturally.
- Particle filtering is a fallback if exact detailed beliefs become too large;
  current small-cap examples did not require it.
- Exact general POMDP solving is not required to produce the initial prototype.
- Belief-space forward search and POMCP were optional later extensions, not
  committed core implementation tasks.
- Full parameter-adaptive planning is a separate increase in scope, not a minor
  change to a Beta count update.

Keep these as alternatives to justify against a specific shortcoming, rather
than adding them for the sake of using more chapters.

## 18. Status-update writing context and agreed wording

### Assignment requirements supplied by the user

The status update should be one page, reintroduce the problem, describe progress,
and provide a revised timeline. There is no required content template. The final
uploaded status write-up must be PDF, and one group member submits on Gradescope.
The user requested the draft in LaTeX and then requested the AA228/JMLR formatting.

The requested header uses `article` with `twoside,11pt`, `aa228-jmlr2e`, both names
and emails, and a title changed from proposal to status update. Do not accidentally
restore "Final Project Proposal" as the status-update title.

### Actual writing artifacts versus chat drafts

`status_update.tex` contains the saved draft with sections Problem, Model
refinements and course concepts, Implementation progress, and Revised timeline.
Many subsequent edits were provided as text snippets in chat. Those snippets were
not automatically edits to the saved .tex file. In particular, the later shorter
paragraphs and the exact dated timeline should not be assumed present in that
file unless the user has saved them separately.

The user preferred:

- Brief chapter labels `Chp.~4`, `Chp.~7`, `Chp.~19`, `Chp.~21`; use `~`, not an
  escaped literal `\~` between the abbreviation and number.
- The explicit term "discrete state filter" rather than unexplained "filter."
- A concrete explanation of each script rather than generic implementation prose.
- Concise prose with minimal edits to their sentences; no unnecessary claims of
  industry novelty or empirical superiority.
- A little less than one page, making duplicated method explanations expendable.

### Concise prose developed with the user

The following collects useful draft wording, not a requirement to copy it word
for word or a claim that it is already in `status_update.tex`:

```latex
Our project simulates LLM request routing between two server replicas,
balancing prompt-cache reuse against queue workload. Matching a cached prefix
reduces prefill (input-processing) time, but concentrating requests with common
prefixes on one replica can overload its queue. We formulate routing as a POMDP
(Chp.~19): the router observes queue counts, cached prefixes, and the incoming
prompt type, while response lengths and remaining server workloads are hidden.
```

```latex
Our POMDP includes three prompt types, $A$, $B$, and $C$, with arrival
probabilities $(0.6, 0.3, 0.1)$, respectively. Each type has a probability $p_x$
of a short response (1 work unit) rather than a long response (5 work units).
```

The short-response sentence above was explicitly checked and approved by the
user. To avoid ambiguity in a final report, state that these are **decode** work
units; prefill is additional.

```latex
We have a working Python simulation. One script generates a trace of incoming
requests, selects a server for each arrival, and updates Beta counts using
response lengths revealed at eligible completions (Chp.~4). The other updates
queues and caches, updates workload beliefs using a discrete state filter
(Chp.~19), computes fully observable action values through value iteration
(Chp.~7), and scores servers by averaging those values over the belief using
QMDP (Chp.~21). Policy evaluation and comparison with a fully observable
benchmark remain future work (Chp.~14).
```

The extra sentence contrasting detailed-request filtering with aggregate planning
can be dropped from a short write-up because the method descriptions already
cover it. It remains important technical context in this README.

Other wording decisions:

- Prefer "updates queues and caches" to "defines queue and cache transitions."
- Replace "processes completions" with recording finished requests and updating
  eligible Beta counts from their revealed response lengths.
- For a reference comparison, "against a fully observable benchmark" is concise.
  Do not call it an upper bound on accepted-only mean or p99.
- "Planning model" is not a synonym for QMDP. It contains dynamics, rewards, and
  probabilities; QMDP is the decision method using them. Prefer "recompute QMDP
  action values" when discussing replanning.
- The admission-bias detail is significant for code correctness but can be omitted
  from the one-page status update if needed for space.
- There is no need to label the Beta prior Dirichlet in a short report; Beta is
  already precise and the relationship is covered here.

### Timeline stated in the conversation

The user's later timeline was:

- Finalize the implementation by Sunday, November 22, 2026.
- Complete policy evaluation before Thanksgiving break.
- Finish the write-up by the stated due date, December 4, 2026.

These are historical intended milestones, not verified completion facts. At this
README checkpoint, November 30, the first milestone is already in the past and
the active repository still omits the deferred evaluation work. The final due
date was supplied by the user, not independently checked against the course site.
Do not reuse a November-15 "next 2--3 days" draft as a live November-30 schedule.

## 19. Implementation history and what not to resurrect accidentally

### Development sequence

1. The proposal and textbook were reviewed to identify a practical method stack.
2. An initial modular version used request/job/server dataclasses, four baselines,
   an experiment runner, JSON output, and correctness tests.
3. The user requested much simpler code. A single-file list/dictionary simulator
   reproduced the original baseline outputs across 36 combinations of rates,
   seeds, and policies before the larger version was archived.
4. Filtering, value iteration, and QMDP were added, with a reference-model state
   aggregation and a selected-sample learning correction.
5. A temporary comparison version ran round-robin, shortest queue, cache-first,
   threshold cache routing, an oracle, known-p QMDP, and learned-p QMDP.
6. The user explicitly removed policy validation and other policies from the active
   version. It became one learned QMDP run with basic diagnostics.
7. The user requested `model.py` and `main.py` as the two clear implementation
   files. The earlier `planning.py` name was removed; tests moved under `tests/`.
8. The user chose a 10-step replanning interval instead of the original 500.
9. At the November-30 completion pass, shared cost/length constants, explicit
   sampling/count-update code, probability checks, and broader correctness tests
   were added. Replanning now reuses event tables instead of rebuilding them for
   every change in p.

### Archive caveats

`../tmp/final_project_original/` and
`../tmp/final_project_with_comparisons/` preserve old code, not current APIs.
They may use different import styles, seed defaults, return keys, learning rules,
function signatures, policy options, or test commands. In particular:

- Some old versions learn from all completions and therefore exhibit the admission
  bias discussed above.
- Some use `posterior_short_means` or `completion_sample_short_means`; current code
  reports selected-sample estimates as `estimated_short_probabilities`.
- Some use `planning.py`; current code imports `model.py`.
- Old test counts of 12, 15, or 17 reflect earlier stages, not current coverage.
- Some old code computes latency/discounted-return metrics or warmup statistics;
  current `simulate` does not return those metrics.
- Some versions contain a solver-model `signature` guard that is no longer needed
  because the active runner does not accept external precomputed solutions.
- An old `itertools.product` import was removed in favor of explicit loops.

No archived module is imported by the current program. Do not say comparison
policies have been deleted from every historical location; they were removed
from the active implementation. Also do not present preliminary scratch runs as
completed formal project evaluation. The status-update wording treated that
study as future work, consistent with the active scope.

## 20. Verification checkpoint and reproducibility

### Most recent checked implementation

At the November-30 implementation checkpoint:

- `python3 -m unittest discover -s final_project/tests -q` passed **23 tests**.
- Direct execution completed the default 10,000-step trace.
- Additional smoke runs used arrival probabilities 0 and 1 and heterogeneous
  true short probabilities `(0.2, 0.5, 0.9)` for 300 steps.
- The zero-arrival case produced zero arrivals/completions.
- The overload smoke case produced 300 arrivals and 151 completed accepted
  requests; the remainder were rejected.
- No-arrival and overload smoke runs maintained `accepted == completed` after
  draining and a reference-model residual below `1e-8`.

Default-run diagnostic snapshot, with seed 42 and settings documented above:

```text
arrivals: 2442
accepted: 2411
rejected: 31
completed: 2411
estimated_short_probabilities:
    A: 0.6967644845748683
    B: 0.6704180064308681
    C: 0.6759259259259259
learning_samples: 2161
training_counts:
    A: short 925, long 402
    B: short 416, long 204
    C: short 145, long 69
planning_solves: 931
max_belief_states: 8
bellman_residual: 9.442601367481984e-09
```

These numbers are a dated smoke-test checkpoint, not a performance guarantee or
an exact-output contract for future edits. They do not establish comparative
quality or statistical significance. Tiny numerical differences may affect very
close action ties; changes to RNG draw order or seed can change the entire trace.
Re-run the program rather than copying these numbers into a final report as if
newly measured under changed conditions.

### Useful invariants to preserve

1. After draining: completed == accepted.
2. Always: arrivals == accepted + rejected.
3. Every retained belief weight is positive and the normalized total is one
   up to floating-point tolerance.
4. Every hypothetical/actual queue generated by valid dynamics respects the cap.
5. A rejected request does not change cache contents; each busy server still
   advances by one work unit.
6. Simulator truth may enter `transition`, but not the routing score or the
   pre-decode training-eligibility decision.
7. A training update occurs once per eligible completion; prior pseudocounts are
   not included in reported empirical training counts.
8. Gamma and U correspond to the same p vector used by the current planner.
9. Changing only the hidden TRUE_P after a trace is already fixed cannot change
   a simulation's routing result.
10. Reusing transition tables is valid only when probability parameters change.
    Changing costs, capacity, or the physical event rules requires rebuilding them.

## 21. Remaining work and decisions a future agent must not assume resolved

### Current concrete backlog

1. Keep the core runnable and preserve the two-file structure.
2. Obtain an explicit next scope instruction before restoring the deferred
   comparison/validation machinery; a full final study still requires it.
3. When evaluation is requested, record actual completion latencies, admission
   outcomes, and sufficient per-run configuration to reproduce every result.
4. Add simple observable baselines, then a known-model fully observable reference
   policy for the same physical rules and objective.
5. Use identical offered traces across policy comparisons and fresh queues/priors
   per run. Separate testing from final held-out evaluation runs if parameters or
   thresholds are tuned.
6. Use independent seeds and report uncertainty across independent runs, not
   confidence intervals that pretend all dependent request latencies are iid.
7. Report accepted-only mean and p99 together with rejection rate and objective
   values. Explain any cap-induced p99 saturation and discounted/undiscounted
   objective differences.
8. Test arrival-rate, prompt-frequency, capacity, response-probability, and discount
   sensitivity only to the extent it answers the final research question.
9. Write a final report with transparent model limitations and findings; the README
   and old status update are supporting artifacts, not that final report.

### Open modeling choices

- Whether to keep the known lambda/frequency assumption in the final study.
  Current code does; arrival-rate learning was deliberately excluded.
- Whether p should differ across A/B/C. Defaults match to isolate other effects,
  but the implementation supports heterogeneous true probabilities.
- Whether selected-sample Beta learning is sufficient for the final analysis or
  whether to remove parameter learning from one experiment to isolate state
  uncertainty. Neither choice should be mislabeled as optimal joint inference.
- Whether to vary the work cap, adopt length-independent admission, or keep the
  proposal's true-work admission. Changing admission changes the problem and
  requires consistent updates to simulator, filter, planner, and write-up.
- Whether initial A/A caches materially influence short-run outcomes. The startup
  condition is explicit; there is currently no warmup/evaluation phase to remove it.
- Whether the deferred fully observable benchmark knows true p or only learned p.
  A genuine known-model upper-reference calculation should state that distinction.
- Whether rare-type sample scarcity is acceptable. Initial frequencies 60/30/10
  make C harder to learn; a default seed's C estimate need not be close to truth.
- Whether a 10-step replan schedule is worth its repeated-solve cost. The user's
  explicit choice is 10; optimize its implementation without silently changing it.

These are not invitations to change the model automatically. Preserve current
choices unless the user asks for a change or a concrete correctness issue requires
one; document any such change and its effect on previously reported results.

### Common mistakes to avoid when extending the code

- Giving the QMDP decision function `decode` from the trace or `s` from the simulator.
- Updating training eligibility using true work, observed acceptance alone, or
  whether the eventual completion happened to be short.
- Counting long responses twice after inferring them from non-completion and then
  observing them finish.
- Treating lambda, prompt frequency, and p_x as interchangeable probabilities.
- Forgetting to process servers on steps without arrivals.
- Checking the cap after service when the planner checks it before service.
- Updating a cache on rejection or charging new prefill again to old queued jobs.
- Changing SHORT_LEN/LONG_LEN only in sampling but leaving hardcoded lengths in
  filtering, planning, eligibility, or count updates.
- Rebuilding just the simulator while leaving the planner's event tables stale.
- Calling aggregate-work reference states the full observable queue/parameter state
  space, or claiming the entire learned belief is finite because queues are capped.
- Replacing QMDP's max-of-belief-weighted-action-values with an expectation of
  per-hidden-state maxima as if the router could observe those states.
- Confusing value-iteration convergence with partial-observation policy optimality.
- Reusing archived empirical metrics after changing code without rerunning them.
- Rewriting the user's current LaTeX draft with older wording merely because it
  appears in this README.
