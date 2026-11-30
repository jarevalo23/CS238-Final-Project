# Sensitivity analysis

Arrival probability 0.35, p = (0.7, 0.7, 0.7); one parameter varied at a time,
others at their defaults (miss work 3, long length 5, cap 10, rejection penalty 30).
10 seeds x 5000 steps. Rules re-tuned for every setting: {'miss_work=2': {'cache_affinity': 1, 'weighted_score': 1.5}, 'miss_work=3': {'cache_affinity': 3, 'weighted_score': 1.5}, 'miss_work=5': {'cache_affinity': 4, 'weighted_score': 1.5}, 'miss_work=7': {'cache_affinity': 5, 'weighted_score': 0.5}, 'long_len=3': {'cache_affinity': 2, 'weighted_score': 1.5}, 'long_len=5': {'cache_affinity': 3, 'weighted_score': 1.5}, 'long_len=7': {'cache_affinity': 3, 'weighted_score': 1.5}, 'capacity=6': {'cache_affinity': 3, 'weighted_score': 3.0}, 'capacity=8': {'cache_affinity': 2, 'weighted_score': 1.5}, 'capacity=10': {'cache_affinity': 3, 'weighted_score': 1.5}, 'capacity=14': {'cache_affinity': 3, 'weighted_score': 1.5}, 'capacity=20': {'cache_affinity': 3, 'weighted_score': 1.5}, 'rejection_penalty=10': {'cache_affinity': 3, 'weighted_score': 1.5}, 'rejection_penalty=30': {'cache_affinity': 3, 'weighted_score': 1.5}, 'rejection_penalty=100': {'cache_affinity': 3, 'weighted_score': 1.5}}.
Gap = % cost per request above the fully observable optimum, paired by seed (mean ± SE).
Gap closed = share of the best rule's gap to the optimum that learned QMDP removes.

| parameter | value | oracle cost | best rule gap | belief-greedy gap | QMDP known gap | QMDP learned gap | gap closed | QMDP rejection | oracle rejection |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| miss_work | 2 | 4.61 | 5.1% ± 0.4 | 4.2% ± 0.4 | 2.6% ± 0.3 | 2.6% ± 0.3 | 49% | 0.017 | 0.012 |
| miss_work | 3 | 5.43 | 7.3% ± 0.2 | 6.6% ± 0.4 | 2.6% ± 0.4 | 2.8% ± 0.5 | 62% | 0.032 | 0.027 |
| miss_work | 5 | 6.92 | 4.3% ± 0.5 | 11.0% ± 0.7 | 2.0% ± 0.3 | 2.0% ± 0.4 | 54% | 0.075 | 0.067 |
| miss_work | 7 | 7.81 | 4.6% ± 0.5 | 8.8% ± 0.7 | 0.0% ± 0.2 | -0.0% ± 0.2 | 101% | 0.115 | 0.114 |
| long_len | 3 | 3.85 | 3.9% ± 0.4 | 5.8% ± 0.2 | 1.4% ± 0.3 | 1.4% ± 0.2 | 64% | 0.003 | 0.002 |
| long_len | 5 | 5.43 | 7.3% ± 0.2 | 6.6% ± 0.4 | 2.6% ± 0.4 | 2.8% ± 0.5 | 62% | 0.032 | 0.027 |
| long_len | 7 | 7.11 | 7.5% ± 0.4 | 4.8% ± 0.2 | 3.3% ± 0.2 | 3.2% ± 0.2 | 58% | 0.085 | 0.081 |
| capacity | 6 | 7.46 | 6.7% ± 0.6 | 5.0% ± 0.8 | 1.5% ± 0.4 | 1.4% ± 0.4 | 79% | 0.150 | 0.148 |
| capacity | 8 | 5.77 | 9.4% ± 0.4 | 6.8% ± 0.4 | 3.8% ± 0.3 | 3.8% ± 0.3 | 60% | 0.062 | 0.055 |
| capacity | 10 | 5.43 | 7.3% ± 0.2 | 6.6% ± 0.4 | 2.6% ± 0.4 | 2.8% ± 0.5 | 62% | 0.032 | 0.027 |
| capacity | 14 | 5.37 | 4.9% ± 0.2 | 7.8% ± 0.4 | 1.6% ± 0.2 | 1.4% ± 0.2 | 72% | 0.009 | 0.007 |
| capacity | 20 | 5.39 | 6.5% ± 0.3 | 12.6% ± 0.8 | 2.7% ± 0.3 | 2.8% ± 0.3 | 56% | 0.002 | 0.002 |
| rejection_penalty | 10 | 4.59 | 8.5% ± 0.2 | 9.7% ± 0.2 | 4.9% ± 0.2 | 4.9% ± 0.3 | 43% | 0.046 | 0.070 |
| rejection_penalty | 30 | 5.43 | 7.3% ± 0.2 | 6.6% ± 0.4 | 2.6% ± 0.4 | 2.8% ± 0.5 | 62% | 0.032 | 0.027 |
| rejection_penalty | 100 | 7.24 | 21.4% ± 1.0 | 14.5% ± 1.4 | 10.5% ± 1.2 | 10.0% ± 1.2 | 54% | 0.033 | 0.025 |
