# Phase 1 — Data acquisition and preprocessing

The [two-page proposal](phase-1-proposal.pdf) describes the research question and literature. The two files in [data](data/) are byte-for-byte snapshots of a synthetic PostgreSQL replay benchmark. Each observation represents one single-column index candidate in one workload scenario.

## Source and labeling

The benchmark defines 144 scenarios with two base mixes, three variants per mix, three workload archetypes, two index starting states, two database scales (0.1 and 0.3), and two seeds per combination. The master seed is 257. Each scenario produces six candidate decisions. The database, workload, and measurements are synthetic and locally generated.

The benchmark replays workloads with the candidate index present and absent. The lower-scoring legal action becomes the reference. The cost objective weights normalized read runtime (0.50), write overhead (0.30), index storage (0.10), and index build time (0.10). These labels represent the chosen cost trade-off for single-candidate comparisons.

The labeler marks an action confident when its score advantage exceeds the combined measurement spread of the two actions. The continuous training weight is the score gap divided by the sum of that gap and the combined spread, with a zero fallback. The CSV contains legal-action probabilities for every row. Its confident rows use one-hot probabilities. JSONL contains `expected` hard labels for 304 confident rows and `gold` distributions for 560 near-ties. Blank CSV probability cells correspond to illegal actions.

## Observed distribution

| Group | Decisions | Scenarios | CREATE | KEEP | DROP | NO-OP | Confident | Mean confidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 864 | 144 | 149 | 192 | 240 | 283 | 304 | 0.407 |
| Baseline mix (development) | 432 | 72 | 76 | 103 | 113 | 140 | 152 | 0.412 |
| Shifted mix (legacy test) | 432 | 72 | 73 | 89 | 127 | 143 | 152 | 0.402 |
| Blended | 288 | 48 | 50 | 80 | 64 | 94 | 9 | 0.225 |
| Focused read | 288 | 48 | 99 | 108 | 36 | 45 | 164 | 0.522 |
| Writes to indexed column | 288 | 48 | 0 | 4 | 140 | 144 | 131 | 0.474 |

Both starting index states account for 432 decisions each. The candidate-column write rate ranges from 0 to 0.90, and median label confidence is 0.364. The two legacy mixes reuse query templates with different weights. Their blended configurations start at roughly 20% and 40% writes, respectively. Focused reads and concentrated indexed-column writes are deliberately constructed stress cases. Results will apply to the synthetic schema and single-column candidate set.

## Preprocessing and evaluation protocol

The data audit confirmed unique scenario/candidate keys, six decisions per scenario, finite values for all 11 predictors, legal actions, and no scenario ID shared across the two legacy splits. It also verified that both exports agree on features and that their label encodings correspond.

For training in Phase 2, use the [11 tabular decision-state fields](../phase-2/run_baseline.py). Encode `index_exists` as 0/1 and keep it binary. Standardize continuous and count predictors from the training fold only. Keep scenario and candidate IDs, scenario configuration fields, split tags, and label-derived fields out of the predictor matrix. Keep confidence solely as a weight for training, and use the scored gap solely for evaluation. Set illegal target probabilities to zero and normalize over the two legal actions to absorb rounding. Mask illegal model outputs before computing training loss and choosing an action.

Use scenario-grouped validation inside the baseline mix so the six candidates from a scenario stay together. The legacy shifted split was examined during benchmark development and will serve as a comparison set. Reserve a later, newly generated stress set with new SQL templates and seeds for the final robustness evaluation. Freeze its cost configuration before replay, and collect initial-state features before the A/B runs so test predictions use only decision-time information.

## Verify the snapshot

Run the audit from this directory with the Python standard library:

```powershell
python profile_dataset.py
```

| File | SHA-256 |
| --- | --- |
| [decisions_v2.csv](data/decisions_v2.csv) | `d74db844bd8c4b19f511a7d717053f3ea109c9370e1043ba7054c10158042193` |
| [decisions_v2.jsonl](data/decisions_v2.jsonl) | `8d4461524ed3d4c2353584b4d078d6d8c79edf56cb284d45460ec41916ffb1df` |

The source measurements used a disposable PostgreSQL 16 instance with `pg_stat_statements` preloaded and autovacuum disabled during replay. The [dataset generator](dataset-generation/README.md) includes the schema, workload, advisor code, and cost configuration needed to collect fresh measurements. Use the frozen snapshot for repeatable model comparisons because replay measurements vary with server conditions.
