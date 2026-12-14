"""Evaluate feature corruption, failure cases, and single-decision CPU latency."""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase-2"))
sys.path.insert(0, str(HERE.parent / "phase-3"))
from run_baseline import CONFIG, FEATURES, decode_actions, fit_mlp, load_dataset, predict_logits  # noqa: E402
from run_experiments import METHODS, score, soft_targets  # noqa: E402

PLANNER_FEATURES = (
    "est_selectivity", "est_cardinality", "explain_startup_cost",
    "explain_total_cost", "explain_plan_rows",
)
WORKLOAD_FEATURES = ("query_frequency", "workload_write_rate", "column_write_rate")
SEEDS = tuple(range(4100, 4120))
DROPOUT_RATES = (0.1, 0.3, 0.5)
NOISE_LEVELS = (0.25, 0.5)
WARMUPS = 1000
TIMED_CALLS = 10000


def feature_columns(names):
    return [FEATURES.index(name) for name in names]


def corruptions(features, training_medians, training_scale):
    """Yield named corruptions with deterministic, matched draws for each model."""
    planner = feature_columns(PLANNER_FEATURES)
    numeric = len(FEATURES) - 1
    yield "clean", features
    for name, cols in (("planner_missing", planner),
                       ("workload_missing", feature_columns(WORKLOAD_FEATURES))):
        damaged = features.copy()
        damaged[:, cols] = training_medians[cols]
        yield name, damaged

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        missing_uniform = rng.random((len(features), numeric))
        planner_standard_noise = rng.standard_normal((len(features), len(planner)))
        for rate in DROPOUT_RATES:
            damaged = features.copy()
            damaged[:, :numeric] = np.where(
                missing_uniform < rate, training_medians, features[:, :numeric],
            )
            yield f"dropout_{rate:g}", damaged
        for level in NOISE_LEVELS:
            damaged = features.copy()
            estimates = features[:, planner] + level * planner_standard_noise * training_scale[planner]
            estimates = np.maximum(estimates, 0)
            estimates[:, 0] = np.clip(estimates[:, 0], 0, 1)
            estimates[:, 2] = np.minimum(estimates[:, 2], estimates[:, 3])
            damaged[:, planner] = estimates
            yield f"planner_noise_{level:g}", damaged


def standardize(features, scaler):
    standardized = features.copy()
    standardized[..., :-1] = (features[..., :-1] - scaler.mean_) / scaler.scale_
    return standardized


def probability(features, parameters):
    return np.exp(-np.logaddexp(0, -predict_logits(features, parameters)))


def predict_one(features, scaler, parameters):
    values = standardize(features, scaler)
    p = probability(values, parameters)
    if features[-1]:
        return "KEEP" if p >= 0.5 else "DROP"
    return "CREATE" if p >= 0.5 else "NO-OP"


def latency_suite(models, scaler, features):
    """Interleave models to distribute CPU timing drift across all methods."""
    names = tuple(models)
    samples = {name: np.empty(TIMED_CALLS) for name in names}
    for i in range(WARMUPS + TIMED_CALLS):
        row = features[i % len(features)]
        for offset in range(len(names)):
            name = names[(i + offset) % len(names)]
            started = perf_counter_ns()
            predict_one(row, scaler, models[name])
            duration = perf_counter_ns() - started
            if i >= WARMUPS:
                samples[name][i - WARMUPS] = duration / 1000
    return {
        name: {f"p{percentile}_us": float(np.percentile(times, percentile))
               for percentile in (50, 95, 99)}
        for name, times in samples.items()
    }


def select_cases(rows, reference, clean, planner_missing):
    """Take the largest-regret example in each predefined failure category."""
    hard, soft = "Hard labels", "Weighted soft labels"
    hard_actions, _, hard_cost = clean[hard]
    soft_actions, _, soft_cost = clean[soft]
    _, _, missing_cost = planner_missing[soft]
    cases = []
    groups = (
        ("both_wrong", (hard_actions != reference) & (soft_actions != reference), hard_cost),
        ("hard_only_wrong", (hard_actions != reference) & (soft_actions == reference), hard_cost),
        ("weighted_soft_only_wrong", (hard_actions == reference) & (soft_actions != reference), soft_cost),
        ("weighted_soft_fails_without_planner",
         (soft_actions == reference) & (missing_cost > 0), missing_cost),
    )
    for name, matches, cost in groups:
        eligible = np.flatnonzero(matches)
        if not len(eligible):
            continue
        i = eligible[np.argmax(cost[eligible])]
        row = rows[i]
        fields = ("scenario_id", "table", "column", "archetype", "reference_action",
                  "index_exists", "confidence", "benefit_delta", *FEATURES[:-1])
        result = {"category": name, "snapshot_row": {field: row[field] for field in fields}}
        for key, (actions, probs, regret) in (
            ("clean_hard", clean[hard]), ("clean_weighted_soft", clean[soft]),
            ("planner_missing_weighted_soft", planner_missing[soft]),
        ):
            result[key] = {"action": str(actions[i]), "prob_index_present": float(probs[i]),
                           "regret": float(regret[i])}
        cases.append(result)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    fingerprint, rows, all_features = load_dataset()
    train = np.flatnonzero([row["split"] == "train" for row in rows])
    shifted = np.flatnonzero([row["split"] == "test" for row in rows])
    training, evaluation = all_features[train], all_features[shifted]
    test_rows = [rows[i] for i in shifted]
    labels = np.array([row["reference_action"] for row in rows])
    hard = np.isin(labels, ("CREATE", "KEEP")).astype(float)
    soft = soft_targets(rows)
    confidence = np.array([float(row["sample_weight"]) for row in rows])
    gains = np.array([float(row["benefit_delta"]) for row in test_rows])
    exists = evaluation[:, -1].astype(bool)
    reference = labels[shifted]
    scaler = StandardScaler().fit(training[:, :-1])
    training_medians = np.median(training[:, :-1], axis=0)
    inputs = standardize(training, scaler)
    runs, detailed = {}, {}
    metrics = ("accuracy", "macro_f1", "mean_cost_regret")
    with threadpool_limits(limits=1):
        models = {
            name: fit_mlp(inputs, (soft if softened else hard)[train],
                          weights=confidence[train] if weighted else None)
            for name, (softened, weighted) in METHODS.items()
        }
        for condition, damaged in corruptions(evaluation, training_medians, scaler.scale_):
            prepared = standardize(damaged, scaler)
            for name, parameters in models.items():
                probs = probability(prepared, parameters)
                performance, actions, regret = score(reference, probs, exists, gains)
                summary = {
                    "accuracy": performance["accuracy"],
                    "macro_f1": performance["classification_report"]["macro avg"]["f1-score"],
                    "mean_cost_regret": performance["mean_cost_regret"],
                }
                runs.setdefault(condition, {}).setdefault(name, []).append(summary)
                if condition in {"clean", "planner_missing"}:
                    detailed.setdefault(condition, {})[name] = actions, probs, regret

        for name, parameters in models.items():
            individual = [predict_one(row, scaler, parameters) for row in evaluation]
            if not np.array_equal(individual, detailed["clean"][name][0]):
                raise RuntimeError(f"Timed and batch inference disagree for {name}")
        latency = latency_suite(models, scaler, evaluation)

    aggregate = {}
    for condition, by_method in runs.items():
        aggregate[condition] = {}
        for name, replicates in by_method.items():
            aggregate[condition][name] = {
                metric: {
                    "mean": float(np.mean([replicate[metric] for replicate in replicates])),
                    "sd_across_draws": float(np.std([replicate[metric] for replicate in replicates])),
                }
                for metric in metrics
            }

    result = {
        "dataset_sha256": fingerprint,
        "training_decisions": len(training),
        "evaluation_decisions": len(evaluation),
        "model_config": CONFIG,
        "evaluation": "legacy shifted snapshot with label-preserving feature corruptions",
        "corruption_seeds": SEEDS,
        "dropout_rates": DROPOUT_RATES,
        "planner_noise_levels_in_training_sd": NOISE_LEVELS,
        "training_medians": dict(zip(FEATURES[:-1], training_medians.tolist())),
        "planner_features": PLANNER_FEATURES,
        "workload_features": WORKLOAD_FEATURES,
        "aggregate": aggregate,
        "replicates": runs,
        "inference_latency": {
            "warmup_calls_per_model": WARMUPS, "timed_calls_per_model": TIMED_CALLS,
            "threads": 1, "python": platform.python_version(), "os": platform.platform(),
            "scope": "standardization, MLP forward pass, legal-action selection",
            "results": latency,
        },
        "failure_cases": select_cases(test_rows, reference, detailed["clean"], detailed["planner_missing"]),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "final_evaluation.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for condition, by_method in aggregate.items():
        values = [f"{name} {row['mean_cost_regret']['mean']:.6f}" for name, row in by_method.items()]
        print(f"{condition}: {', '.join(values)}")
    print(f"Saved robustness, error, and inference results to {path}")


if __name__ == "__main__":
    main()
