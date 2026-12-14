"""Train and evaluate the hard-label PostgreSQL index-advisor control."""

import argparse
import csv
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
DATASET = HERE.parent / "phase-1" / "data" / "decisions_v2.csv"
DATASET_SHA256 = "d74db844bd8c4b19f511a7d717053f3ea109c9370e1043ba7054c10158042193"
FEATURES = (
    "query_frequency", "est_selectivity", "est_cardinality", "explain_startup_cost",
    "explain_total_cost", "explain_plan_rows", "index_scans_observed",
    "index_size_bytes", "workload_write_rate", "column_write_rate", "index_exists",
)
ACTIONS = ("CREATE", "KEEP", "DROP", "NO-OP")
CONFIG = {
    "hidden_units": 16,
    "epochs": 300,
    "learning_rate": 0.03,
    "seed": 257,
    "folds": 5,
}


def fit_mlp(features, targets, *, weights=None, config=None, checkpoint=None):
    """Fit the ReLU MLP with binary cross-entropy and optional example weights."""
    config = CONFIG if config is None else config
    rng = np.random.default_rng(config["seed"])
    inputs = features.shape[1]
    units = config["hidden_units"]
    hidden_weights = rng.normal(0, np.sqrt(2 / inputs), size=(inputs, units))
    hidden_bias = np.zeros(units)
    output_weights = rng.normal(0, np.sqrt(1 / units), size=units)
    output_bias = 0.0
    rate = config["learning_rate"]
    normalized_weights = None if weights is None else weights / weights.sum()

    for epoch in range(config["epochs"]):
        if checkpoint is not None and epoch % 10 == 0:
            checkpoint(epoch, (hidden_weights, hidden_bias, output_weights, output_bias))
        preactivation = features @ hidden_weights + hidden_bias
        hidden = np.maximum(preactivation, 0)
        logits = hidden @ output_weights + output_bias
        probabilities = np.exp(-np.logaddexp(0, -logits))
        errors = probabilities - targets
        output_error = (
            errors / len(targets) if normalized_weights is None else errors * normalized_weights
        )
        hidden_error = output_error[:, None] * output_weights * (preactivation > 0)

        hidden_weights -= rate * (features.T @ hidden_error)
        hidden_bias -= rate * hidden_error.sum(axis=0)
        output_weights -= rate * (hidden.T @ output_error)
        output_bias -= rate * output_error.sum()

    parameters = hidden_weights, hidden_bias, output_weights, output_bias
    if checkpoint is not None:
        checkpoint(config["epochs"], parameters)
    return parameters


def scale_inputs(training, evaluation):
    scaler = StandardScaler()
    train_inputs = np.column_stack(
        (scaler.fit_transform(training[:, :-1]), training[:, -1])
    )
    eval_inputs = np.column_stack(
        (scaler.transform(evaluation[:, :-1]), evaluation[:, -1])
    )
    return train_inputs, eval_inputs


def predict_logits(features, parameters):
    hidden_weights, hidden_bias, output_weights, output_bias = parameters
    hidden = np.maximum(features @ hidden_weights + hidden_bias, 0)
    return hidden @ output_weights + output_bias


def decode_actions(probabilities, index_exists):
    wants_index = probabilities >= 0.5
    return np.where(
        index_exists, np.where(wants_index, "KEEP", "DROP"),
        np.where(wants_index, "CREATE", "NO-OP"),
    )


def fit_and_predict(training, targets, evaluation):
    train_inputs, eval_inputs = scale_inputs(training, evaluation)
    started = perf_counter()
    parameters = fit_mlp(train_inputs, targets)
    fit_seconds = perf_counter() - started
    return np.exp(-np.logaddexp(0, -predict_logits(eval_inputs, parameters))), fit_seconds


def evaluate(labels, predicted, regrets):
    return {
        "decisions": len(labels),
        "accuracy": accuracy_score(labels, predicted),
        "mean_cost_regret": float(regrets.mean()),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=ACTIONS).tolist(),
        "classification_report": classification_report(
            labels, predicted, labels=ACTIONS, output_dict=True, zero_division=0
        ),
    }


def load_dataset():
    dataset_hash = hashlib.sha256(DATASET.read_bytes()).hexdigest()
    if dataset_hash != DATASET_SHA256:
        raise ValueError("The input differs from the frozen Phase 1 CSV snapshot.")
    with DATASET.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    features = np.array([
        [float(row[field]) for field in FEATURES[:-1]] + [row["index_exists"] == "True"]
        for row in rows
    ])
    return dataset_hash, rows, features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()

    dataset_hash, rows, features = load_dataset()
    index_exists = features[:, -1].astype(bool)
    labels = np.array([row["reference_action"] for row in rows])
    targets = np.isin(labels, ("CREATE", "KEEP")).astype(float)
    groups = np.array([row["scenario_id"] for row in rows])
    splits = np.array([row["split"] for row in rows])
    train_ids = np.flatnonzero(splits == "train")
    test_ids = np.flatnonzero(splits == "test")
    gaps = np.array([float(row["benefit_delta"]) for row in rows])

    probabilities = np.full(len(rows), np.nan)
    fold_ids = np.zeros(len(rows), dtype=int)
    fold_details = []
    splitter = GroupKFold(n_splits=CONFIG["folds"])
    with threadpool_limits(limits=1):
        for fold, (fit, validation) in enumerate(
            splitter.split(features[train_ids], groups=groups[train_ids]), start=1
        ):
            fit_ids, validation_ids = train_ids[fit], train_ids[validation]
            probabilities[validation_ids], seconds = fit_and_predict(
                features[fit_ids], targets[fit_ids], features[validation_ids]
            )
            fold_ids[validation_ids] = fold
            fold_details.append({
                "fold": fold,
                "fit_scenarios": len(set(groups[fit_ids])),
                "validation_scenarios": len(set(groups[validation_ids])),
                "fit_decisions": len(fit_ids),
                "validation_decisions": len(validation_ids),
                "fit_seconds": seconds,
            })
        probabilities[test_ids], seconds = fit_and_predict(
            features[train_ids], targets[train_ids], features[test_ids]
        )

    if not np.isfinite(probabilities).all():
        raise RuntimeError("Missing or non-finite predictions.")
    predicted = decode_actions(probabilities, index_exists)
    # There are exactly two legal actions, so a wrong action incurs the stored gap.
    regrets = np.where(predicted == labels, 0.0, gaps)
    confident = np.array([row["confident"] == "True" for row in rows])
    confidence_results = {}
    for name, mask in (("confident", confident), ("near_tie", ~confident)):
        indices = test_ids[mask[test_ids]]
        confidence_results[name] = evaluate(labels[indices], predicted[indices], regrets[indices])
    report = {
        "dataset_sha256": dataset_hash,
        "features": FEATURES,
        "action_order": ACTIONS,
        "hyperparameters": CONFIG,
        "runtime": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "compute": "CPU",
            "numeric_threads": 1,
            "packages": {
                package: version(package)
                for package in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")
            },
        },
        "grouped_validation_folds": fold_details,
        "grouped_validation": evaluate(labels[train_ids], predicted[train_ids], regrets[train_ids]),
        "legacy_shifted_test": evaluate(labels[test_ids], predicted[test_ids], regrets[test_ids]),
        "legacy_shifted_by_confidence": confidence_results,
        "final_fit_seconds": seconds,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = args.output_dir / "baseline_metrics.json"
    metrics_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    prediction_fields = ("scenario_id", "table", "column", "archetype", "reference_action",
                         "index_exists", "confident", "benefit_delta")
    with (args.output_dir / "baseline_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as output:
        writer = csv.writer(output)
        writer.writerow((*prediction_fields, "evaluation", "validation_fold",
                         "prob_index_present", "predicted_action", "cost_regret"))
        for i, row in enumerate(rows):
            writer.writerow((
                *(row[field] for field in prediction_fields),
                "grouped_validation" if fold_ids[i] else "legacy_shifted_test",
                fold_ids[i] or "", float(probabilities[i]), predicted[i], float(regrets[i]),
            ))

    for name in ("grouped_validation", "legacy_shifted_test"):
        result = report[name]
        macro_f1 = result["classification_report"]["macro avg"]["f1-score"]
        print(f"{name}: accuracy={result['accuracy']:.4f}, macro-F1={macro_f1:.4f}, "
              f"mean regret={result['mean_cost_regret']:.6f}")
    print(f"Metrics saved to {metrics_file}")


if __name__ == "__main__":
    main()
