"""Compare hard/soft targets and confidence weighting on the Phase 1 snapshot."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from dashboard import write_dashboard

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase-2"))
from run_baseline import (  # noqa: E402
    CONFIG, decode_actions, evaluate, fit_mlp, load_dataset, predict_logits, scale_inputs,
)

METHODS = {
    "Hard labels": (False, False),
    "Soft labels": (True, False),
    "Weighted hard labels": (False, True),
    "Weighted soft labels": (True, True),
}
RATES = (0.01, 0.03, 0.1)
WIDTHS = (8, 16, 32)


def soft_targets(rows):
    """Translate the two legal action probabilities to P(index present)."""
    values = []
    for row in rows:
        yes, no = ("KEEP", "DROP") if row["index_exists"] == "True" else ("CREATE", "NO-OP")
        present, absent = float(row[f"prob_{yes}"]), float(row[f"prob_{no}"])
        values.append(present / (present + absent))
    return np.array(values)


def fit_fold(features, hard, targets, weights, fit, check, config, *, trace=False):
    train, evaluation = scale_inputs(features[fit], features[check])
    fit_targets = targets[fit]
    fit_weights = None if weights is None else weights[fit]
    history = []

    def record(epoch, parameters):
        train_logits = predict_logits(train, parameters)
        check_logits = predict_logits(evaluation, parameters)
        train_loss = np.logaddexp(0, train_logits) - fit_targets * train_logits
        check_loss = np.logaddexp(0, check_logits) - hard[check] * check_logits
        history.append((epoch, float(np.average(train_loss, weights=fit_weights)),
                        float(check_loss.mean())))

    parameters = fit_mlp(
        train, fit_targets, weights=fit_weights, config=config,
        checkpoint=record if trace else None,
    )
    probabilities = np.exp(-np.logaddexp(0, -predict_logits(evaluation, parameters)))
    return probabilities, history


def score(labels, probabilities, exists, gaps):
    if not np.isfinite(probabilities).all():
        raise RuntimeError("Missing or non-finite predictions.")
    actions = decode_actions(probabilities, exists)
    regret = np.where(actions == labels, 0.0, gaps)
    return evaluate(labels, actions, regret), actions, regret


def paired_regret_interval(difference, scenario_ids):
    """Percentile bootstrap of the paired mean, using whole scenarios."""
    scenario_means = np.array([
        difference[scenario_ids == group].mean() for group in np.unique(scenario_ids)
    ])
    rng = np.random.default_rng(CONFIG["seed"])
    samples = rng.choice(scenario_means, size=(5000, len(scenario_means)), replace=True)
    lower, upper = np.quantile(samples.mean(axis=1), (0.025, 0.975))
    return {"mean_difference": float(difference.mean()),
            "lower_95": float(lower), "upper_95": float(upper)}


def write_predictions(path, methods, rows, probabilities, actions, regrets, folds):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "scenario_id", "table", "column", "evaluation",
                         "validation_fold", "reference_action", "predicted_action",
                         "prob_index_present", "cost_regret"))
        for name in methods:
            for i, row in enumerate(rows):
                writer.writerow((
                    name, row["scenario_id"], row["table"], row["column"],
                    "grouped_validation" if folds[i] else "legacy_shifted",
                    folds[i] or "", row["reference_action"], actions[name][i],
                    probabilities[name][i], regrets[name][i],
                ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    fingerprint, rows, features = load_dataset()
    labels = np.array([row["reference_action"] for row in rows])
    hard = np.isin(labels, ("CREATE", "KEEP")).astype(float)
    soft = soft_targets(rows)
    confidence = np.array([float(row["sample_weight"]) for row in rows])
    exists = features[:, -1].astype(bool)
    groups = np.array([row["scenario_id"] for row in rows])
    gaps = np.array([float(row["benefit_delta"]) for row in rows])
    confident = np.array([row["confident"] == "True" for row in rows])
    train = np.flatnonzero([row["split"] == "train" for row in rows])
    test = np.flatnonzero([row["split"] == "test" for row in rows])
    splitter = GroupKFold(n_splits=CONFIG["folds"])
    folds = [(train[fit], train[check])
             for fit, check in splitter.split(features[train], groups=groups[train])]
    validation_folds = np.zeros(len(rows), dtype=int)
    for number, (_, check) in enumerate(folds, start=1):
        validation_folds[check] = number

    fixed = [(name, flags, CONFIG.copy(), True) for name, flags in METHODS.items()]
    sweep = [
        (f"Weighted soft · {width} units · LR {rate:g}", (True, True),
         dict(CONFIG, hidden_units=width, learning_rate=rate), False)
        for width in WIDTHS for rate in RATES
        if (width, rate) != (CONFIG["hidden_units"], CONFIG["learning_rate"])
    ]
    log = {"dataset_sha256": fingerprint, "folds": CONFIG["folds"], "runs": []}
    all_probabilities, all_actions, all_regret = {}, {}, {}

    with threadpool_limits(limits=1):
        for name, (use_soft, use_weights), config, is_fixed in fixed + sweep:
            targets = soft if use_soft else hard
            weights = confidence if use_weights else None
            predictions = np.full(len(rows), np.nan)
            fold_history = []
            for fit, check in folds:
                predictions[check], events = fit_fold(
                    features, hard, targets, weights, fit, check, config, trace=True,
                )
                fold_history.append({
                    "checkpoints": events, "fit_decisions": len(fit),
                    "validation_decisions": len(check),
                })
            validation, _, _ = score(labels[train], predictions[train], exists[train], gaps[train])
            entry = {
                "name": name, "settings": config, "fixed_comparison": is_fixed,
                "soft_targets": use_soft, "confidence_weighting": use_weights,
                "grouped_validation": validation, "fold_history": fold_history,
            }
            if is_fixed:
                predictions[test], _ = fit_fold(features, hard, targets, weights, train, test, config)
                test_metrics, _, _ = score(labels[test], predictions[test], exists[test], gaps[test])
                actions = decode_actions(predictions, exists)
                regret = np.where(actions == labels, 0.0, gaps)
                entry["legacy_shifted"] = test_metrics
                entry["legacy_shifted_by_confidence"] = {
                    label: {
                        "decisions": int(len(indices)),
                        "accuracy": float(np.mean(actions[indices] == labels[indices])),
                        "mean_cost_regret": float(regret[indices].mean()),
                    }
                    for label, mask in (("confident", confident), ("near_tie", ~confident))
                    for indices in (test[mask[test]],)
                }
                all_probabilities[name], all_actions[name], all_regret[name] = predictions, actions, regret
            log["runs"].append(entry)

    log["checkpoint_columns"] = ["epoch", "training_objective_bce", "validation_hard_label_bce"]
    log["fixed_weighted_soft_minus_hard_regret"] = {
        key: paired_regret_interval(
            all_regret["Weighted soft labels"][indices] - all_regret["Hard labels"][indices],
            groups[indices],
        )
        for key, indices in (("grouped_validation", train), ("legacy_shifted", test))
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "experiments.json").write_text(
        json.dumps(log, indent=2) + "\n", encoding="utf-8",
    )
    write_predictions(args.output_dir / "predictions.csv", METHODS, rows,
                      all_probabilities, all_actions, all_regret, validation_folds)
    write_dashboard(args.output_dir / "experiment_dashboard.html", log)
    for entry in log["runs"]:
        val = entry["grouped_validation"]
        shifted = entry.get("legacy_shifted")
        print(f"{entry['name']}: grouped regret {val['mean_cost_regret']:.6f}", end="")
        print(f", legacy shifted regret {shifted['mean_cost_regret']:.6f}" if shifted else "")


if __name__ == "__main__":
    main()
