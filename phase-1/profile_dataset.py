"""Verify and profile the frozen PostgreSQL index-decision dataset."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median


DATA = Path(__file__).with_name("data")
ACTIONS = ("CREATE", "KEEP", "DROP", "NO-OP")
FEATURES = (
    "query_frequency", "est_selectivity", "est_cardinality", "explain_startup_cost",
    "explain_total_cost", "explain_plan_rows", "index_exists", "index_scans_observed",
    "index_size_bytes", "workload_write_rate", "column_write_rate",
)


def key(row):
    return row["scenario_id"], row["table"], row["column"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    csv_path = DATA / "decisions_v2.csv"
    jsonl_path = DATA / "decisions_v2.jsonl"
    with csv_path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    with jsonl_path.open(encoding="utf-8") as source:
        records = [json.loads(line) for line in source]
    paired = {key(json.loads(record["state"])): record for record in records}
    require(len(rows) == len(records) == len(paired) == 864, "Unexpected dataset size")
    require(len({key(row) for row in rows}) == len(rows), "Duplicate decision key")

    groups = defaultdict(list)
    split_groups = defaultdict(set)
    soft_target_counts = Counter()
    for row in rows:
        label = row["reference_action"]
        exists = row["index_exists"]
        require(exists in {"True", "False"}, f"Unexpected index flag at {key(row)}")
        legal = {"KEEP", "DROP"} if exists == "True" else {"CREATE", "NO-OP"}
        require(label in legal, f"Illegal action at {key(row)}")
        require(row["start_state"] == ("present" if exists == "True" else "absent"),
                f"Index state mismatch at {key(row)}")
        confidence = float(row["confidence"])
        require(0 <= confidence <= 1 and confidence == float(row["sample_weight"]),
                f"Invalid confidence or weight at {key(row)}")
        for field in FEATURES:
            if field != "index_exists":
                require(isfinite(float(row[field])), f"Invalid {field} at {key(row)}")

        record = paired[key(row)]
        state = json.loads(record["state"])
        require(record["split"] == row["split"], f"Split mismatch at {key(row)}")
        probabilities = {action: float(row[f"prob_{action}"]) for action in legal}
        require(all(row[f"prob_{action}"] == "" for action in set(ACTIONS) - legal),
                f"Illegal action probability at {key(row)}")
        require(all(0 <= value <= 1 for value in probabilities.values()),
                f"Probability out of range at {key(row)}")
        require(isclose(sum(probabilities.values()), 1, abs_tol=2e-6),
                f"Probabilities do not sum to one at {key(row)}")
        if "gold" in record:
            require(record["gold"] == [probabilities], f"Target mismatch at {key(row)}")
            soft_target_counts[row["split"]] += 1
        else:
            require(record.get("expected") == [label], f"Hard target mismatch at {key(row)}")
        for field in FEATURES:
            value = (exists == "True") if field == "index_exists" else float(row[field])
            require(value == state[field], f"Feature mismatch at {key(row)}")

        split_groups[row["split"]].add(row["scenario_id"])
        for group in ("overall", row["split"], row["archetype"]):
            groups[group].append(row)

    require(not split_groups["train"] & split_groups["test"], "Scenario split overlap")
    require(set(split_groups) == {"train", "test"}, "Unexpected split names")
    require({(row["mix"], row["split"]) for row in rows}
            == {("baseline", "train"), ("shifted", "test")}, "Unexpected workload split")
    scenario_sizes = Counter(row["scenario_id"] for row in rows)
    require(Counter(scenario_sizes.values()) == {6: 144}, "Unexpected scenario sizes")

    for path in (csv_path, jsonl_path):
        print(f"{path.name} SHA-256 {hashlib.sha256(path.read_bytes()).hexdigest()}")
    print("group,n,scenarios,CREATE,KEEP,DROP,NO-OP,confident,mean_confidence")
    for group, group_rows in groups.items():
        counts = Counter(row["reference_action"] for row in group_rows)
        confidence = [float(row["confidence"]) for row in group_rows]
        values = [
            group, len(group_rows), len({row["scenario_id"] for row in group_rows}),
            *(counts[action] for action in ACTIONS),
            sum(row["confident"] == "True" for row in group_rows), f"{mean(confidence):.4f}",
        ]
        print(",".join(map(str, values)))
    print(f"Median confidence {median(float(row['confidence']) for row in rows):.4f}")
    print(f"JSONL soft targets by split {dict(soft_target_counts)}")
    for field in FEATURES:
        if field != "index_exists":
            values = [float(row[field]) for row in rows]
            print(f"{field} range {min(values):g} to {max(values):g}")


if __name__ == "__main__":
    main()
