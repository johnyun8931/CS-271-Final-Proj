# Recreate the PostgreSQL decision dataset

This directory contains the advisor code that produced the [frozen Phase 1 snapshot](../data/), along with the schema, synthetic data seeding, workload templates, candidate indexes, scenario grid, and calibrated cost-score configuration. The generator measures each candidate with the index present and absent, extracts the decision features, and writes the reference action, cost gap, confidence, and target probabilities to CSV and JSONL.

| Component | Source |
| --- | --- |
| Schema, workloads, candidate indexes, scenario grid, and cost weights and bounds | [config](config/) |
| PostgreSQL seeding, replay, feature extraction, and A/B labeling | [src/advisor](src/advisor/) |
| Dataset export | [scripts/generate_labels.py](scripts/generate_labels.py) |
| Optional database initialization, single-mix replay, and cost-bound calibration | [scripts](scripts/) |

## Set up a disposable PostgreSQL instance

Run the commands from this directory with Python 3.13 and PostgreSQL 16. The server needs `pg_stat_statements` in `shared_preload_libraries`, autovacuum disabled during the run, and a role able to manage the test database and statistics. The generator **drops and recreates** the configured test database on each scenario. Use a dedicated instance, such as this local Docker container:

```text
docker run --name ml-index-advisor-pg -d -p 127.0.0.1:55432:5432 -e POSTGRES_PASSWORD=postgres postgres:16 -c shared_preload_libraries=pg_stat_statements -c autovacuum=off
python -m pip install -r requirements.txt
```

Set the connection values from [.env.example](.env.example) in your shell. The scripts read environment variables directly. For the container above in PowerShell:

```powershell
$env:PGHOST = "127.0.0.1"
$env:PGPORT = "55432"
$env:PGUSER = "postgres"
$env:PGPASSWORD = "postgres"
$env:PGMAINTENANCE_DB = "postgres"
$env:INDEX_ADVISOR_DB = "ml_index_advisor_replay"
```

## Generate the exports

Check that the server is ready with `docker exec ml-index-advisor-pg pg_isready -U postgres`, then run a one-scenario smoke check and the full generator:

```text
python scripts/generate_labels.py --limit 1 --repeats 2 --queries-per-pass 25 --csv data/smoke.csv --jsonl data/smoke.jsonl
python scripts/generate_labels.py --repeats 4 --queries-per-pass 25 --csv data/decisions_v2.csv --jsonl data/decisions_v2.jsonl
```

The full run measures 144 scenarios with six candidate decisions each and can take several hours. It keeps the baseline mix in training and the shifted mix in testing. Use the checked-in cost bounds for comparison with the snapshot. The optional calibration script rewrites those bounds for a new measurement environment.

The seeds reproduce the scenario grid and synthetic inputs. Live query timing and statistics can change the cost gaps, confidence weights, and even action labels. The new exports go in this directory's ignored `data/` folder. The reported ML experiments use the original checksum-verified exports in [../data](../data/).
