# CFPB Consumer Complaints Data Platform

[![CI](https://github.com/bharatmarimuthu/cfpb-complaints-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/bharatmarimuthu/cfpb-complaints-platform/actions/workflows/ci.yml)

An end-to-end data platform built on the [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/), a public dataset of complaints about U.S. banks and financial companies. The structured fields are updated daily. Free-text consumer narratives stopped being published on 2026-08-14; Phase 6 uses CFPB's archived copies of them.

**Stack:** Python · DuckDB · dbt · Dagster · GitHub Actions · Claude API + scikit-learn · Streamlit + Altair

## Roadmap

| Phase | What | Status |
|---|---|---|
| 1 | Incremental, idempotent ingestion from the CFPB API into a raw layer | ✅ |
| 2 | dbt models: staging → star schema, with data tests | ✅ |
| 3 | Dagster orchestration: schedules, retries, lineage | ✅ |
| 4 | Data quality gates that block bad loads | ✅ |
| 5 | CI/CD with GitHub Actions | ✅ |
| 6 | LLM narrative classification + PII flagging, evaluated against labeled data | ✅ |
| 7 | Complaint-volume anomaly detection | ✅ |
| 8 | Public dashboard: pipeline health, trends, anomalies, classifier ([live](https://cfpb-complaints-platform.streamlit.app/)) | ✅ |

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

pytest                              # 109 offline tests (incl. end-to-end Dagster runs)

# Load one week to try it out
python -m cfpb_platform.ingest --start 2026-10-01 --end 2026-10-07

# Then incremental runs (picks its own window)
python -m cfpb_platform.ingest

# Build and test the warehouse models (run from transform/)
cd transform
dbt build                           # seeds, models, 45 data tests, 1 unit test
dbt source freshness                # alerts if ingestion has stalled
dbt docs generate && dbt docs serve # browsable docs + lineage graph
cd ..

# Or run the whole pipeline through Dagster (from the repo root)
mkdir -p .dagster && export DAGSTER_HOME="$PWD/.dagster"   # keeps run history between restarts
dagster dev                         # UI at http://localhost:3000
```

No network? `python -m cfpb_platform.sample_data --rows 5000` loads **synthetic** complaints (with realistic mess) so you can run dbt offline.

Inspect the warehouse:

```bash
python -c "import duckdb; c=duckdb.connect('data/warehouse.duckdb'); print(c.sql('SELECT * FROM meta.ingest_runs'))"
```

## Phase 1: Ingestion

```
CFPB API ──(one day per query, paginated)──▶ client.py ──▶ warehouse.py ──▶ raw.complaints
                                                              │
                                                              └──▶ meta.ingest_runs / meta.ingest_day_log
```

### Tables

- **`raw.complaints`**: one row per complaint, with the API record kept untouched as JSON, plus `record_hash`, `first_ingested_at`, and `last_updated_at`.
- **`meta.ingest_runs`**: one row per run: window, status, row counts, error.
- **`meta.ingest_day_log`**: per-day counts, including whether a day was truncated.

### Design decisions

1. **Raw layer stores untouched JSON.** Cleaning happens later in dbt. If a transformation is wrong, the warehouse can be rebuilt from raw without calling the API again.
2. **Idempotent upserts.** Each record is hashed (SHA-256 over sorted keys). Reloading the same data changes nothing. A row is only rewritten when its content actually changes, and `last_updated_at` shows when that happened.
3. **Lookback window.** Complaints change after they're filed: companies respond, and statuses update. CFPB also keeps publishing new complaints for a day for about 15 days afterwards. Each incremental run re-pulls the last 21 days (configurable) to catch both. It was 14 until Phase 7 measured the lag and found days freezing at 96–98% of their final count. The hash comparison keeps the re-pull cheap: unchanged rows aren't rewritten.
4. **Day-sized queries with keyset pagination.** Each query covers one day. CFPB's date filter includes both ends (the spec says the max is exclusive, but the code isn't), so a day is `min = max = d`. The CFPB API ignores `frm` as an offset, so the client pages with `search_after`: each result carries a sort key `[date_ms, id]`, and the client sends the last one back to get the next page. Keyset paging has no 10,000-result depth limit. If a page comes back containing only complaints already seen, the client raises an error instead of looping, which is how a broken cursor shows up.
5. **Watermark only advances on success.** A failed run is recorded with its error and doesn't move the watermark, so the next run retries that window automatically.
6. **Retries with exponential backoff** on network errors and 429/5xx responses.
7. **Offline tests.** A fake API mimics CFPB's real paging behavior, so the tests cover keyset pagination, stalled-cursor detection, truncation, idempotency, change detection, and failure handling without network access.

### Configuration

All settings come from environment variables, with defaults in `config.py`: `CFPB_DB_PATH`, `CFPB_LOOKBACK_DAYS`, `CFPB_BACKFILL_START`, `CFPB_PAGE_SIZE`, and others.

## Phase 2: Transformation (dbt)

```
raw.complaints ──▶ staging.stg_complaints ──▶ marts.dim_*  ──▶ marts.fct_complaints ──▶ marts.mart_company_monthly
   (JSON)            (typed, cleaned view)      (5 dims)         (incremental, contract)
                                          └──▶ marts.complaint_narratives (restricted)
reference.us_states (seed) ─────────────────────┘
```

### Star schema

```mermaid
erDiagram
    fct_complaints }o--|| dim_date : date_received_key
    fct_complaints }o--|| dim_company : company_key
    fct_complaints }o--|| dim_product : product_key
    fct_complaints }o--|| dim_issue : issue_key
    fct_complaints }o--|| dim_state : state_code
    fct_complaints ||--o| complaint_narratives : complaint_id
```

### Design decisions

1. **Staging does only typing and cleanup.** The CFPB data uses `''`, `"None"`, and `"N/A"` as placeholders; one macro (`clean_text`) turns all of them into real NULLs, so every downstream model handles missing values the same way.
2. **Deterministic surrogate keys.** Dimension keys are an md5 of the natural key, so the fact and dimension tables agree on keys without a lookup join, and keys stay stable across rebuilds.
3. **No NULL foreign keys.** Unrecognized or missing state codes map to an `UNK` member in the dimension, so joins never silently drop complaints.
4. **Incremental fact table.** After the first build, `fct_complaints` reprocesses only complaints whose raw record changed (`last_updated_at` > what's already loaded), using delete+insert on `complaint_id`.
5. **Enforced data contract.** `fct_complaints` declares every column's name and type. If an upstream change alters the shape, the build fails instead of quietly breaking dashboards.
6. **Narratives kept separate.** Free text can contain personal information that CFPB's scrubbing missed, so it lives in `complaint_narratives`, which can be access-restricted while the fact table stays broadly usable. Tagged in dbt metadata (`contains_pii`, `access_tier`). (Since CFPB stopped publishing narratives on 2026-08-14 this table is empty on live data; Phase 6 works from the archive instead.)
7. **Tests are tiered by severity.**
   - **Error (blocks the build):** primary keys unique and not null, every foreign key resolves, no future dates, and a reconciliation test that raw and fact row counts match.
   - **Warn (alerts but doesn't block):** values CFPB might legitimately add later, such as a new `company_response` category or an unrecognized state code.
   - Failing rows are stored in the `test_failures` schema for debugging.
8. **Unit test for cleaning logic.** A dbt unit test feeds a hand-written messy record through `stg_complaints` and checks the exact output.

### Example query

```sql
-- Which companies' complaint volume grew most month over month?
SELECT company_name, month_start, complaints,
       complaints - lag(complaints) OVER (PARTITION BY company_key ORDER BY month_start) AS change
FROM marts.mart_company_monthly
ORDER BY change DESC NULLS LAST
LIMIT 10;
```

## Phase 3: Orchestration (Dagster)

```
raw/complaints ──▶ staging/stg_complaints ──▶ marts/* (9 dbt assets, 41 asset checks)
 (Python asset)          ▲
reference/us_states ─────┘ (seed)

job: daily_refresh (all assets)  ·  schedule: 06:00 America/New_York
```

![Dagster asset graph: ingestion feeds the dbt staging, dimension, fact, and mart models](docs/dagster-asset-graph.png)

**First real run (2026-11-19):** `daily_refresh` pulled 711,230 complaints across 33 days (Oct 18 to Nov 19) in 26 minutes, with 0 truncated days and every day's count matching the API's reported total. It inserted 371,376 new complaints and updated 27,534 that had changed since the last load, bringing the warehouse to 1,130,506. `dbt build` then passed all 56 nodes in 30 s. Rerunning an already-loaded day fetched 28,450 records and changed nothing.

Code lives in `src/cfpb_platform/orchestration/`:

- **`assets.py`**: `raw/complaints` wraps `run_ingest`, and `@dbt_assets` turns every dbt seed and model into a Dagster asset.
- **`resources.py`**: the DuckDB warehouse and the CFPB API client, as swappable resources.
- **`definitions.py`**: the `daily_refresh` job, its schedule, and the resource wiring.

### Running it

```bash
dagster dev                                       # from the repo root
```

- **Materialize all** in the asset graph, or launch `daily_refresh` from Jobs, runs ingestion then `dbt build`.
- **Backfills:** to load a specific window, launch `raw/complaints` with run config `{"ops": {"raw__complaints": {"config": {"start": "2026-10-01", "end": "2026-10-07"}}}}`.
- The schedule ships **stopped**, so a plain `dagster dev` never calls the API on its own.

### Running it daily (macOS)

The schedule fires only while a Dagster daemon is running. `scripts/dagster_daemon.sh` installs two LaunchAgents, which start at login and are restarted if they die: a persistent code server on `127.0.0.1:4266`, and the daemon, which reads `dagster_workspace.yaml` to find it. `install` also turns the schedule on:

```bash
conda activate cfpb
scripts/dagster_daemon.sh install      # load both agents and start daily_refresh_schedule
scripts/dagster_daemon.sh status       # agent states, schedule state, last log lines
scripts/dagster_daemon.sh reload       # restart the code server after changing pipeline code
scripts/dagster_daemon.sh uninstall    # stop the schedule and remove both agents
```

- With the agents installed, open the UI with `DAGSTER_HOME=$PWD/.dagster dagster-webserver -w dagster_workspace.yaml` rather than `dagster dev`, which would start a second daemon.
- The code server loads the code once, so run `reload` after editing anything under `src/` or `transform/`.
- Logs are `logs/dagster-daemon.log` and `logs/dagster-code-server.log`.
- If the Mac is asleep at 06:00 ET, the tick fires on wake. Nothing is lost, because each run loads from the watermark up to yesterday.

### Design decisions

1. **Ingestion and dbt are one lineage graph.** The ingestion asset's key is `raw/complaints`, the same key dagster-dbt gives the dbt source `raw.complaints`, so every complaint-derived model is drawn downstream of the API pull. A failed ingestion stops dbt from running on stale data.
2. **dbt tests are asset checks.** `dbt build` runs inside Dagster, so each model's tests run right after it builds, and error-severity failures stop downstream models. Results show on each asset's page.
3. **Two layers of retries.** The HTTP client retries single requests with backoff. On top of that, a Dagster `RetryPolicy` (3 tries, exponential from 60 s) reruns the whole ingestion step, for example if the API is down for several minutes. That's safe because loads are idempotent and a failed run never advances the watermark.
4. **One warehouse path for both tools.** The ingestion code resolves `CFPB_DB_PATH` from the current directory, while dbt's profile resolves it from `transform/`. The Dagster definitions resolve it once to an absolute path and pass it to both, so they always write the same file.
5. **Ingestion logs show up in the run.** The per-day lines from `run_ingest` (`2026-11-10: fetched=28450 inserted=0 updated=0`) are forwarded to Dagster's run log, so progress is visible in the UI during a long backfill.
6. **DuckDB's single-writer lock is respected.** The ingestion asset closes its connection before the dbt step starts, so the dbt subprocess can open the file.
7. **Tested offline.** `tests/test_orchestration.py` runs the real `daily_refresh` assets end to end against a fake API and a temporary warehouse: ingestion, all 9 models, and all dbt tests. It also checks that a rerun inserts nothing.
8. **Dependency pins.** dbt-core 1.11 needs protobuf 6, but the newest `grpcio-health-checking` (a Dagster dependency) needs protobuf 7. `pyproject.toml` pins `protobuf<7` and `grpcio-health-checking<1.76` so both import cleanly.
9. **The daemon runs as a service, not inside `dagster dev`.** A schedule is only as reliable as the process that ticks it. A LaunchAgent keeps the daemon up across logins and crashes without needing a terminal open. The schedule's on/off state lives in the Dagster instance (`.dagster/`), not in code, so the tests and a fresh checkout still start with it off.
10. **One long-running code server instead of one per minute.** By default the daemon starts a fresh gRPC code server every 60 seconds and lets the old one time out. On a laptop that fails during macOS Power Nap: the Mac wakes for a few seconds, the daemon starts a server, and the Mac sleeps again before the server is up. Each of the 10 `DagsterUserCodeUnreachableError` bursts in the daemon log lined up to the second with a `DarkWake` in `pmset -g log`. A separate code-server agent that stays up removes that race and the ~1,400 shutdown warnings it caused, at the cost of a `reload` step after code changes. The server is a plain `dagster api grpc` process rather than `dagster code-server start`. The latter is a proxy that runs the real server as a child, and that child exits after 30 s without a heartbeat. The first wake from hibernate tripped this: the child shut down one second after the wake, the proxy kept running without respawning it, and the 03:00 run was skipped. `api grpc` has no heartbeat by default. If it does exit, launchd's KeepAlive restarts it, which took 3 s when tested with `kill -9`. The scheduler then runs any tick it missed.

## Phase 4: Data quality gates

```
raw/complaints ──▶ [no_truncated_days ✋] [days_match_reported_totals ✋] [fresh ⚠] ──▶ dbt build
                    ✋ blocking: on failure, every dbt model in the run is skipped
                    ⚠ warning only
```

Three Dagster asset checks on `raw/complaints` run after every load and before dbt. They live in `src/cfpb_platform/orchestration/checks.py`.

| Check | Fails when | Effect |
|---|---|---|
| `no_truncated_days` | a day in this load hit `max_records_per_day` and stopped early | blocks dbt |
| `days_match_reported_totals` | a day's fetched count differs from the API's reported total | blocks dbt |
| `fresh` | the newest `date_received` is more than 3 days old | warning |

**First real run (2026-11-25):** the load re-fetched 15 days in 167 s, and all three checks passed in under a second (0 truncated days, 15 of 15 days matching, newest complaint 1 day old). `dbt build` then ran in 53 s.

### Design decisions

1. **The gate sits between the raw load and the marts, not inside ingestion.** Ingestion still writes the raw rows, so nothing fetched is lost, and the next run's lookback re-pulls the bad days anyway. Only the models are held back. A failed check skips every dbt model, so the marts keep the last good build instead of mixing partial days into monthly totals.
2. **The checks read what the load recorded, not the API.** Each day's fetched count, reported total, and truncation flag are already in `meta.ingest_day_log`. The check finds this load's rows through the `run_id` stored in the latest `raw/complaints` materialization, so it costs one query and no API calls.
3. **Count mismatches used to be a log line.** The client already noticed when a day's records differed from the reported total, but it only warned. Now the run stops on it, and the mismatched days and both counts appear in the check's metadata.
4. **Freshness warns instead of blocking.** Stale data is still correct data, and blocking dbt would leave the marts just as stale. The 3-day limit covers CFPB's usual 1-day publishing lag plus a weekend. In the six daily runs from 11-20 to 11-25 the lag was 0 to 1 days.
5. **Thresholds are set from real loads.** Across all 162 loaded days, no day was truncated and none had a count mismatch, so requiring exact equality doesn't produce false failures.
6. **The tests prove the gate actually blocks.** `tests/test_orchestration.py` runs the full pipeline three more ways: with a low per-day cap (truncated days), with a fake API that over-reports one day by 1, and with 6-day-old data. The first two must fail with the raw rows written and no `marts` schema created. The stale run must still build everything. With `blocking=False`, both blocking tests fail.

## Phase 5: CI (GitHub Actions)

`.github/workflows/ci.yml` runs on every push to `main` and on every pull request. No job touches the network beyond installing packages.

| Job | Steps |
|---|---|
| `pytest (Python 3.10, 3.12)` | `dagster definitions validate`, then all 109 tests (one, needing the real warehouse, is skipped), including the Dagster end-to-end and quality-gate runs against the fake API |
| `dbt build on synthetic data` | load 5,000 synthetic complaints → `dbt build` → reload the same IDs with changed content → `dbt build` again |

### Design decisions

1. **Offline by design.** The CFPB API is slow (a day of data can take minutes) and isn't reachable from every network, and CI shouldn't depend on a third party being up. The tests use a fake API that mimics the real paging, and the dbt job uses `cfpb_platform.sample_data`, which produces the same kinds of mess the real data has.
2. **Two dbt builds.** The first builds every table from scratch. The second runs after every complaint has changed, so `fct_complaints` takes its incremental delete+insert path. A bug there would otherwise show up only on the live warehouse.
3. **Python 3.10 and 3.12.** `pyproject.toml` claims `>=3.10`, so CI tests the oldest supported version alongside the one used locally.
4. **Definitions are validated separately.** `dagster definitions validate` loads the code location the way the daemon does, so an import or wiring error fails with a clear message instead of as a test error.
5. **Fresh clone, fresh manifest.** CI has no `transform/target/`, so the asset module has to build the dbt manifest itself. That's the path a new contributor takes.

## Phase 6: Narrative classification (Claude) with a baseline

The question: given only the consumer's own words, can a model pick the **product** and **issue** the consumer chose on the CFPB form, and spot personal information the CFPB's `XXXX` scrubbing missed? CFPB's labels are the ground truth.

**Data.** CFPB stopped publishing complaint narratives on 2026-08-14; the live API, CSV export and bulk file no longer have the field. Narratives published before then are in CFPB's [narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/) (FOIA Reading Room), as monthly zip files. This phase uses the July 2026 export: 672,036 complaints, 10,002 with a narrative, 11 products, 118 product/issue pairs. Put the zip files in `data/archive/` (gitignored); more months can be added the same way.

```
archive/narratives -> ml/narrative_split -> ml/narrative_baseline_predictions -> ml/narrative_eval
                                         -> ml/narrative_llm_predictions      ->
```

| Asset | What it does |
|---|---|
| `archive/narratives` | Loads every zip in `data/archive/`, keeping rows with a narrative |
| `ml/narrative_split` | Seeded train/test split, stratified by product (999 test, 9,003 train) |
| `ml/narrative_baseline_predictions` | TF-IDF + logistic regression trained on the train split |
| `ml/narrative_llm_predictions` | Claude labels each test narrative: product, issue, leftover PII types |
| `ml/narrative_eval` | Accuracy, macro-F1, per-class F1 and a product confusion matrix per classifier (`ml.narrative_eval`, `ml.narrative_confusion`) |

### Results (test split, 999 narratives)

| Classifier | Product accuracy | Product macro-F1 | Issue accuracy | Issue macro-F1 | Cost |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.799 | 0.667 | 0.499 | 0.232 | $0 |
| Claude Opus 5.5 (effort `low`), prompt v1 (zero-shot) | 0.788 | 0.777 | 0.470 | **0.386** | $3.83 |
| Claude Opus 5.5 (effort `low`), prompt v2 (+ one collections hint) | **0.834** | **0.797** | 0.480 | 0.377 | $3.72 |

Issue is scored as the (product, issue) pair, since CFPB reuses issue names across products. All 1,998 Claude calls on the test split succeeded: no refusals, no fallbacks, no errors. With the system prompt cached, a call costs about $0.003; the first wave of parallel calls pays about $0.02 each to write the cache.

**What the numbers say.**
- **v1 was better on most classes, but worse on accuracy.** Zero-shot Claude had higher F1 on 9 of 11 products, and the gap was widest on the small ones (prepaid card 0.70 vs 0.14, debt or credit management 0.62 vs 0.20). So its macro-F1 was 0.11 higher on product and 0.15 higher on issue. But the baseline still won on raw accuracy.
- **Nearly all of v1's lost accuracy came from one ambiguity.** v1 labeled 90 of the 273 debt-collection complaints as credit reporting. These narratives typically dispute a collection account *on a credit report*. Claude read them as credit-report disputes, but in this archive 95% of such training narratives were filed under debt collection.
- **v2 adds one paragraph to the prompt saying how these get filed, and that fixed most of it.**
  - The prompt change was judged on a validation sample of the *training* split: 80 debt collection, 80 credit reporting, and 10 per other product, none of them in the test set.
  - On that sample, debt-collection product accuracy rose from 0.66 to 0.86. Credit reporting moved from 0.98 to 0.95 (two narratives), and the other products changed by one narrative.
  - On the test split, debt collection labeled as credit reporting fell from 90 to 40, and product accuracy rose to 0.834, now ahead of the baseline.
  - Every other product's F1 stayed within 0.015 of v1.
- **Issue accuracy is still the baseline's.** With 118 product/issue pairs, many of them near-synonyms, the baseline (0.499) still edges out Claude (0.480). Claude's issue macro-F1 is far higher (0.38 vs 0.23), so it is much better on the rare issues and slightly worse on the common ones the baseline learned from frequency.
- **The PII flag found almost nothing, because there was almost nothing to find.**
  - On the test split, v1 flagged 2 of 999 narratives and v2 flagged 3.
  - Both prompts flagged the same two as "other". Each names a small business that could identify the consumer.
  - v2's third flag is a false positive: it read "Sam's Club" as a person's name.
  - On the validation sample, both prompts caught a real miss by CFPB's scrubbing. A support agent's first name was left in, while the same narrative redacts another agent's name as XXXX.
  - A regex scan of all 999 for emails, phone numbers, SSNs, long account numbers and street addresses found no matches (names can't be found that way).
  - CFPB's scrubbing held on this sample, so the flag would matter more on unscrubbed text, for example at intake.

### Running it

The `narrative_eval` job runs all five assets. It's manual only and not part of `daily_refresh`.

```bash
export ANTHROPIC_API_KEY=...        # only the Claude step needs it
dagster job execute -m cfpb_platform.orchestration.definitions -j narrative_eval
```

To try the Claude step cheaply first, launch `ml/narrative_llm_predictions` from the UI with config `{"limit": 20}`. The model, effort, prompt variant, cost cap and parallelism are settings on the `narrative_llm` resource (default: `claude-opus-5-5`, `low`, `v2`, $10, 8 workers).

To try a prompt change, add a variant to `PROMPT_HINTS` in `narratives/classifier.py`. Then label the validation sample with each variant and compare them there, not on the test split:

```bash
dagster asset materialize -m cfpb_platform.orchestration.definitions --select ml/narrative_llm_predictions \
  --config-json '{"ops":{"ml__narrative_llm_predictions":{"config":{"split":"val"}}},"resources":{"narrative_llm":{"config":{"prompt":"v2"}}}}'
```

### Design decisions

1. **A fixed test split, stratified by product.** A seeded hash of the complaint ID picks the test rows, so reruns and other models are scored on the same 999 narratives. Small products still get at least one test row.
2. **A baseline first.** A TF-IDF + logistic regression model trained on the other 9,003 narratives sets the bar. An LLM that can't beat a free model trained on the same data isn't worth its cost.
3. **Structured output with the label list as an enum.** Claude's answer is restricted to CFPB's own products, issues and a fixed set of PII types, so every answer parses and no answer invents a label. Calls that fail (refusal, API error) count as wrong rather than being dropped, so a classifier can't raise its score by skipping hard cases.
4. **The label list sits in a cached system prompt.** The instructions and all 118 labels are identical on every call and marked for prompt caching, so each call pays full price only for the narrative.
5. **A hard cost cap and resumable runs.** Predictions are saved after every wave of parallel calls, keyed by complaint, model and a hash of the prompt. A run stops before it would pass the cap, and the next run continues where it stopped. Changing the prompt or label set changes the hash, so old and new predictions are never mixed.
6. **No database lock during API calls.** DuckDB allows one writer at a time. The Claude step reads its inputs, closes the file, and reopens it only briefly to save each wave, so a long run doesn't block the daily ingestion. In the other direction, every warehouse connection waits up to 5 minutes for another writer to let go before failing with a clear message. This was added after a validation run collided with the 03:00 `daily_refresh`.
7. **Refusals are handled, not hidden.** On Opus the request opts into Anthropic's server-side fallback, so a safety refusal is retried on another model. The model that actually answered is recorded and priced.
8. **PII flags have no ground truth.** CFPB doesn't label leftover personal information, so the eval reports how often flags fire and by type; flagged narratives get a manual spot check.
9. **Offline tests.** The tests and CI use a keyword classifier in place of Claude, and a fake client to check the exact request (cached system prompt, enum schema, fallback) and response handling (parsing, refusals, pricing). No test calls the API.
10. **Prompt changes are tuned on training data, not on the test set.** The v2 hint came from an error pattern on the test split, but whether it worked was decided on a separate validation sample drawn from training data. The test split was then scored once with the winning prompt. v1's test scores stay in the table, so the improvement can be checked.
11. **The archive may be a sample.** July 2026 has exactly 10,002 narratives (1.5% of complaints), and credit reporting, the largest product overall, has only 463 of them. Results describe this archive, not all complaints.

## Phase 7: Spike detection on daily complaint volume

The question: on which days did a company, a product or the whole database get unusually many complaints? Data: 14 months of complaints (2025-10-01 → 2026-11-30, 8.4M rows), counted per day for every company × product pair, plus a rollup per product and one for the total.

```
raw/complaints -> anomaly/lag_curve -> anomaly/series_scope -> anomaly/flags      (daily_refresh)
                                                            -> anomaly/eval       (manual anomaly_eval job)
```

| Asset | What it does |
|---|---|
| `anomaly/lag_curve` | How complete a day's count is at each age, from the totals every run records (`anomaly.lag_curve`) |
| `anomaly/series_scope` | Which series get scored, and the reason for each one that doesn't (`anomaly.series_scope`) |
| `anomaly/flags` | Scores each settled day and writes spike flags with severity (`anomaly.flags`) |
| `anomaly/eval` | Injects synthetic spikes and measures each method's recall at a fixed false-positive rate (`anomaly.eval`) |

The check `no_new_high_severity_anomalies` on `anomaly/flags` warns when a run adds high-severity flags. It never fails the run, because a spike is news, not a broken load.

### Step 1: wait for each day to settle

CFPB keeps adding complaints to a day for about two weeks after it ends, so the newest days always look low. Every daily run re-pulls recent days and records the API's total for each one, so each day is seen at several ages. Completeness at age *k* is the count seen at age *k* divided by the count seen at the oldest age.

| Age (days) | 3 | 5 | 7 | 10 | 13 | 14 | 15 | 16 | 17+ |
|---|---|---|---|---|---|---|---|---|---|
| Median completeness | 0.61 | 0.59 | 0.74 | 0.83 | 0.87 | 0.91 | 0.99 | 1.00 | 1.00 |
| Days observed | 1 | 3 | 6 | 9 | 12 | 11 | 12 | 5 | 3 |

A day is scored only once it is **15 days old**. The rule picks the first age where every well-measured age (at least 3 days observed) has median completeness ≥ 0.95, clamped to 7–28 days. There isn't enough history yet for that, so it falls back to 15; the curve will settle the number by itself as more runs are logged. Correcting recent days for the lag (nowcasting) was left out of scope.

The same curve changed Phase 1: the daily re-pull went from 14 to 21 days, because with 14 a day stopped being updated at 96–98% of its final count.

### Step 2: choose what to score

Only company × product series averaging **at least 5 complaints a day** over the last 6 months are scored, plus the product and total rollups. A series also needs 84 days of history and at least one complaint in the last 28 days. That gives 84 company × product series, 11 products and the total. Every series that is left out is listed in `anomaly.series_scope` with its reason.

| Min complaints/day | Company × product series scored | Share of all complaints | Share without the 3 credit bureaus |
|---|---|---|---|
| 1 | 311 | 97.6% | 79.7% |
| 2 | 189 | 96.6% | 71.4% |
| 3 | 141 | 96.0% | 65.8% |
| **5** | **84** | **94.7%** | **55.9%** |
| 10 | 44 | 93.2% | 42.6% |
| 20 | 21 | 91.3% | 30.3% |

The three bureaus file most complaints, so the last column is the fairer view of coverage. The cutoff of 5 comes from the evaluation below: it is the lowest volume where a tripled day is caught more often than not.

### Step 3: score each day against its own history

Two baselines, both one step ahead (a day's expected value uses only earlier days):

- **`robust_z` (used):** expected = median of the same weekday over the previous 8 weeks. Scale = 1.4826 × MAD of those values, floored at √expected, the Poisson noise. Without the floor a quiet series with MAD 0 would score a jump from 2 to 4 as infinite.
- **`stl`:** a robust STL decomposition of log counts over the previous 84 days, forecasting the next day from the trend and the weekly pattern. Its z is on the log scale.

Only spikes are flagged, never drops. Severity needs both a z-score and a minimum excess, so a quiet series can't raise a high flag on a handful of extra complaints:

| Severity | `robust_z` | `stl` | Extra complaints |
|---|---|---|---|
| medium | z ≥ 4.6 | z ≥ 4.1 | ≥ 3 |
| high | z ≥ 7.5 | z ≥ 8.9 | ≥ 10 |

### Evaluation: synthetic spikes

Real spikes have no labels, so the `anomaly_eval` job makes some. Into the settled history of every series averaging at least 2 a day (about 200 series), it injects spikes of ×1.5, ×2, ×3 and ×5 the day's normal level, lasting 1, 3 or 7 days and spaced 91 days apart. Each method's threshold is set to give the same false-positive rate on the days without an injection, and the methods are compared on recall. The thresholds above come from this: medium at a 0.5% false-positive rate, high at 0.1%.

At a 0.5% false-positive rate:

| Injected spike | `robust_z` recall | `stl` recall | `robust_z` precision |
|---|---|---|---|
| ×2, 1 day | 0.18 | 0.11 | 0.26 |
| ×3, 1 day | 0.52 | 0.21 | 0.51 |
| ×5, 1 day | 0.83 | 0.36 | 0.63 |
| ×3, 3 days | 0.50 (event 0.77) | 0.19 (event 0.26) | 0.77 |
| ×3, 7 days | 0.51 (event 0.92) | 0.10 (event 0.28) | 0.90 |

*Event recall: the share of injected spikes with at least one day flagged.*

×3 for 1 day, by series volume:

| Complaints/day | 2–5 | 5–20 | 20–100 | 100–1,000 | 1,000+ |
|---|---|---|---|---|---|
| `robust_z` recall | 0.29 | 0.67 | 0.92 | 1.00 | 1.00 |
| `stl` recall | 0.00 | 0.22 | 0.86 | 1.00 | 1.00 |

At the high threshold (0.1% false positives), `robust_z` catches 0.21 of ×3 one-day spikes and 0.64 of ×5 ones, with precision 0.67 and 0.86.

**What the numbers say.**
- **`robust_z` wins at every size and duration.** STL keeps up only above about 20 complaints a day. On longer spikes it gets worse, because the spike leaks into its trend and raises the expected value.
- **Volume decides what can be detected.** Below 5 a day, a tripled day is caught less than a third of the time, which is why scoring starts at 5.
- **Precision is a lower bound.** "False positives" are flags on days with no injection, and some of those days hold real spikes.

### What it found

185 flags (38 high) on 57 series, from 2025-10 to 2026-11. The biggest events, each checked against the CFPB API's count for that day:

| Series | Dates | Flagged days (high) | Max z | Complaints vs expected |
|---|---|---|---|---|
| Experian, credit reporting | 2026-10-08 → 10-28 | 19 (11) | 31.9 | ×1.46 |
| CBC Companies, credit reporting | 2026-01-20 → 02-03 | 12 (9) | 13.2 | ×2.99 |
| All complaints | 2026-10-17 → 10-20 | 2 (1) | 14.6 | ×1.17 |
| Bread Financial, debt collection | 2026-06-07 | 1 (1) | 13.0 | 23 vs 3 |
| CL Holdings, debt collection | 2026-02-02 | 1 (1) | 10.8 | ×2.5 |
| All complaints, credit reporting and all three bureaus | 2025-11-15 | 1 each | 8.5–8.8 | ×1.39 |

- **Experian, October 2026:** a real step up from about 8k to 10–12k complaints a day, and its share of all complaints went from 0.29 to 0.37. It is flagged for three weeks, until the 8-week median catches up. A level shift always produces a run of flags like this.
- **CBC Companies, January 2026:** a level shift from 50–115 a day to 250–390 on weekdays, lasting into February.
- **2025-11-15:** a Saturday when the total, credit reporting, all three bureaus and LexisNexis spiked together (11.4k complaints against 8.2k expected). It isn't a holiday, and it looks system-wide.
- **The counts match the API.** 13 probes on these events matched exactly, except one that was off by a single complaint. The spikes are in CFPB's data, not artifacts of the load.

### Running it

The three scoring assets run in `daily_refresh`. The evaluation is a separate manual job (about 7 minutes with 6 workers):

```bash
dagster job execute -m cfpb_platform.orchestration.definitions -j anomaly_eval
```

Its config takes `target_fpr` (default 0.005), `min_mean_per_day` (default 2) and `workers`. To change it from the CLI, pass a YAML file with `--config`; `job execute` has no `--config-json`.

### Design decisions

1. **No Poisson model per series.** Big series are overdispersed: their day-to-day variance is far above the mean, so a Poisson test would flag most days. On tiny series a "significant" result is 2 complaints instead of 0, which says nothing about a company. A volume cutoff plus a robust baseline handles both.
2. **One step ahead, never looking back.** Each day is scored only against earlier days, so a flag means the same thing on the day it is raised as it does later.
3. **Spikes only.** A drop in complaints is usually a reporting gap, not news, and the lag already makes recent days look low.
4. **Methods compared at the same false-positive rate.** The two z-scores are on different scales (STL works on log counts), so a shared threshold would be unfair. Each method gets the threshold that gives 0.5% false positives, and then recall decides.
5. **Flags survive reruns.** `anomaly.flags` is rebuilt on every run, but `first_flagged_at` is kept for flags that already existed, so the warning check fires only on new high-severity flags and stays quiet on the first run.
6. **Removed complaints are marked, not deleted.** CFPB sometimes withdraws complaints after publishing them. Before this phase they stayed in the warehouse, which made 2026-10-06 and 10-07 look like Experian spikes (11.3k and 11.8k in the warehouse against 8.4k in the API). Now, when a day's pull is complete (not truncated, and the fetched count equals the API's total), complaints missing from it get `removed_at` set. Raw keeps every record, a complaint that comes back is restored, and `stg_complaints` filters removed ones out. A guard refuses to mark more than 20% of a day (and more than 50 rows), so an API glitch can't wipe a day. A one-time re-pull of 2026-10-01 → 11-08 marked 29,992 complaints and removed the false Experian flags.
7. **Tested offline.** `tests/test_anomalies.py` covers both baselines, the lag rule, the scope rules, severity, the synthetic injection and a parallel-determinism check. `tests/test_orchestration.py` checks that removed complaints leave the marts.

## Phase 8: Public dashboard

**Live:** https://cfpb-complaints-platform.streamlit.app/ (Streamlit Community Cloud; if it has been idle it shows a wake-up button and takes about 30 seconds to start)

![Dashboard overview](docs/dashboard-overview.png)

Six read-only pages, refreshed once a day after `daily_refresh`:

| Page | What it shows |
|---|---|
| Overview | What the project does, the data flow, one line per phase |
| Pipeline health | Run durations, fetched vs reported per day, every check result per run, complaints CFPB removed (the Experian October 2026 story) |
| Complaint trends | Daily volume, top companies, company responses and timeliness, states |
| Anomalies | All 185 flags, filterable; any series' observed vs expected count with flags marked and the newest 15 days shaded as still arriving |
| Anomaly evaluation | robust z vs STL recall at both calibrated false-positive rates, recall by volume, the lag curve, coverage |
| Narrative classifier | Baseline vs Claude v1 vs v2, F1 by product, confusion matrices, the debt-collection prompt change, and a browser over 996 test narratives |

![Dashboard walkthrough](docs/dashboard-walkthrough.gif)

### How the data gets there

```
daily_refresh: ... -> anomaly/flags -> dashboard/export -> dashboard/publish -> GitHub Release "dashboard-data"
                                                                                        |
                                                   Streamlit app (dashboard/app.py) <---+  downloads once an hour
```

| Asset | What it does |
|---|---|
| `dashboard/export` | Reads the warehouse read-only and writes 17 Parquet tables, `manifest.json` (schema version, data as-of time, row counts, sha256) and `dashboard.zip` (about 0.9 MB) to `data/dashboard/current` |
| `dashboard/publish` | Uploads `dashboard.zip` and `manifest.json` to the `dashboard-data` release with `gh release upload --clobber`; its check `dashboard_published` warns, never fails |

The app (`dashboard/`, with its own `requirements.txt`) downloads the zip, checks the schema version and every table's row count, and caches it for an hour. If anything goes wrong it shows a small sample bundled with the app (`dashboard/snapshot/dashboard.zip`), under a banner that says why.

### Running it

```bash
streamlit run dashboard/app.py                                        # live data from the release
DASHBOARD_DATA=snapshot streamlit run dashboard/app.py                # the bundled sample, offline
DASHBOARD_DATA=data/dashboard/current/dashboard.zip streamlit run dashboard/app.py   # a local export
python -m cfpb_platform.dashboard.export --snapshot                   # refresh the bundled sample
```

### Design decisions

1. **The app never opens the warehouse.** DuckDB allows one writer, and the warehouse lives on a laptop. A daily export of pre-aggregated tables keeps the app fast, read-only and independent of whether that laptop is on.
2. **A GitHub Release, not a commit.** Uploading with `--clobber` replaces the files in place, so nothing grows the git history, and the download URL is public, so the app needs no secrets.
3. **One zip, built in a temp folder and renamed into place.** A visitor can never get a new manifest with old tables, and a failed export leaves the previous bundle whole.
4. **Publishing can't break the pipeline.** It retries three times (30, 60, 120 s), checks the uploaded sizes, and then gives up with a warning. The app keeps serving the last good bundle and says how old it is.
5. **A declared schema per table.** Every query is cast to it, and a table whose sources don't exist yet is written empty with the same columns, so the app can rely on the shape. `schema_version` guards against the app and the data drifting apart.
6. **Privacy.** No ZIP codes or raw JSON are exported, and the most detailed geography is the state. The only per-complaint rows are the classifier's test narratives, with the fields CFPB itself publishes for each one (ID, date, company, state); the three narratives the PII flag caught are left out.
7. **Tested offline.** Tests check every table's schema and the manifest, the atomic swap, publishing with a fake `gh` (retries, give-up, missing binary), the app's fallbacks (timeout, 404, corrupt zip, schema mismatch), and that every page renders on the bundled sample. One more test, skipped in CI, checks the export against known warehouse values: 185 flags (38 high), 11,362 complaints on 2025-11-15, Experian's 8,432 on 2026-10-06, and v2's 0.834 product accuracy.
