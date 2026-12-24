# Blindfold

**Agents that keep a multi-platform ETL healthy without ever seeing a row.**

Free to run: the agents can be an open-weight model on your own laptop, or no model at all.

![The Blindfold dashboard at hour 7 of the demo: five sources flow through bronze and silver tables into three Snowflake marts; below, the queue for humans and the list of agent episodes](docs/screenshots/dashboard.png)

*Hour 7 of the demo, with the agents played by `qwen3.6:35b`, an open-weight model running locally through
Ollama. Six breakages are fixed; the seventh (order amounts suddenly in cents) has just held `silver.orders` and
its episode is running. API cost: $0.00.*

Blindfold runs a small but realistic data platform on your laptop. Postgres, Snowflake, a Databricks-style
Delta lakehouse and a CSV landing zone feed a bronze → silver → gold (medallion) pipeline. When something breaks
(a renamed column, amounts suddenly in cents, emails leaking into free text, a supplier switching date formats,
someone hand-editing a warehouse table), an event fires and an agent handles it.

The agents work blindfolded. They never get rows. They act through a fixed catalog of typed, audited operations
that return metadata: schemas, counts, check results, metric history, Delta versions, and privacy-preserving
profiles (null rates, ranges, pattern classes such as "looks like an email" or "day-first slash date"). From that
alone they diagnose the problem, dry-run a fix, and publish a new version of the pipeline definition. Anything
that would loosen a guarantee is parked for a human instead.

![Terminal output of the demo for hours 5 and 6: four events, each handed to an agent and resolved](docs/screenshots/demo.png)

*`blindfold demo`, hours 5 and 6 of the same run. Each paragraph is the model's own closing note for the episode.*

Take the last one. A supplier switches its CSV timestamps to `DD/MM/YYYY HH:MM`. On 1 December the date part,
`01/12/2026`, is ambiguous: both parts are ≤ 12. The steward never sees the value. This is everything it was shown
about the column (copied from that episode's transcript):

```json
{"listed_at": {"type": "string", "null_pct": 0.0, "distinct": 1, "length": {"min": 16, "max": 16, "avg": 16.0},
  "patterns": {"slash_date": 1.0},
  "slash_date_evidence": {"first_part_gt_12": 0, "second_part_gt_12": 0, "has_time": true,
    "read_day_first":   {"min": "2026-12-01T00:00:00", "max": "2026-12-01T00:00:00", "unparseable": 0},
    "read_month_first": {"min": "2026-01-12T00:00:00", "max": "2026-01-12T00:00:00", "unparseable": 0}},
  "domain_withheld": "values look like dates, numbers or identifiers"}}
```

Read day-first, the dates land on 2026‑12‑01, the simulation's today. Read month-first, they land on 2026‑01‑12.
The Quality Steward added the day-first format `%d/%m/%Y %H:%M` to the parsing rule, dry-ran the change against
the held batch (nothing quarantined), published it as transform v2 with its reason, and retried the batch.
Eight operations, no rows.

## Quick start

You need Python 3.12, [uv](https://docs.astral.sh/uv/), and the Postgres server binaries (`initdb`, `pg_ctl`).

```bash
brew install postgresql@17
```

```bash
uv sync
```

```bash
uv run blindfold demo --fresh
```

```bash
uv run blindfold dashboard
```

`demo` seeds the sources and runs the initial load. It then plays 13 simulated hours: three quiet ones, then a
dozen kinds of breakage. At the end it plays the human, approves what the agents parked, and prints what changed.
The dashboard is at http://127.0.0.1:8700. It shows the pipeline map, live events, every agent transcript,
versioned spec diffs, and approve/reject buttons.

That is all you need. With nothing else installed the agents are the built-in rule engine, and the whole story
takes about a minute and a half. To have a language model play them, read on.

Blindfold starts **its own** Postgres cluster under `.blindfold/postgres` on `127.0.0.1:55432`, listening on TCP
only. It never touches another Postgres server on your machine. If you prefer Docker, see
[Configuration](#configuration). Use `uv run blindfold …` (or `.venv/bin/blindfold`) rather than a bare `python`,
so the project's virtualenv is used.

### Which model plays the agents

Three engines share the same operations, policies, budgets and audit trail. Only the decision-making differs.

| Engine | Flag | Cost | What it is |
|---|---|---|---|
| Local model through [Ollama](https://ollama.com) | `--agent ollama` | free | Any open-weight model with tool calling, on your machine. Default: `qwen3.6:35b`. |
| Rule engine | `--agent heuristic` | free | Deterministic playbooks for the chaos catalog below. No model, no network. |
| Claude | `--agent claude` | paid API | `claude-opus-5-5`. Never chosen automatically. |

The default is `--agent auto`: the local model when Ollama is reachable, the model is pulled and it supports tool
calling; otherwise the rule engine, with a line saying why. `auto` never picks a paid API.

**Free and local.** Install Ollama, then:

```bash
ollama pull qwen3.6:35b
```

```bash
uv run blindfold demo --fresh --agent ollama
```

`qwen3.6:35b` (35.5B parameters, Q4_K_M, Apache 2.0) is a 22.6 GB download and took about 22 GB of memory at the
default 32k context. On a smaller machine pick any model that `ollama show MODEL` lists with the `tools`
capability:

```bash
uv run blindfold demo --fresh --agent ollama --model qwen3:4b-instruct
```

Nothing leaves the machine. The transcript of every episode shows the model's thinking, each operation it called
and the token counts.

**What was measured.** All on one laptop (Apple M3 Max, 36 GB, Ollama 0.40.3):

| When | Agents | Covered | Result |
|---|---|---|---|
| 9 Dec 2026 | `qwen3.6:35b` | the whole story, played by a test script with the demo's timeline | 556 s end to end. 15 episodes: 11 resolved by the model, 3 escalated to a human (two approval requests, one freshness incident), 1 lost to a malformed tool call. 17–82 s of model time per episode. |
| 23 Dec 2026 | `qwen3.6:35b` | hours 1–6, then stopped by hand | 6 episodes, all resolved, 5–6 turns and 6–8 operations each. 57–148 s of model time per episode, with the laptop under load from other programs. The screenshots of the model at work are from this run. |
| 9 Dec 2026 | `qwen3:4b-instruct` | hours 1–5, then stopped by hand | 2–13 s per model turn, but it escalated both schema changes that the 35B model fixed alone. |
| 23 Dec 2026 | rule engine | the whole story | 97 s end to end, including the approvals at the end. 15 episodes, 89 operations; both approval requests executed, no batch left held. |

**Not measured.** There is no complete local-model run of the current code yet. The 9 December run was on an
earlier build; since then the loop sends a malformed tool call back to the model and retries (up to twice), which
is covered by tests but has not fired in a live run. A local model is not deterministic, so the same hour can
come out differently next time. Claude has never been run against the live API from this repository: that engine
is tested with a scripted client only.

**Claude.**

```bash
ant auth login   # or set ANTHROPIC_API_KEY
```

```bash
uv run blindfold demo --fresh --agent claude
```

`ant` is Anthropic's CLI (`brew install anthropics/tap/ant`); `ant auth login` signs in to a Claude Console
account in the browser.

## The platform

| Entity | Source platform | Location | Owner |
|---|---|---|---|
| `customers` | Postgres (operational app DB) | `shop.public.customers` | app |
| `orders` | Postgres | `shop.public.orders` | app |
| `campaign_touches` | Snowflake (CRM) | `CRM.MARKETING.CAMPAIGN_TOUCHES` | marketing |
| `web_events` | Databricks / Delta (raw clickstream) | `lakehouse.raw.web_events` | web |
| `products` | CSV files from a supplier | `landing/products/*.csv` | supplier |

Everything is local. Snowflake is [fakesnow](https://github.com/tekumara/fakesnow), Snowflake SQL on DuckDB
files. Databricks is Delta Lake via [delta-rs](https://delta-io.github.io/delta-rs/), with MERGE, time travel,
restore, Change Data Feed and commit metadata. Postgres is a private cluster. Queries run on DuckDB.

```mermaid
flowchart LR
  PG[(Postgres<br/>customers, orders)] --> X
  SF[(Snowflake CRM<br/>campaign_touches)] --> X
  RAW[(Delta raw<br/>web_events)] --> X
  CSV[/CSV landing<br/>products/] --> X
  X[extract → staged batch<br/>+ contract schema gate] --> B[bronze Δ]
  B --> A{transform rules<br/>+ contract checks<br/>+ anomaly baseline}
  A -->|publish: MERGE upsert| S[silver Δ]
  A -->|rows a rule rejects| Q[quarantine Δ]
  A -->|hold + event| E((events))
  S --> G[(Snowflake gold marts<br/>DAILY_REVENUE · CUSTOMER_360 · PRODUCT_SALES)]
  E --> O[orchestrator] --> AG[agents] --> R[operation registry] --> A
```

**How a batch flows (write-audit-publish):**

1. **Extract.** Each run pulls changes past a watermark into a staged Parquet batch.
2. **Schema gate.** The batch is compared with the entity's **contract** (expected columns and types, column
   mappings, ignored columns). Drift holds the batch (`held_schema`) and emits `schema.drift`.
3. **Bronze.** Rows are appended to Delta with lineage columns `_batch_id`, `_ingested_at` and `_source`.
4. **Audit.** The entity's **transform spec** runs: an ordered list of rules such as `trim`, `cast`,
   `parse_timestamp`, `mask_pii`, `dedupe`, `quarantine_if` and `scale`. Rows a rule rejects go to quarantine with
   a reason. Then the contract's checks run (`not_null`, `unique`, `accepted_values`, `range`, `regex`, `no_pii`),
   along with a quarantine-rate guard and an anomaly baseline (volume, mean shift, null spike). A failure holds
   the batch (`held_quality` / `held_anomaly`) and emits an event.
5. **Publish.** Silver gets a MERGE upsert where the newest row wins. Later batches of a held entity queue behind
   it, so silver never skips a batch.
6. **Gold.** Affected marts are rebuilt in Snowflake with a `CLONE` backup, then reconciled against silver; a
   failed reconciliation restores the backup. A sensor keeps re-checking gold, so a hand edit is caught.

The contract and the transform spec are **versioned** in the control plane (SQLite: events, batches, specs,
episodes, audit, approvals, incidents, metrics, publishes). An agent's fix is a new version with an author and a
reason, never an edit in place.

## Events and who handles them

| Event | Raised when | Handler |
|---|---|---|
| `source.changed`, `file.landed` | a sensor sees new data | playbook: ingest |
| `silver.updated` | a batch published | playbook: publish gold (coalesced) |
| `schema.drift` | the contract gate holds a batch | **Schema Steward** |
| `quality.failed` | checks or the quarantine guard fail | **Quality Steward** |
| `anomaly.detected` | metrics leave the baseline | **Quality Steward** |
| `publish.failed` | gold reconciliation fails or gold drifts | **Sentinel** |
| `freshness.breached` | silver is older than the contract allows | **Sentinel** |
| `freshness.recovered` | it is fresh again | playbook: close freshness incidents |
| `pipeline.error` | a stage or sensor throws | **Sentinel** |

Routes are configurable (`routes:` in `blindfold.yaml`). Each agent run is an **episode** with a transcript,
token usage and (for Claude) cost. Each role has its own system prompt and its own subset of the catalog.

<table>
  <tr>
    <td valign="top" width="50%"><img src="docs/screenshots/episode.png" alt="Transcript of episode #6 in the dashboard: the event, the model's thinking, and the read operations it called"></td>
    <td valign="top" width="50%"><img src="docs/screenshots/spec-diff.png" alt="The products transform spec, version 2: the agent's reason and the diff against version 1, which adds one timestamp format"></td>
  </tr>
  <tr>
    <td valign="top"><em>The transcript of the day-first-dates episode: the event, the model's thinking, and each operation it called. 6 turns, 8 operations, local and free.</em></td>
    <td valign="top"><em>What it changed: transform v2 for <code>products</code>, with its reason and the diff against v1. A fix is a new version, never an edit in place.</em></td>
  </tr>
</table>

## What an agent can see

| Asked for | It gets |
|---|---|
| any column | logical type, null %, distinct count |
| numbers, dates (non-PII) | min / max / mean / median, negatives, zeros |
| text | length range and **pattern classes**: email, phone, ISO date, slash date (+ day/month evidence and the date range each reading would give), integer, decimal, currency amount, UUID, URL |
| categorical text (non-PII, ≤ 20 values, not date/number/id-like) | the value domain with counts, e.g. `{"paid": 61, "PAID": 3}` |
| PII-tagged or PII-suspected columns | patterns and lengths only |
| a dataset or batch | schemas, counts, Delta history, check results, metric history, lineage |

Every result also passes through a **guard** before the agent sees it. The guard redacts any email address or
phone number (international formats included), truncates long lists, and caps the size of the result. The
end-to-end test runs the whole chaos story, including PII leaking into order notes, then asserts that no source
email or phone number appears in any transcript, audit entry or event.

## The operation catalog

Every call goes through the same pipeline in `ops/registry.py`:

1. role check
2. call and mutation budgets
3. JSON-schema validation
4. plan
5. **evidence**: a spec change must be dry-run, with exactly the same change set, in the same episode
6. **policy**: allow / approve / deny
7. execute, guard the result, write the audit log

Mutating calls must carry a `reason`, which goes to the audit log.

| Operation | Kind | Roles | What it does |
|---|---|---|---|
| `list_datasets` | read | all | Every dataset: sources, bronze/silver/quarantine tables, gold marts. |
| `describe_dataset` | read | all | Schema, size, version, lineage, recent commits or publishes. |
| `get_contract` / `get_transform_spec` | read | all | Current spec version and its history. |
| `list_batches` / `get_batch` | read | all | Batch status, hold reason, schema diff, full audit report. |
| `profile_batch` / `profile_dataset` | read | all | Privacy-preserving profiles (raw or after the current transform). |
| `get_metric_history` / `get_table_history` | read | all | Anomaly baseline; Delta commits or gold publishes. |
| `get_source_status` | read | all | Watermark vs high-water mark, freshness, held/queued batches. |
| `list_incidents` / `list_approvals` | read | all | Open incidents and pending requests (so agents don't file duplicates). |
| `dry_run_batch` | read | all | Re-run a batch with proposed contract/transform/check changes; writes nothing. |
| `open_incident` / `finish_episode` | – | all | Escalate to humans with evidence; end the episode with an outcome. |
| `update_contract` | write | schema, quality | New contract version (schema evolution, checks), exactly as dry-run. |
| `update_transform` | write | schema, quality | New transform version, exactly as dry-run. |
| `retry_batch` | write | all | Re-run a held or queued batch with the current specs. |
| `release_batch` | write | quality | Publish a held batch, accepting its anomalies or (with approval) its quarantine rate. |
| `reject_batch` | write | schema, quality | Drop a held batch for good (always needs approval). |
| `republish_marts` | write | sentinel | Rebuild gold from silver, with reconciliation. |
| `rollback_dataset` | write | sentinel | Restore a Delta table version or an earlier gold publish (always needs approval). |
| `pause_source` / `resume_source` | write | sentinel | Stop or resume extraction from a source. |
| `resolve_incident` | – | sentinel | Close an incident once the cause is fixed. |

`uv run blindfold ops` prints the live catalog; `uv run blindfold call <op> '<json>'` runs one as the human
operator, audited but not gated.

## Policy: what an agent may do alone

| Change | Decision |
|---|---|
| add a column, map a renamed column, ignore a column, widen a type (int → double) | allow |
| add or tighten a check; add a cleaning, masking, dedupe or quarantine rule | allow |
| rescale a numeric column (cents → dollars) | allow, flagged **high risk** |
| any rule that rewrites a primary-key column; narrowing or retiring a primary key | **deny** |
| loosen a check (new accepted values, wider range, lower `mostly`, severity downgrade) | **approval** |
| remove an error check, a privacy rule, a dedupe or a quarantining rule; weaken a mask | **approval** |
| non-widening type change; retire a column; drop a `pii` tag | **approval** |
| publish over the quarantine limit (20%); reject a batch; roll back a dataset | **approval** |

Approvals are executed by the orchestrator, not the agent, with the arguments the agent dry-ran. If the spec moved
on in the meantime, the approval fails as **stale** and must be proposed again. Once an approved spec change
lands, the held batch is re-run automatically. New columns that look like PII but are not tagged `pii` are
refused outright.

<img src="docs/screenshots/approvals.png" width="667" alt="The Needs a human panel: approval #2 update_contract for orders, approval #1 release_batch for customers, each with approve and reject buttons, followed by open incidents">

*The human queue at the end of the story, here from the rule engine's run with `--no-approve`. Accepting a new
order status and publishing a batch over the quarantine limit both wait for a person, each with the agent's
reason and its dry-run result. Below them are the incidents the agents opened.*

## Chaos you can inject

```bash
uv run blindfold tick --chaos unit_change,pii_leak
```

| Chaos | What happens |
|---|---|
| `new_column` | Postgres customers gains a `loyalty_tier` column (persistent). |
| `type_change` | Postgres `orders.quantity` becomes `NUMERIC(10,2)` (persistent). |
| `rename_column` | Snowflake CRM renames `CHANNEL` to `MEDIUM` (persistent). |
| `enum_drift` | Order statuses arrive in mixed case, plus a new `refunded` status (persistent). |
| `unit_change` | The shop app starts writing `total_amount` in cents (persistent). |
| `pii_leak` | Order notes start carrying customer emails and phone numbers (persistent). |
| `date_format` | Supplier CSVs switch `listed_at` to `DD/MM/YYYY HH:MM` (persistent). |
| `duplicates` | The web tier replays ~15% of this hour's events (one-off). |
| `volume_drop` | Only ~5% of the usual web events arrive this hour (one-off). |
| `null_spike` | Half of this hour's new customers have no email (one-off). |
| `negative_values` | ~8% of this hour's orders carry negative amounts (one-off). |
| `stale_source` | The CRM load stops for the next 4 hours (freshness breach). |
| `warehouse_edit` | Someone hand-edits `ANALYTICS.MARTS.DAILY_REVENUE` in Snowflake: US revenue +15%. |

All names, emails (`example.com`) and phone numbers (`555`) are synthetic. Each simulated hour is seeded, so a
given timeline replays the same way.

## Command line

| Command | |
|---|---|
| `blindfold up` / `down` / `reset` | start Postgres + install specs + seed / stop Postgres / delete local state |
| `blindfold demo [--fresh] [--step] [--no-approve]` | the guided story |
| `blindfold tick [--chaos a,b] [--count N]` | advance the simulated clock, then let the platform react |
| `blindfold run [--watch]` | sensors + approvals + events until idle (or keep polling) |
| `blindfold status` | datasets, held batches, approvals, incidents |
| `blindfold events` / `episodes` / `episode ID` | what happened; full transcript of one episode |
| `blindfold audit [--episode ID]` | every operation, actor and policy decision |
| `blindfold incidents [--all]` / `approvals [--all]` | the human queue |
| `blindfold approve ID` / `reject ID` | decide; approving executes right away and re-runs the held batch |
| `blindfold specs ENTITY [--kind contract]` | current spec and version history |
| `blindfold ops` / `chaos` / `lineage` / `call OP JSON` | catalog, chaos list, lineage, operator call |
| `blindfold dashboard` | web UI on port 8700 (reads the control plane; decisions are applied by the next `run`) |

`demo`, `tick` and `run` also take `--agent auto|ollama|claude|heuristic` and `--model NAME`.

## Configuration

`blindfold.yaml` in the working directory holds the defaults (engine, models, budgets, anomaly thresholds,
policy, routes). Environment overrides: `BLINDFOLD_HOME`, `BLINDFOLD_PG_PORT`, `BLINDFOLD_PG_DSN`,
`BLINDFOLD_AGENT_MODE`, `BLINDFOLD_OLLAMA_MODEL`, and Ollama's own `OLLAMA_HOST`.

To use Docker instead of the local Postgres binaries:

```bash
docker compose up -d
```

```bash
export BLINDFOLD_PG_DSN="postgresql://blindfold:blindfold@127.0.0.1:55433/shop"
```

**Local model settings (`ollama:`).** The defaults are `qwen3.6:35b` at `http://127.0.0.1:11434`, thinking on,
a 32,768-token context (`num_ctx`), at most 8,192 tokens per response, and the model kept loaded for 30 minutes
between episodes. When a conversation reaches three quarters of the context, older operation results are
replaced by a short note and the four most recent are kept. A response cut off by the token cap ends the episode
as an error; a truncated tool call is never executed. Blindfold talks to Ollama's native `/api/chat` with the
Python standard library, so there is no extra dependency.

**Claude settings.** The defaults are `claude-opus-5-5`, adaptive thinking (summarized in transcripts) and effort
`medium`. Server-side refusal fallbacks (`fallbacks: "default"`) are on. Every tool streams its input
(`eager_input_streaming`) and is validated against its JSON schema before it runs. The system prompt and tool
list are frozen and sorted per role, so they come from the prompt cache after the first request.

Each episode is capped at 16 turns, 30 operations and 12 mutations on every engine, plus **$2** on Claude. A full
Claude demo would run 15–20 episodes; my estimate, not a measurement, is **$3–8** in total at Opus 5.5 prices
($4 / $20 per million input/output tokens), mostly output and thinking tokens. `blindfold episodes` shows the
real cost per episode.

## Tests

```bash
uv run --group dev pytest
```

63 tests, about a minute (45 s and 94 s in the two runs measured here):

- transforms, checks, spec change sets, policy decisions, profiles and the guard
- the Claude tool-use loop against a scripted client: request shape, `is_error` results, refusal, `max_tokens`,
  cost and turn budgets, `pause_turn`, unparseable tool input
- the Ollama loop against a scripted client: request shape, failed operations fed back, arguments sent as a JSON
  string, truncated responses, malformed tool calls (retried, then given up on), models without thinking, a
  server that is down, the turn limit and context trimming
- engine choice: `auto` prefers a ready local model and never picks Claude
- end to end on the real local platforms: the full chaos story with the rule engine; the guardrails
  (role, schema, evidence, deny, stale approval); the no-PII-in-transcripts guarantee; and one Claude episode
  and one Ollama episode driven by scripted clients through the real operation catalog

The end-to-end tests are skipped when the Postgres binaries are missing. No test calls a live model: the Ollama
and Claude engines are exercised with scripted clients, so the suite needs neither Ollama nor credentials.

## Design notes

- **Why a manual Messages API loop and not Managed Agents.** Everything here runs locally, and every tool call
  must pass in-process checks: role, evidence, policy, approval parking, guard, audit. A plain tool-use loop
  keeps that boundary in one place (`agents/claude.py` → `ops/registry.py`). Managed Agents would host the loop
  for you, but the platform would still have to be exposed as custom tools back to this process.
- **Why Python.** fakesnow and delta-rs are the practical local stand-ins for Snowflake and Databricks, and both
  are Python libraries.
- **Three engines, one contract.** The rule engine, the local model and Claude all go through exactly the same
  registry, so the guardrails do not depend on how good the model is. The rule engine (`heuristic` in the code
  and flags) covers the chaos catalog above. It is not a general diagnostician; it escalates anything it doesn't
  recognize.
- **Same prompt for every model.** The local model gets the same role prompt, the same event message and the same
  operation schemas as Claude. A weaker model shows up as more escalations and more rejected calls, not as a
  weaker boundary: in the measured run the 4B model tagged a harmless new column as PII and then could not
  finish the change, so it went to a human.
- **Stand-ins are stand-ins.** fakesnow covers the Snowflake SQL used here, not all of Snowflake. The lakehouse is
  Delta Lake without the Databricks runtime or Unity Catalog. To target real platforms, replace the wrappers in
  `src/blindfold/platforms/`; the pipeline, specs, agents and operations do not depend on the local
  implementations.
- **Not production yet.** The orchestrator is single-process, the control plane is SQLite, and the clock is
  simulated. The dashboard has no authentication and binds to 127.0.0.1. If the process is killed in the middle
  of an episode, that event stays marked `processing` and is not picked up again; `blindfold demo --fresh`
  starts clean.

## Layout

```
src/blindfold/
  platforms/      postgres.py · snowflake.py (fakesnow) · lakehouse.py (Delta) · landing.py (CSV)
  catalog.py      entities, gold marts, lineage
  contracts.py    default contracts (schema + checks) and transform specs
  transforms.py   rule engine (DuckDB SQL)          checks.py    contract checks
  profiling.py    privacy-preserving profiles      anomaly.py   batch metrics vs baseline
  pipeline.py     extract → gate → bronze → audit → silver → gold, holds, queue, rollback
  specs.py        change sets, diffs, static validation
  policy.py       roles and allow / approve / deny rules
  guard.py        result redaction and size caps
  ops/            registry (the boundary) and the 26 built-in operations
  agents/         prompts, Claude loop, Ollama loop (local models), heuristic rule engine
  sensors.py      source, gold-drift and freshness sensors
  orchestrator.py event routing, playbooks, episodes, approvals
  simulator.py    seeded sources and chaos            demo.py      the guided story
  cli.py · dashboard.py · static/index.html
tests/            unit, Claude-loop, Ollama-loop and end-to-end tests
docs/screenshots/ the images in this README
```
