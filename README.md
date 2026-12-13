# LogBridge

**Confidence-gated hybrid rule–LLM normalization of heterogeneous logistics shipment data.**

LogBridge converts shipment records that arrive in different client formats (CSV / JSON, different column names, units, date formats and city spellings) into one canonical 10-field schema. Deterministic rules handle everything they can with confidence. Only uncertain records are escalated to a large language model, and anything unsafe goes to a human reviewer.

> Paper: *LogBridge: Confidence-Gated Hybrid Rule–LLM Normalization of Heterogeneous Logistics Shipment Data*, Oviya K P, Latha R, Kanagamalliga S (Department of Electronics and Communication Engineering, Saveetha Engineering College, Chennai).

---
## Why

Logistics providers receive the same information in many shapes: `wt` or `weight`, `1,250 kg` or `2200 lbs`, `05/03/2026` (5 March or 3 May?), `DXB` or `Dubia`. Sending every record to an LLM is expensive and can produce fluent but wrong values. Rules alone cannot resolve genuine ambiguity. LogBridge uses the parser's own confidence to decide which records need a model.

## How it works

```mermaid
flowchart TD
    A["Client files (CSV / JSON)"] --> B["Ingestion: common record envelope"]
    B --> C["Schema mapping + value parsing<br/>(field confidence, record confidence = lowest field)"]
    C --> D{"Tier 1: deterministic rules"}
    D -->|"missing required field / duplicate ID"| R["Reject"]
    D -->|"every field confidence >= 0.80"| E["Accept / Auto-fix / Flag"]
    D -->|"any field confidence < 0.80"| F["Tier 2: LLM resolution<br/>(Groq, schema-validated JSON)"]
    F --> G["Deterministic post-check of the LLM answer"]
    G --> H["Accept / Auto-fix / Flag / Reject"]
    E --> I["Canonical records + decision reason"]
    H --> I
```

**Four decisions**

| Decision | Meaning | Example |
| :--- | :--- | :--- |
| `accept` | Record is clean | Everything already canonical |
| `auto_fix` | Safe, unambiguous correction | `25/03/2026` to `2026-03-25`, `DXB` to `Dubai` |
| `flag` | Needs a human | Delivery before pickup, weight out of range, pounds instead of kilograms |
| `reject` | Unusable | Missing required field, duplicate shipment ID |

**Field confidence** (record confidence is the minimum over its fields; threshold τ = 0.80)

| Confidence | Situation |
| :--- | :--- |
| 1.00 | Clean value, exact header |
| 0.95 | Clean value, known alias header (`wt`, `qty`, `eta`) |
| 0.85 | Date with a named month (`12-Mar-2026`) |
| 0.80 | Cosmetic cleaning with certain meaning (`1,250.5 kg`, `FRAGILE `, `DXB`) |
| 0.70 | Extra words dropped |
| 0.60 | Fuzzy header match |
| 0.55 | Typo matched by fuzzy search (`Dubia`) |
| 0.50 | Ambiguous numeric date (`05/03/2026`) |
| 0.40 | Weight converted from pounds |
| 0.00 | Missing or unparseable (including an ambiguous decimal comma) |

Every decision carries a short, human-readable reason (field, action, confidence), so results are auditable.

## Results (from the paper, synthetic LogiShip-HX data)

100 records per noise level, 95% Wilson intervals in the paper.

| Configuration | 10% noise | 30% noise | 50% noise |
| :--- | :--- | :--- | :--- |
| Rules-only (τ = 0.8) | 100.0% | 90.0% | 85.0% |
| LLM-only | not run | 79.0% | not run |
| **Hybrid (τ = 0.8)** | **100.0%** | **94.0%** | **93.0%** |

- **LLM calls per 100 records:** Hybrid 0 / 10 / 16 (10% / 30% / 50% noise) versus 100 for LLM-only.
- **Safety:** no unsafe accepts and no wrong auto-fixes in any 100-record partition.
- **Threshold sweep** (2,000-record validation set, rules-only): at τ = 0.35 pound-converted weights are accepted without escalation and cause 48 unsafe accepts; τ = 0.80 gives 93.2% accuracy with 9.6% of records escalated.
- **Held-out set** (1,000 records, 50% noise, four unseen error types, rules-only): 66.2% decision accuracy, 47.5% escalated, and 25 wrong auto-fixes, all from decimal-comma weights such as `250,0 kg`. See *Changes in v1.1*.

The sample sizes are small and the data is synthetic, so the intervals are wide; see *Limitations*.

## Quick start

```bash
git clone https://github.com/Oviya-05/LogBridge.git
cd LogBridge
pip install -r requirements.txt
```

Set your Groq API key as an environment variable (never commit it):

```powershell
# PowerShell
$env:GROQ_API_KEY = "your_key_here"
```
```bash
# bash
export GROQ_API_KEY="your_key_here"
```

Run (datasets are expected in `data/` as `<tag>_client_*.csv|json` plus `<tag>_labels.json`):

```bash
python mapper.py       # parsing and confidence self-test against the labelled data
python pipeline.py     # run the cascade on the "noise30" dataset
python evaluator.py    # decision accuracy and tier split
```

A run in which no record needs the LLM does not require an API key. LLM answers are cached in `results/llm_cache.json`, so replays are fast and free.

## Repository structure

| File | Purpose |
| :--- | :--- |
| `schema.py` | Canonical schema, decisions, error types, city master list and aliases |
| `parsers.py` | CSV / JSON ingestion into a common envelope |
| `mapper.py` | Header mapping, value parsing and confidence scoring |
| `tier1.py` | Deterministic rule checker and the τ gate |
| `tier2_llm.py` | Groq LLM resolver: Pydantic-validated JSON, retries, model failover, response cache, post-check |
| `pipeline.py` | Connects ingestion, Tier 1 and Tier 2 |
| `generator.py` | Synthetic LogiShip-HX data generator with ground-truth labels |
| `evaluator.py` | Decision accuracy and tier split |
| `ablation.py` | Baseline and ablation comparisons |
| `data/` | LogiShip-HX datasets and labels |
| `results/` | Benchmark outputs and the LLM response cache |

## Design notes

- **Deterministic first.** Exact headers, known aliases and unambiguous cleaning never reach a model.
- **Escalate on uncertainty, not on every record.** A single field below τ sends the record to Tier 2.
- **The LLM output is validated twice:** Pydantic checks the JSON structure, then a deterministic post-check re-applies the schema rules (ranges, allowed values, city master list, date format, date order) and downgrades a bad `accept` / `auto_fix` to `flag`.
- **Unit conversions are never applied silently.** A pound-to-kilogram conversion always goes to a human.
- **Resilience.** On rate limits (429 / 503) the resolver retries with linear back-off and alternates between `openai/gpt-oss-120b` and `openai/gpt-oss-20b`; any other failure falls back to `flag`.
- **Secrets** are read from the `GROQ_API_KEY` environment variable only.

## Changes in v1.1 (hardening after the paper)

The paper's results correspond to the first commit (tag `v1.0-paper`). Version 1.1 fixes problems found in a code review:

| Change | Problem fixed |
| :--- | :--- |
| Ambiguous comma escalates (`mapper.py`) | `250,0 kg` was read as 2500.0 kg and auto-fixed 10× too large. A comma is now a thousands separator only when followed by exactly three digits. |
| Non-finite numbers rejected (`mapper.py`) | `NaN` passed the range check (`nan < min` is false) and could be accepted. |
| `utf-8-sig` input (`parsers.py`) | CSV files with a byte-order mark (common from Excel) made the first header match only fuzzily and escalated every record. |
| Source-prefixed fallback IDs (`parsers.py`) | Records without `_rid` collided across files (`R0001` in every file). |
| Post-check of LLM output (`tier2_llm.py`) | LLM answers were only checked structurally. |
| Response cache (`tier2_llm.py`) | Replays were not cached in code; keyed by a 24-character SHA-256 of model, mapped record and escalation reasons. |
| Lazy Tier 2 (`pipeline.py`) | The pipeline demanded an API key even when nothing was escalated. |

Results in this README refer to v1.0; re-running the benchmarks with v1.1 may change the held-out numbers (the 25 decimal-comma errors are now escalated instead of auto-fixed).

## Limitations

- The evaluation uses synthetic data created and labelled by the authors, so the rules may fit its error patterns better than real logistics data.
- Each controlled noise partition has 100 records and the LLM-only baseline was run only at 30% noise, so confidence intervals are wide (Hybrid and Rules-only overlap at 30% noise).
- Parser confidence values and τ = 0.80 are heuristic; τ was not tuned empirically for the hybrid cascade.
- Client text is inserted into the LLM prompt, so it should be treated as untrusted input.
- LLM calls are paced with a fixed delay for free-tier rate limits, which limits throughput.

## Future work

Real freight logs, empirical tuning of τ on a validation set, field confidence weighted by operational data, unstructured text and EDI ingestion, and multi-source shipment reconciliation.
