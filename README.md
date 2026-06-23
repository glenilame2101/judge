# LLM Judges

A collection of **three independent LLM-as-a-Judge pipelines**, each its own
self-contained package. Every judge is a small [LangGraph](https://github.com/langchain-ai/langgraph)
workflow that sends two (or more) model outputs to an LLM judge and produces a
markdown report plus a structured winners JSON.

| Package | What it judges | Inputs | Verdict |
|---|---|---|---|
| **`judge`** | Code-analysis documentation — the markdown reasoning/spec docs models produce when analyzing a codebase | Markdown files on disk (`paths.yaml`) | 4-question grade (Q1–Q4) + winner |
| **`llm_comparison_judge`** | Knowledge-graph / entity-relation extraction from two LLMs | ER JSON records on disk (`er_paths.yaml`) | 4-question grade (Q1–Q4) + winner |
| **`entity_extraction_judge`** | The **raw extraction responses** of two models | `raw_response` rows read from PostgreSQL (`er_paths.yaml`) | **winner / loser / tie + reasoning** |

Each package has its **own** `schemas.py`, `prompts.py`, `graph.py`, `nodes.py`,
and `run.py` (its judge script). The only shared code is `judge_common`
(`extract_structured`), used by all three.

### Key Features

- **Pairwise / multi-model comparison** of model outputs
- **Structured LLM evaluation** using Pydantic schemas and
  [Trustcall](https://github.com/langchain-ai/trustcall) as a tool-calling fallback
  when prompt-based JSON parsing fails
- **Checkpoint & resume** — long-running evaluations can be interrupted and resumed
- **Parallel execution** — `judge` and `llm_comparison_judge` can split work across
  N worker processes (`run_parallel`)
- **Postgres grounding** — the ER and entity-extraction judges fetch verbatim source
  chunks so the judge grades against the exact text the models saw

## Project Structure

```
judge/                               # repo root
├── judge/                           # CODE-ANALYZER judge
│   ├── __init__.py                  #   exports run_judge_workflow
│   ├── schemas.py / prompts.py / graph.py / nodes.py
│   ├── markdown_loader.py           #   config-driven markdown discovery
│   ├── run.py                       #   CLI (single worker)
│   └── run_parallel.py              #   CLI (parallel workers + merge)
├── llm_comparison_judge/            # LLM-COMPARISON judge (ER / knowledge-graph)
│   ├── __init__.py                  #   exports run_er_judge_workflow
│   ├── schemas.py / prompts.py / graph.py / nodes.py
│   ├── loader.py                    #   ER JSON record loading
│   ├── pg_chunk_source.py           #   verbatim source-chunk fetch (pooled)
│   ├── run.py
│   └── run_parallel.py
├── entity_extraction_judge/         # ENTITY-EXTRACTION judge (Postgres-backed)
│   ├── __init__.py                  #   exports run_entity_extraction_judge_workflow
│   ├── schemas.py / prompts.py / graph.py / nodes.py
│   ├── loader.py                    #   reads raw_response rows from Postgres
│   ├── pg_source.py                 #   verbatim source-chunk fetch (pooled)
│   └── run.py
├── judge_common/                    # SHARED: extract_structured (used by all three)
│   ├── __init__.py
│   └── structured_output.py
├── legacy/                          # archived, unused (superseded rag_* prototype)
├── paths.yaml                       # code-analyzer config (tracked)
├── er_paths.yaml                    # ER + entity-extraction config (local, git-ignored)
├── requirements.txt
└── README.md
```

Output directories (`judge_output/`, `er_output/`, `ee_output/`) and the `Data/`
inputs are created/used at runtime and are git-ignored.

## Installation

Requires **Python 3.12+**. Install the dependencies with pip — this project is run
directly as scripts and is **not** packaged (no `pip install -e .`, no
`pyproject.toml`):

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
```

All four packages (`judge`, `llm_comparison_judge`, `entity_extraction_judge`,
`judge_common`) are top-level directories in the repo root. Run every CLI as a
module **from the repo root** so the imports resolve with no extra setup:

```bash
python -m <package>.run [options]
```

### Environment Variables

Create a `.env` file in the repo root (loaded automatically via `python-dotenv`):

```env
JUDGE_BASE_URL=https://your-llm-endpoint/v1
JUDGE_API_KEY=your-api-key
JUDGE_MODEL=gpt-4o-mini
JUDGE_VERIFY_SSL=true            # or "false" to skip TLS verification
JUDGE_CA_BUNDLE=/path/to/ca.pem  # optional: corporate CA bundle
JUDGE_REQUEST_TIMEOUT=300        # optional: per-request timeout (seconds)

# Required for llm_comparison_judge and entity_extraction_judge (Postgres-backed)
PG_DSN=postgresql://user:password@host:5432/your_db
PG_POOL_MAX_SIZE=4               # optional: connection-pool size
```

TLS verification can also be controlled per-run with `--verify-ssl`,
`--insecure`, and `--ca-bundle`.

## Configuration

### `paths.yaml` — code-analyzer judge (tracked)

```yaml
Output_With_LightRAG: Data/output_with_lightrag/
Qwen_Output: Data/qwen output/
GPT_Output: Data/output/
```

Each directory contains `class/`, `file/`, and `process/` subdirectories with
files named `ClassName_reasoning.md`, `ClassName_spec.md`, or `ClassName.md`.

### `er_paths.yaml` — ER + entity-extraction judges (local, git-ignored)

```yaml
# llm_comparison_judge: model label -> directory of ER JSON records
er_models:
  qwen3.5: Data/er/qwen/
  minimax M3: Data/er/minimax/

# entity_extraction_judge: model label -> Postgres extractions table
entity_extraction_collections:
  agents_k1_fp8_extraction:
    schema: rag_collectors
    extractions_table: agents_k1_fp8_extractions   # required
    source_table: polarion_parent
    id_column: id
    text_column: document
    model_name_filter: null
  qwen35_extraction:
    schema: rag_collectors
    extractions_table: qwen35_extractions

# Optional: verbatim source chunks for grounding (per model)
pg_chunk_sources:
  agents_k1_fp8_extraction:
    schema: rag_collectors
    table: polarion_parent
    id_column: id
    text_column: document
```

## Usage

All commands are run from the repo root after activating the virtualenv.

### `judge` — code-analyzer judge

```bash
# Single worker
python -m judge.run --section class --artifact both --models qwen,lightrag --limit 50

# Parallel workers (each worker runs `python -m judge.run`; results are merged)
python -m judge.run_parallel --section class --artifact both --models qwen,lightrag --limit 100 --workers 4
```

| Option | Default | Description |
|---|---|---|
| `--section` | `class` | `class`, `file`, or `process` |
| `--artifact` | `reasoning` | `reasoning`, `spec`, `final`, `all`, or `both` |
| `--models` | `qwen,lightrag` | Comma-separated models from: `gpt`, `qwen`, `lightrag` |
| `--limit` / `--offset` | all / `0` | Slice the matched files |
| `--config-path` | `paths.yaml` | Config path |
| `--report-path` / `--winner-json-path` / `--checkpoint-path` | `judge_output/...` | Output paths |
| `--workers` | `4` | Parallel workers (`run_parallel` only) |
| `--verify-ssl` / `--insecure` / `--ca-bundle` | — | TLS controls |

### `llm_comparison_judge` — ER / knowledge-graph judge

```bash
# Single worker
python -m llm_comparison_judge.run --models "qwen3.5,minimax M3" --limit 100

# Parallel workers (each worker runs `python -m llm_comparison_judge.run`)
python -m llm_comparison_judge.run_parallel --models "qwen3.5,minimax M3" --limit 800 --workers 4
```

| Option | Default | Description |
|---|---|---|
| `--models` | `qwen3.5,minimax M3` | Model labels declared in `er_paths.yaml` |
| `--limit` / `--offset` | all / `0` | Slice the matched chunks |
| `--config-path` | `er_paths.yaml` | Config path |
| `--report-path` / `--winner-json-path` / `--checkpoint-path` | `er_output/...` | Output paths |
| `--include-source-text` / `--no-include-source-text` | on | Send source text to the judge |
| `--source-excerpt-chars` | `0` (no truncation) | Truncate source excerpt |
| `--use-pg-chunks` / `--no-pg-chunks` | on | Fetch verbatim source chunks from Postgres |
| `--include-prompts` | off | Include each model's system/user prompt |
| `--workers` | `4` | Parallel workers (`run_parallel` only) |

### `entity_extraction_judge` — raw-response judge

Compares the **raw extraction responses** of two models (default
**Agents K1** vs **Qwen 3.5**) stored in PostgreSQL:

```bash
python -m entity_extraction_judge.run \
  --models agents_k1_fp8_extraction,qwen35_extraction \
  --limit 200
```

| Option | Default | Description |
|---|---|---|
| `--models` | `agents_k1_fp8_extraction,qwen35_extraction` | Model labels declared in `er_paths.yaml` |
| `--limit` / `--offset` | all / `0` | Slice the matched chunks |
| `--config-path` | `er_paths.yaml` | Config path |
| `--report-path` / `--winner-json-path` / `--checkpoint-path` | `ee_output/...` | Output paths |
| `--include-source-text` / `--no-include-source-text` | on | Send source text to the judge |
| `--source-excerpt-chars` | `8000` | Truncate source excerpt |
| `--use-pg-chunks` / `--no-pg-chunks` | on | Fetch verbatim source chunks for grounding |
| `--include-prompts` | off | Include each model's system/user prompt |
| `--verify-ssl` / `--insecure` / `--ca-bundle` | — | TLS controls |

## How It Works

Every package is a small LangGraph workflow:

```
collect → judge → build_report → write_report → END
```

1. **collect** — discover and match the items to compare. Only items present for
   *all* compared models are kept; items unique to one model are skipped.
2. **judge** — for each matched item, send the model outputs to the LLM judge with a
   structured prompt and parse the response into a Pydantic schema. Progress is
   checkpointed after every item, so a run can be interrupted and resumed.
3. **build_report** — aggregate the judgments into a markdown report and a winners JSON.
4. **write_report** — write the final files to disk.

### `judge` & `llm_comparison_judge`

The judge answers four evaluation questions and grades each model:

- **Q1:** Do the outputs agree or conflict?
- **Q2:** What critical gaps exist across outputs?
- **Q3:** Which claims appear to be hallucinations?
- **Q4:** Quality grade per model (`1. Excellent` … `5. Very Bad`)

The **winner** is derived deterministically from the Q4 grades (lowest number wins;
ties when grades are equal). The code-analyzer judge's `both` mode combines reasoning
and spec winners using weighted scoring (40% reasoning, 60% spec).

### `entity_extraction_judge`

This judge grades each model's **raw response** directly:

- **Source column** — records are loaded from the `raw_response` column of each
  model's extractions table (the verbatim model output), *not* the post-processed
  `extraction_result`.
- **Validity filter** — rows whose `raw_response` is empty/NULL or contain nothing
  but the `<|COMPLETE|>` completion marker are **skipped at load time** and never
  compared.
- **Grounding** — when `pg_chunk_sources` is configured, the verbatim source chunk is
  fetched from Postgres and given to the judge as the single source of truth.
- **Verdict** — the judge returns a structured **winner / loser / tie** decision with
  mandatory **reasoning** explaining both what makes the winner better and what makes
  the loser worse. A tie is allowed only when the two raw responses are of genuinely
  equal quality.

## Output Format

### `entity_extraction_judge` winners JSON

```json
{
  "benchmark_kind": "entity_extraction",
  "generated": "2026-06-23T12:00:00Z",
  "status": "completed",
  "models": ["agents_k1_fp8_extraction", "qwen35_extraction"],
  "compared_chunks": 180,
  "winner_summary": { "agents_k1_fp8_extraction": 70, "qwen35_extraction": 95, "tie": 15 },
  "per_chunk": [
    {
      "chunk_id": "abc-123",
      "winner": "qwen35_extraction",
      "loser": "agents_k1_fp8_extraction",
      "reasoning": "Qwen captured the part/assembly relationship grounded in the source; Agents K1 hallucinated a supplier entity not present in the chunk.",
      "source_origin": "postgres"
    }
  ]
}
```

The `judge` and `llm_comparison_judge` payloads are keyed on `filename` / `chunk_id`
with `question_4_grades`, `winner`, and `winner_reason` per item (and a `combined`
block for the code-analyzer judge's `both` mode).

## Dependencies

| Package | Purpose |
|---|---|
| `langgraph` | Workflow orchestration |
| `langchain-core`, `langchain-openai` | OpenAI-compatible LLM client |
| `trustcall` | Structured output extraction via tool-calling (fallback) |
| `pydantic` | Schema validation for judge results |
| `httpx` | HTTP client with custom TLS / CA-bundle handling |
| `pyyaml` | Configuration file parsing |
| `python-dotenv` | Environment variable management |
| `psycopg` (+ `psycopg-pool`) | PostgreSQL access for `llm_comparison_judge` / `entity_extraction_judge` |

Exact pinned versions are in [`requirements.txt`](requirements.txt).

## License

Internal project — not for public distribution.
