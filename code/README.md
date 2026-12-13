# Campaign Allocation Agent & Evaluator

Solution for **HackerRank Orchestrate · December 2026 — "Are the Campaigns Working?"**.

## Architecture

- **`code/config.py`**: Paths, OpenRouter model configuration, and thread-safe `UsageTracker` logging every VLM/agent/evaluator call to `code/evaluation/usage_events.jsonl`.
- **`code/llm_client.py`**: OpenRouter chat completion client with retries, reasoning token preservation (`reasoning: {"enabled": True}` and `reasoning_details`), tool calling, and structured JSON parsing.
- **`code/tools/db_tools.py`**: Read-only SQLite and campaign-brief retrieval tools (`get_campaign_brief`, `get_case_scopes`, `get_ads_and_limits`, `query_performance`, `get_ab_tests`, `get_video_segments`) with strict `as_of` cutoff enforcement (`reported_on <= as_of`, `effective_on <= as_of`), snapshot deduplication, and pooled `(ad_id, scope_id)` aggregation.
- **`code/tools/media_tools.py`**: Multimodal Vision-Language Model (`MediaInspector`) that extracts images and timestamped 3x3 video contact sheets (`OpenCV` + `PIL`) from `dataset/media/`, inspects verbatim text, spatial positions, product counts, and opening/demo timestamps via OpenRouter VLM, and caches results to `code/.cache/media_vlm_cache.json` (plus supports live focused `inspect_creative_media` queries).
- **`code/tools/validator.py`**: Deterministic constraint and schema validator (`validate_case_plan`) verifying JSON structure, budget reconciliation, scope eligibility (`eligible == 1`), scope and active ad caps, secondary metric limit compliance, and `as_of` source dates.
- **`code/agent.py`**: `CampaignPlannerAgent` supporting both interactive multi-turn ReAct tool-calling (`--mode per_case`) and campaign-grouped evidence-grounded reasoning with automatic single-case tool-calling repair on validation failures (`--mode batch`).
- **`code/main.py`**: CLI runner generating `output.csv` at the repository root, per-case traces in `code/evaluation/scored_traces/`, and `code/evaluation/usage_report.md`.
- **`code/evaluation/main.py`**: Two-layer evaluator combining deterministic SQLite constraint verification and LLM reasoning/evidence/decision auditing to produce `code/evaluation/evaluation.md`.

## How Comparisons and Creative Evidence Work

1. **Completed A/B comparisons** (`ab_tests.sqlite` with `reported_on <= as_of`) are joined to each arm's `delivery_id`s, outcome snapshots, and secondary metric snapshots. Multi-delivery arms are pooled while preserving delivery IDs; confounded tests (multiple varied elements) are explicitly flagged so credit is not over-claimed.
2. **Proposed A/B tests** isolate one creative or copy change while holding audience, placement, offer, and spend fixed, and specify `decision_rule`, plus `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` whenever test pricing or deadlines are specified.
3. **Creative and video inspection** uses VLM analysis on local `.jpg` images and timestamped `.mp4` contact sheets combined with `video_segment_metrics.sqlite` retention and CTA-per-100-playback calculations.

## Setup & Reproduction

```bash
pip install -r code/requirements.txt
# Set OPENROUTER_API_KEY in .env at repository root (or export in shell)
```

### 1. Run the Agent on all 500 scored requests

```bash
python code/main.py --input dataset/marketing_requests.csv --output output.csv
```

Optional flags:
- `--mode per_case` for single-case interactive tool-calling mode (default `batch` groups by `campaign_id` with per-case tool-calling repair).
- `--resume` to resume from `code/.cache/checkpoint_marketing_requests.jsonl`.

### 2. Run the Evaluator

```bash
python code/evaluation/main.py --input dataset/marketing_requests.csv --predictions output.csv --out-md code/evaluation/evaluation.md
```

## Nondeterminism & Reproducibility

LLM and VLM outputs are run at `temperature=0.0`, with deterministic SQLite retrieval, cached VLM media analyses, and deterministic constraint validation + repair. Minor phrasing variations in free-text `rationale` or `finding` fields may still occur across model backend updates, while numeric metrics, `as_of` filtering, caps, and budget reconciliation are deterministically verified.
