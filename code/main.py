"""Main entry point to run the Campaign Planner Agent on marketing_requests.csv."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignPlannerAgent, plan_to_csv_row
from config import (
    CACHE_DIR,
    DATASET_DIR,
    DEFAULT_AGENT_MODEL,
    DEFAULT_VLM_MODEL,
    EVAL_DIR,
    LLM_PROVIDER,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    OPENROUTER_API_KEY,
    OUTPUT_CSV,
    TRACES_DIR,
    VLM_PROVIDER,
    UsageTracker,
)
from llm_client import OllamaClient, OpenRouterClient, build_llm_client
from tools.db_tools import CampaignDatabase
from tools.media_tools import MediaInspector


CSV_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def load_requests(csv_path: Path) -> List[Dict[str, Any]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_output_csv(rows_by_id: Dict[str, Dict[str, str]], ordered_ids: List[str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER, lineterminator="\n")
        writer.writeheader()
        for cid in ordered_ids:
            if cid in rows_by_id:
                writer.writerow(rows_by_id[cid])


def write_usage_report(tracker: UsageTracker, total_requests: int, out_path: Path) -> None:
    s = tracker.summarize(total_requests=total_requests)
    lines = [
        "# Token Usage and Cost Report",
        "",
        f"- **Total requests in run:** {s['total_requests']}",
        f"- **Total model API calls:** {s['total_calls']}",
        f"- **Total input (prompt) tokens:** {s['total_prompt_tokens']:,}",
        f"- **Total output (completion) tokens:** {s['total_completion_tokens']:,}",
        f"- **Total reasoning tokens (subset of output):** {s['total_reasoning_tokens']:,}",
        f"- **Total tokens:** {s['total_tokens']:,}",
        f"- **Average tokens per request:** {s['avg_tokens_per_request']:,.2f}",
        f"- **Estimated total cost (USD):** ${s['total_cost_usd']:.6f}",
        f"- **Estimated cost per request (USD):** ${s['avg_cost_per_request_usd']:.6f}",
        "",
        "## Per-Model and Stage Breakdown",
        "",
        "| Stage | Provider | Model | Calls | Input Tokens | Output Tokens | Reasoning Tokens | Total Tokens | Cost (USD) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in sorted(s["breakdown"], key=lambda x: (x["stage"], x["model"])):
        lines.append(
            f"| {b['stage']} | {b['provider']} | `{b['model']}` | {b['calls']} | "
            f"{b['prompt_tokens']:,} | {b['completion_tokens']:,} | {b['reasoning_tokens']:,} | "
            f"{b['total_tokens']:,} | ${b['cost_usd']:.6f} |"
        )
    lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def _resolve_agent_provider(requested: str) -> str:
    p = (requested or "auto").strip().lower()
    if p in ("ollama", "openrouter"):
        return p
    # Auto: prefer Ollama if reachable or shortcut/exe exists
    try:
        OllamaClient().ensure_running()
        return "ollama"
    except Exception:
        if OPENROUTER_API_KEY:
            return "openrouter"
        return "ollama"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Campaign Planner Agent")
    parser.add_argument("--input", type=Path, default=DATASET_DIR / "marketing_requests.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT_CSV)
    parser.add_argument("--provider", choices=["auto", "ollama", "openrouter"], default=LLM_PROVIDER)
    parser.add_argument("--vlm-provider", choices=["openrouter", "ollama", "none"], default=VLM_PROVIDER)
    parser.add_argument("--mode", choices=["batch", "per_case"], default="batch")
    parser.add_argument("--batch-size", type=int, default=0, help="0 = auto (1 for ollama, 6 for openrouter)")
    parser.add_argument("--max-workers", type=int, default=0, help="0 = auto (1 for ollama, 3 for openrouter)")
    parser.add_argument("--num-ctx", type=int, default=OLLAMA_NUM_CTX, help="Context window for Ollama")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of requests (0 = all)")
    parser.add_argument("--resume", action="store_true", help="Skip case_ids already present in checkpoint/output")
    parser.add_argument("--skip-media-preindex", action="store_true")
    parser.add_argument("--agent-model", type=str, default="")
    parser.add_argument("--vlm-model", type=str, default=DEFAULT_VLM_MODEL)
    args = parser.parse_args()

    provider = _resolve_agent_provider(args.provider)
    agent_model = args.agent_model or (OLLAMA_MODEL if provider == "ollama" else DEFAULT_AGENT_MODEL)
    batch_size = args.batch_size if args.batch_size > 0 else (1 if provider == "ollama" else 6)
    max_workers = args.max_workers if args.max_workers > 0 else (1 if provider == "ollama" else 3)

    requests_list = load_requests(args.input)
    if args.limit > 0:
        requests_list = requests_list[: args.limit]
    ordered_ids = [r["case_id"] for r in requests_list]

    tracker = UsageTracker()
    if args.resume:
        tracker.load_existing()
    else:
        tracker.reset_file()

    agent_client = build_llm_client(provider, tracker=tracker, model=agent_model, num_ctx=args.num_ctx)
    if isinstance(agent_client, OllamaClient):
        agent_client.ensure_running(agent_model)

    if args.vlm_provider == "none" or (args.vlm_provider == "openrouter" and not OPENROUTER_API_KEY):
        vlm_client = agent_client
    else:
        vlm_client = build_llm_client(args.vlm_provider, tracker=tracker, model=args.vlm_model, num_ctx=args.num_ctx)

    db = CampaignDatabase(DATASET_DIR)
    media = MediaInspector(client=vlm_client, model=args.vlm_model, dataset_dir=DATASET_DIR)

    if not args.skip_media_preindex:
        idx_res = media.ensure_all_catalog_media_indexed(video_batch_size=3)
        print(f"Media index ready: {idx_res}", flush=True)

    agent = CampaignPlannerAgent(db=db, media=media, client=agent_client, model=agent_model, tracker=tracker)

    ckpt_path = CACHE_DIR / f"checkpoint_{args.input.stem}.jsonl"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    TRACES_DIR.mkdir(parents=True, exist_ok=True)

    results_by_id: Dict[str, Dict[str, str]] = {}
    if args.resume and ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            results_by_id[row["case_id"]] = row
        print(f"Resumed {len(results_by_id)} completed cases from {ckpt_path}", flush=True)

    pending = [r for r in requests_list if r["case_id"] not in results_by_id]
    print(
        f"Running {len(pending)} pending requests (provider={provider}, model={agent_model}, "
        f"mode={args.mode}, batch_size={batch_size}, workers={max_workers})...",
        flush=True,
    )

    if args.mode == "per_case":
        batches = [[r] for r in pending]
    else:
        by_camp: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in pending:
            by_camp[r["campaign_id"]].append(r)
        batches = []
        for cid in sorted(by_camp.keys()):
            items = by_camp[cid]
            for i in range(0, len(items), batch_size):
                batches.append(items[i : i + batch_size])

    def _run_one_batch(batch: List[Dict[str, Any]]):
        if args.mode == "per_case":
            req = batch[0]
            plan, steps = agent.run_single_tool_agent(req)
            plan["case_id"] = req["case_id"]
            from tools.validator import validate_case_plan
            val = validate_case_plan(req, plan, db)
            trace = {
                "case_id": req["case_id"],
                "campaign_id": req["campaign_id"],
                "as_of": req["as_of"],
                "mode": "per_case_tool_calling",
                "turns": steps,
                "validation": val,
                "plan": plan,
            }
            return [plan], [trace]
        return agent.run_batch(batch, repair_on_invalid=True)

    completed = len(results_by_id)
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = {pool.submit(_run_one_batch, b): b for b in batches}
        for fut in as_completed(futs):
            b = futs[fut]
            plans, traces = fut.result()
            with ckpt_path.open("a", encoding="utf-8", newline="\n") as cf:
                for plan, trace in zip(plans, traces):
                    cid = plan["case_id"]
                    csv_row = plan_to_csv_row(plan)
                    results_by_id[cid] = csv_row
                    cf.write(json.dumps(csv_row, ensure_ascii=False) + "\n")
                    trace_file = TRACES_DIR / f"{cid}.json"
                    trace_file.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
            completed += len(plans)
            print(f"Progress: {completed}/{len(requests_list)} cases completed", flush=True)

    write_output_csv(results_by_id, ordered_ids, args.output)
    write_usage_report(tracker, len(requests_list), EVAL_DIR / "usage_report.md")
    print(f"Wrote {len(results_by_id)} rows to {args.output} and usage report to {EVAL_DIR / 'usage_report.md'}", flush=True)


if __name__ == "__main__":
    main()
