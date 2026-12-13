"""Full-dataset Evaluator: deterministic audit + LLM reasoning judge -> evaluation/evaluation.md."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import (
    DATASET_DIR,
    DEFAULT_EVAL_MODEL,
    EVAL_DIR,
    LLM_PROVIDER,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    OPENROUTER_API_KEY,
    OUTPUT_CSV,
    TRACES_DIR,
    UsageTracker,
)
from llm_client import OllamaClient, OpenRouterClient, build_llm_client, extract_json_from_text
from tools.db_tools import CampaignDatabase
from tools.validator import validate_case_plan


EVAL_SYSTEM_PROMPT = """You are an independent marketing-agency QA evaluator auditing an AI agent's campaign allocation plans.
For each case in the batch, you receive:
- The original client request (question, as_of, budget_usd, objective, secondary_metric, secondary_operator, secondary_limit_pct)
- Ground-truth summary stats from SQLite as of `as_of` (eligible scopes, active limits, pooled metrics, A/B tests, video segments)
- The agent's deterministic validation result (budget, eligibility, caps, secondary limit, cutoff citations)
- The agent's generated plan (allocations_json, unallocated_budget_usd, decision_metrics_json, creative_recommendations_json, comparisons_json, evidence_refs_json, rationale)

Audit THREE dimensions for every case:
1. Evidence: Did the agent use the right scopes, brief, creative/video details, and stay within `as_of`?
2. Reasoning: Are metrics/calculations accurate? Do creative claims follow from creative/video evidence? If an A/B comparison exists or a test is proposed, are arms/varied/held_fixed/decision_rule/cost/deadline accurate?
3. Decision: Does the final allocation maximize the client's objective while respecting eligibility, budget, caps, and secondary metric limits?

Return ONLY a JSON array of objects, one per case in order:
{
  "case_id": "...",
  "verdict": "PASS" | "PASS_WITH_NOTES" | "FAIL",
  "evidence_ok": true | false,
  "reasoning_ok": true | false,
  "decision_ok": true | false,
  "reason": "Concise 1-2 sentence audit explaining what was checked and why it passed or failed.",
  "relevant_steps": ["brief retrieval & scope check", "cutoff-filtered metric check", ...]
}
"""


def _build_ground_truth_snapshot(req: Dict[str, Any], db: CampaignDatabase) -> Dict[str, Any]:
    ov = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") not in (None, "") else None
    ic = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") not in (None, "") else None
    lim = float(req["secondary_limit_pct"]) if req.get("secondary_limit_pct") not in (None, "") else None

    scopes = db.get_case_scopes(req["case_id"], req["campaign_id"])
    all_sids = [s["scope_id"] for s in scopes["client_scopes"]] + [s["scope_id"] for s in scopes["peer_scopes"]]
    limits = db.get_ads_and_limits(req["campaign_id"], all_sids, req["as_of"])
    perf = db.query_performance(
        case_id=req["case_id"],
        campaign_id=req["campaign_id"],
        as_of=req["as_of"],
        objective=req["objective"],
        success_event=req["success_event"],
        secondary_metric=req["secondary_metric"],
        secondary_operator=req["secondary_operator"],
        secondary_limit_pct=lim,
        outcome_value_usd=ov,
        incentive_cost_usd=ic,
    )
    ab = db.get_ab_tests(
        case_id=req["case_id"],
        campaign_id=req["campaign_id"],
        as_of=req["as_of"],
        success_event=req["success_event"],
        secondary_metric=req["secondary_metric"],
        secondary_operator=req["secondary_operator"],
        secondary_limit_pct=lim,
    )
    return {
        "client_scopes": [
            {
                "scope_id": s["scope_id"],
                "region": s["region"],
                "eligible": s["eligible"],
                "max_spend_usd": s["max_spend_usd"],
                "language": s["language"],
            }
            for s in scopes["client_scopes"]
        ],
        "active_ad_limits": [
            {
                "limit_id": l["limit_id"],
                "scope_id": l["scope_id"],
                "ad_id": l["ad_id"],
                "max_spend_usd": l["max_spend_usd"],
                "remaining_capacity": l["remaining_capacity"],
                "reason": l["reason"],
            }
            for l in limits["active_ad_limits"]
        ],
        "aggregated_performance": perf["aggregated_by_ad_scope"],
        "ab_tests": [
            {
                "comparison_id": t["comparison_id"],
                "arms": [
                    {
                        "arm_id": a["arm_id"],
                        "ad_ids": a["ad_ids"],
                        "spend_usd": a["spend_usd"],
                        "qualifying_outcomes": a["qualifying_outcomes"],
                        "cpo": a["cost_per_outcome_usd"],
                        "secondary_pct": a["secondary_rate_pct"],
                        "meets_limit": a["meets_secondary_limit"],
                    }
                    for a in t["arms"]
                ],
            }
            for t in ab
        ],
    }


def evaluate_batch(
    batch: List[Dict[str, Any]],
    outputs_by_id: Dict[str, Dict[str, str]],
    db: CampaignDatabase,
    client: OpenRouterClient,
    model: str,
) -> List[Dict[str, Any]]:
    payload_items = []
    det_by_id: Dict[str, Dict[str, Any]] = {}
    for req in batch:
        cid = req["case_id"]
        plan_row = outputs_by_id.get(cid, {})
        det = validate_case_plan(req, plan_row, db)
        det_by_id[cid] = det
        trace_path = TRACES_DIR / f"{cid}.json"
        trace_info = {}
        if trace_path.exists():
            t = json.loads(trace_path.read_text(encoding="utf-8"))
            trace_info = {
                "tools_retrieved": t.get("tools_retrieved") or t.get("turns"),
                "repaired": t.get("repaired_with_tool_loop", False),
            }
        payload_items.append(
            {
                "request": {
                    "case_id": cid,
                    "campaign_id": req["campaign_id"],
                    "question": req["question"],
                    "as_of": req["as_of"],
                    "decision_deadline": req["decision_deadline"],
                    "budget_usd": req["budget_usd"],
                    "objective": req["objective"],
                    "secondary_metric": req["secondary_metric"],
                    "secondary_operator": req["secondary_operator"],
                    "secondary_limit_pct": req["secondary_limit_pct"],
                },
                "ground_truth": _build_ground_truth_snapshot(req, db),
                "deterministic_validation": det,
                "trace_summary": trace_info,
                "agent_output": plan_row,
            }
        )

    case_ids = [r["case_id"] for r in batch]
    resp = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": EVAL_SYSTEM_PROMPT},
            {"role": "user", "content": f"Audit these {len(batch)} cases and return ONLY a JSON array:\n{json.dumps(payload_items, ensure_ascii=False)}"},
        ],
        stage="evaluator",
        case_ids=case_ids,
        reasoning={"enabled": True},
        max_tokens=8192,
        note=f"eval_batch_{case_ids[0]}_to_{case_ids[-1]}",
    )
    raw = resp["choices"][0]["message"]["content"]
    try:
        evals = extract_json_from_text(raw)
    except Exception:
        if len(batch) > 1:
            mid = len(batch) // 2
            return evaluate_batch(batch[:mid], outputs_by_id, db, client, model) + evaluate_batch(
                batch[mid:], outputs_by_id, db, client, model
            )
        raise

    if isinstance(evals, dict):
        evals = [evals]
    eval_by_id = {e.get("case_id"): e for e in evals if isinstance(e, dict)}
    results = []
    for idx, req in enumerate(batch):
        cid = req["case_id"]
        ev = eval_by_id.get(cid) or (evals[idx] if idx < len(evals) else {})
        det = det_by_id[cid]
        if not det["valid"]:
            ev["verdict"] = "FAIL"
            ev["decision_ok"] = False
            ev["reason"] = f"Deterministic check failed: {'; '.join(det['errors'])}. " + str(ev.get("reason", ""))
        ev["case_id"] = cid
        ev["deterministic_valid"] = det["valid"]
        ev["deterministic_warnings"] = det["warnings"]
        results.append(ev)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full agent & output evaluator")
    parser.add_argument("--input", type=Path, default=DATASET_DIR / "marketing_requests.csv")
    parser.add_argument("--predictions", type=Path, default=OUTPUT_CSV)
    parser.add_argument("--out-md", type=Path, default=EVAL_DIR / "evaluation.md")
    parser.add_argument("--provider", choices=["auto", "ollama", "openrouter"], default=LLM_PROVIDER)
    parser.add_argument("--batch-size", type=int, default=0, help="0 = auto (3 for ollama, 15 for openrouter)")
    parser.add_argument("--max-workers", type=int, default=0, help="0 = auto (1 for ollama, 3 for openrouter)")
    parser.add_argument("--num-ctx", type=int, default=OLLAMA_NUM_CTX)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--eval-model", type=str, default="")
    parser.add_argument("--skip-llm-judge", action="store_true", help="Run deterministic checks only")
    args = parser.parse_args()

    provider = args.provider
    if provider == "auto":
        try:
            OllamaClient().ensure_running()
            provider = "ollama"
        except Exception:
            provider = "openrouter" if OPENROUTER_API_KEY else "ollama"
    eval_model = args.eval_model or (OLLAMA_MODEL if provider == "ollama" else DEFAULT_EVAL_MODEL)
    batch_size = args.batch_size if args.batch_size > 0 else (3 if provider == "ollama" else 15)
    max_workers = args.max_workers if args.max_workers > 0 else (1 if provider == "ollama" else 3)

    with args.input.open("r", encoding="utf-8", newline="") as f:
        reqs = list(csv.DictReader(f))
    if args.limit > 0:
        reqs = reqs[: args.limit]

    with args.predictions.open("r", encoding="utf-8", newline="") as f:
        preds = {r["case_id"]: r for r in csv.DictReader(f)}

    db = CampaignDatabase(DATASET_DIR)
    tracker = UsageTracker()
    tracker.load_existing()

    verdicts_by_id: Dict[str, Dict[str, Any]] = {}
    if args.skip_llm_judge:
        for req in reqs:
            cid = req["case_id"]
            det = validate_case_plan(req, preds.get(cid, {}), db)
            verdicts_by_id[cid] = {
                "case_id": cid,
                "verdict": "PASS" if det["valid"] and not det["warnings"] else ("PASS_WITH_NOTES" if det["valid"] else "FAIL"),
                "evidence_ok": det["valid"],
                "reasoning_ok": det["valid"],
                "decision_ok": det["valid"],
                "deterministic_valid": det["valid"],
                "deterministic_warnings": det["warnings"],
                "reason": "All deterministic budget, eligibility, cap, secondary limit, and cutoff checks passed." if det["valid"] else "; ".join(det["errors"]),
                "relevant_steps": ["scope & brief check", "cutoff filtering", "metric & limit verification", "budget reconciliation"],
            }
    else:
        client = build_llm_client(provider, tracker=tracker, model=eval_model, num_ctx=args.num_ctx)
        if isinstance(client, OllamaClient):
            client.ensure_running(eval_model)
        batches = [reqs[i : i + batch_size] for i in range(0, len(reqs), batch_size)]
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            futs = [pool.submit(evaluate_batch, b, preds, db, client, eval_model) for b in batches]
            done_cnt = 0
            for fut in as_completed(futs):
                for ev in fut.result():
                    verdicts_by_id[ev["case_id"]] = ev
                    done_cnt += 1
                print(f"Evaluated {done_cnt}/{len(reqs)} cases", flush=True)

    pass_cnt = sum(1 for v in verdicts_by_id.values() if v.get("verdict") == "PASS")
    notes_cnt = sum(1 for v in verdicts_by_id.values() if v.get("verdict") == "PASS_WITH_NOTES")
    fail_cnt = sum(1 for v in verdicts_by_id.values() if v.get("verdict") == "FAIL")

    lines = [
        "# Campaign Agent Evaluation Report",
        "",
        f"- **Scored cases evaluated:** {len(reqs)}",
        f"- **PASS:** {pass_cnt}",
        f"- **PASS_WITH_NOTES:** {notes_cnt}",
        f"- **FAIL:** {fail_cnt}",
        f"- **Evaluator model:** `{eval_model if not args.skip_llm_judge else 'deterministic-only'}`",
        "",
        "## Per-Case Verdicts",
        "",
        "| case_id | Verdict | Evidence | Reasoning | Decision | Reason & Relevant Steps |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for req in reqs:
        cid = req["case_id"]
        v = verdicts_by_id.get(cid, {"verdict": "FAIL", "reason": "Missing verdict"})
        steps = ", ".join(v.get("relevant_steps") or [])
        reason = str(v.get("reason") or "").replace("|", "/").replace("\n", " ")
        if steps:
            reason = f"{reason} (Steps: {steps})"
        lines.append(
            f"| `{cid}` | **{v.get('verdict')}** | {v.get('evidence_ok')} | {v.get('reasoning_ok')} | {v.get('decision_ok')} | {reason} |"
        )
    lines.append("")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines), encoding="utf-8", newline="\n")

    from main import write_usage_report
    write_usage_report(tracker, len(reqs), EVAL_DIR / "usage_report.md")
    print(f"Wrote {args.out_md}: PASS={pass_cnt}, PASS_WITH_NOTES={notes_cnt}, FAIL={fail_cnt}", flush=True)


if __name__ == "__main__":
    main()
