"""Campaign Planner Agent: tool-calling + evidence-grounded batched reasoning + verification."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

from config import DEFAULT_AGENT_MODEL, UsageTracker
from llm_client import OpenRouterClient, extract_json_from_text
from tools.db_tools import TOOL_DEFINITIONS, CampaignDatabase
from tools.media_tools import MediaInspector
from tools.validator import validate_case_plan


SYSTEM_PROMPT = """You are a senior performance marketing strategist and quantitative media-buying AI agent.
Your task is to turn retrieved campaign briefs, delivery/outcome/secondary reports, ad limits, A/B comparisons, video segment metrics, and VLM-inspected creative assets into exact, audit-ready campaign allocation plans.

STRICT RULES:
1. CUTOFF (as_of): Use ONLY evidence with reported_on <= as_of and ad_limits with effective_on <= as_of. Never cite or rely on future-dated reports or future-effective limits.
2. ELIGIBILITY & CAPS:
   - Fund ONLY client scopes (belonging to case_id) where eligible == 1. Never fund eligible == 0 or peer ads (ad_source == 'peer').
   - Total allocation in each scope_id must be <= case_scopes.max_spend_usd (if non-null).
   - Each (ad_variant_id, scope_id) allocation must be <= active ad_limits.max_spend_usd (if present) and <= remaining_capacity rules if stated.
   - Read ad_limits.reason carefully: it may specify indivisible fixed-block quotes ("No partial placement"), signed per-order contribution terms, or market/creative restrictions.
   - Check creative compliance rules in the question (e.g. image crop rules, displayed addresses, language match with scope.language).
   - If the top qualifying ad in a scope hits an ad-specific cap below the scope cap, remaining scope room may go to the next-best qualifying ad in that scope.
   - Sum(allocation_usd) + unallocated_budget_usd MUST equal budget_usd exactly. unallocated_budget_usd is computed from rollout allocations ONLY (do NOT subtract proposed future test budgets).
3. SECONDARY METRIC PROTECTION:
   - Evaluate secondary_metric using secondary_operator ('<=' or '>=') and secondary_limit_pct.
   - Do NOT fund an option whose settled secondary metric violates the limit (meets_limit == false), or whose secondary status is pending/unavailable (unless the question explicitly defines a worst-case/projected decision rule that clears).
   - Watch for special rules in the question (e.g., strict inequality, worst-case unresolved count bounds, +1 stress tests, or projected indivisible blocks).
4. OBJECTIVE OPTIMIZATION:
   - cost_per_outcome: prioritize lowest cost per qualifying outcome among eligible, limit-clearing options.
   - max_confirmed_outcomes: maximize qualifying outcomes (or projected whole outcomes when specified) within budget and caps.
   - net_value: compute net value carefully per question instructions (outcome_value_usd or signed contribution minus incentive_cost_usd per qualifying outcome, times outcomes, minus media spend). Only fund positive net value options; leave budget unallocated otherwise.
5. OUTPUT FORMAT:
   Return a JSON object (or JSON array when asked for a batch) with these exact fields per case:
   - case_id: string
   - allocations_json: array of {"ad_variant_id": "...", "scope": {"scope_id": "..."}, "allocation_usd": number}
   - unallocated_budget_usd: number (use int if whole dollar, else float)
   - decision_metrics_json: array of {"ad_variant_id": "...", "scope": {"scope_id": "..."}, "spend_usd": number, "qualifying_outcomes": int|null, "primary": {"name": "...", "value": number|null, "unit": "USD"|"count", "status": "confirmed"|"pending"|"unavailable"|"partial_window"|"projected"}, "secondary": {"name": "...", "value": number|null, "unit": "percent", "status": "confirmed"|"pending"|"unavailable"|"partial_window"|"projected", "operator": "<="|">=", "limit": number, "meets_limit": true|false|null}}
   - creative_recommendations_json: array of {"ad_variant_id": string|null, "element": "...", "proposed_change": "...", "reference": "...", "reason": "...", "source_id": "..."} (use [] if none needed)
   - comparisons_json: array of comparison objects:
     * Completed A/B test: {"status": "analyzed", "comparison_id": "ab-test_...", "arms": [...], "varied": [...], "held_fixed": [...], "finding": "..."}
     * Proposed future test: {"status": "proposed", "comparison_id": null, "arms": [...], "varied": [...], "held_fixed": [...], "decision_rule": "...", plus "estimated_cost_usd", "available_for_test_usd", "fits_budget" when test prices given, and "fits_deadline" when test date/deadline given}
     (use [] if no completed comparison and no proposed test requested)
   - evidence_refs_json: array of {"source_id": "...", "detail": "..."} citing only valid IDs with reported_on <= as_of
   - rationale: concise 2-5 sentence explanation answering every specific question/calculation asked in the prompt.
"""


class CampaignPlannerAgent:
    """Orchestrates tool retrieval, VLM media inspection, LLM reasoning, and validation."""

    def __init__(
        self,
        db: CampaignDatabase,
        media: MediaInspector,
        client: OpenRouterClient,
        model: str = DEFAULT_AGENT_MODEL,
        tracker: Optional[UsageTracker] = None,
    ) -> None:
        self.db = db
        self.media = media
        self.client = client
        self.model = model
        self.tracker = tracker

    def gather_case_dossier(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Execute all deterministic DB & VLM retrieval tools for one request."""
        case_id = req["case_id"]
        campaign_id = req["campaign_id"]
        as_of = req["as_of"]
        ov = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") not in (None, "") else None
        ic = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") not in (None, "") else None
        lim = float(req["secondary_limit_pct"]) if req.get("secondary_limit_pct") not in (None, "") else None

        brief = self.db.get_campaign_brief(campaign_id)
        scopes = self.db.get_case_scopes(case_id, campaign_id)
        all_scope_ids = [s["scope_id"] for s in scopes["client_scopes"]] + [
            s["scope_id"] for s in scopes["peer_scopes"]
        ]
        ads_limits = self.db.get_ads_and_limits(campaign_id, all_scope_ids, as_of)
        perf = self.db.query_performance(
            case_id=case_id,
            campaign_id=campaign_id,
            as_of=as_of,
            objective=req["objective"],
            success_event=req["success_event"],
            secondary_metric=req["secondary_metric"],
            secondary_operator=req["secondary_operator"],
            secondary_limit_pct=lim,
            outcome_value_usd=ov,
            incentive_cost_usd=ic,
        )
        ab_tests = self.db.get_ab_tests(
            case_id=case_id,
            campaign_id=campaign_id,
            as_of=as_of,
            success_event=req["success_event"],
            secondary_metric=req["secondary_metric"],
            secondary_operator=req["secondary_operator"],
            secondary_limit_pct=lim,
        )
        dids = [d["delivery_id"] for d in perf["deliveries"]]
        video_segments = self.db.get_video_segments(dids, as_of)

        # Inspect media for ads appearing in deliveries, active limits, or peer ads
        relevant_ad_ids = sorted(
            {d["ad_id"] for d in perf["deliveries"]}
            | {a["ad_id"] for a in ads_limits["ads"] if a["ad_source"] == "peer"}
            | {l["ad_id"] for l in ads_limits["active_ad_limits"]}
        )
        media_notes: Dict[str, Any] = {}
        for aid in relevant_ad_ids:
            media_notes[aid] = self.media.inspect_ad_media(aid)

        return {
            "request": req,
            "campaign_brief": brief,
            "scopes": scopes,
            "active_ad_limits": ads_limits["active_ad_limits"],
            "future_effective_ad_limits": ads_limits["future_effective_ad_limits"],
            "performance": perf,
            "ab_tests": ab_tests,
            "video_segments": video_segments,
            "creatives_and_vlm": media_notes,
        }

    def _compact_dossier_for_llm(self, dossier: Dict[str, Any], include_brief: bool = True) -> Dict[str, Any]:
        """Trim verbose fields while keeping 100% of numbers, IDs, dates, reasons, and VLM findings."""
        perf = dossier["performance"]
        compact_deliveries = []
        for d in perf["deliveries"]:
            out_rep = d.get("outcome_report") or {}
            sec_rep = d.get("secondary_report") or {}
            entry: Dict[str, Any] = {
                "delivery_id": d["delivery_id"],
                "scope_id": d["scope_id"],
                "is_peer": d["is_peer"],
                "region": d["region"],
                "ad_id": d["ad_id"],
                "date": d["delivery_date"],
                "spend": d["spend_usd"],
                "impr": d["impressions"],
                "clicks": d["clicks"],
                "v_starts": d["video_starts"],
                "outcomes": d["qualifying_outcomes"],
                "p_status": d["primary"]["status"],
                "s_val": d["secondary"]["value"],
                "s_status": d["secondary"]["status"],
                "meets_limit": d["secondary"]["meets_limit"],
            }
            if out_rep:
                entry["out_rep"] = {
                    "id": out_rep.get("report_id"),
                    "settles_on": out_rep.get("settles_on"),
                    "def": out_rep.get("measurement_definition"),
                }
            if sec_rep:
                entry["sec_rep"] = {
                    "id": sec_rep.get("report_id"),
                    "num": sec_rep.get("numerator"),
                    "den": sec_rep.get("denominator"),
                    "settles_on": sec_rep.get("settles_on"),
                }
            if d.get("funnel_and_other_outcomes"):
                entry["other_outcomes"] = [
                    {
                        "id": o.get("report_id"),
                        "event": o.get("event"),
                        "count": o.get("count"),
                        "def": o.get("measurement_definition"),
                    }
                    for o in d["funnel_and_other_outcomes"]
                ]
            if d.get("other_secondary_reports"):
                entry["other_sec"] = [
                    {
                        "id": s.get("report_id"),
                        "metric": s.get("metric"),
                        "num": s.get("numerator"),
                        "den": s.get("denominator"),
                        "settles_on": s.get("settles_on"),
                    }
                    for s in d["other_secondary_reports"]
                ]
            compact_deliveries.append(entry)

        compact_creatives = {}
        for aid, info in dossier["creatives_and_vlm"].items():
            compact_creatives[aid] = {
                "ad_source": info.get("ad_source"),
                "brand": info.get("brand"),
                "ad_copy": info.get("ad_copy"),
                "cta": info.get("cta"),
                "vlm": info.get("media_analyses"),
            }

        # Precompute clear eligibility & cap table per client (ad, scope)
        active_lim_map = {
            (l["scope_id"], l["ad_id"]): l for l in dossier["active_ad_limits"]
        }
        scope_map = {s["scope_id"]: s for s in dossier["scopes"]["client_scopes"]}
        candidate_checks = []
        for row in perf["aggregated_by_ad_scope"]:
            if row["is_peer"]:
                continue
            sid = row["scope_id"]
            aid = row["ad_variant_id"]
            sc = scope_map.get(sid, {})
            lim = active_lim_map.get((sid, aid))
            eff_cap = sc.get("max_spend_usd")
            if lim and lim.get("max_spend_usd") is not None:
                eff_cap = min(eff_cap, lim["max_spend_usd"]) if eff_cap is not None else lim["max_spend_usd"]
            can_fund = (
                sc.get("eligible") == 1
                and (eff_cap is None or eff_cap > 0)
                and row["secondary"]["status"] == "confirmed"
                and row["secondary"]["meets_limit"] is True
            )
            candidate_checks.append(
                {
                    "ad_id": aid,
                    "scope_id": sid,
                    "eligible": sc.get("eligible") == 1,
                    "scope_cap": sc.get("max_spend_usd"),
                    "ad_cap": lim.get("max_spend_usd") if lim else None,
                    "ad_cap_reason": lim.get("reason") if lim else None,
                    "effective_cap": eff_cap,
                    "spend_usd": row["spend_usd"],
                    "qualifying_outcomes": row["qualifying_outcomes"],
                    "primary": row["primary"],
                    "secondary": row["secondary"],
                    "can_fund_by_confirmed_rules": can_fund,
                }
            )

        peer_perf = [row for row in perf["aggregated_by_ad_scope"] if row["is_peer"]]

        out: Dict[str, Any] = {
            "request": dossier["request"],
            "client_scopes": dossier["scopes"]["client_scopes"],
            "peer_scopes": dossier["scopes"]["peer_scopes"],
            "active_ad_limits": dossier["active_ad_limits"],
            "future_effective_ad_limits": dossier["future_effective_ad_limits"],
            "candidate_checks": candidate_checks,
            "peer_aggregated_performance": peer_perf,
            "deliveries": compact_deliveries,
            "ab_tests": dossier["ab_tests"],
            "video_segments": dossier["video_segments"],
            "creatives_and_vlm": compact_creatives,
        }
        if include_brief:
            out["campaign_brief"] = dossier["campaign_brief"]["content"]
        return out

    @staticmethod
    def _assemble_decision_metrics(dossier: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Build deterministic decision_metrics_json from SQLite aggregated client performance."""
        metrics: List[Dict[str, Any]] = []
        for row in dossier["performance"]["aggregated_by_ad_scope"]:
            if row["is_peer"]:
                continue
            metrics.append(
                {
                    "ad_variant_id": row["ad_variant_id"],
                    "scope": {"scope_id": row["scope_id"]},
                    "spend_usd": row["spend_usd"],
                    "qualifying_outcomes": row["qualifying_outcomes"],
                    "primary": row["primary"],
                    "secondary": row["secondary"],
                }
            )
        return metrics

    @staticmethod
    def _assemble_evidence_refs(dossier: Dict[str, Any], llm_refs: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, str]]:
        """Build cutoff-safe, DB-grounded evidence_refs_json combining key retrieved records."""
        req = dossier["request"]
        refs: List[Dict[str, str]] = []
        seen: set = set()

        def _add(sid: Optional[str], detail: str) -> None:
            if not sid or sid in seen:
                return
            seen.add(sid)
            refs.append({"source_id": str(sid), "detail": detail})

        _add(
            req["case_id"],
            f"Objective {req['objective']}, budget ${req['budget_usd']}, secondary {req['secondary_metric']} {req['secondary_operator']} {req.get('secondary_limit_pct')}%, cutoff {req['as_of']}.",
        )
        for sc in dossier["scopes"]["client_scopes"]:
            _add(
                sc["scope_id"],
                f"Region {sc.get('region')}, eligible={sc.get('eligible')}, cap=${sc.get('max_spend_usd')}, lang={sc.get('language')}.",
            )
        for lim in dossier["active_ad_limits"]:
            _add(lim["limit_id"], f"{lim['ad_id']} in {lim['scope_id']} cap=${lim.get('max_spend_usd')}: {lim.get('reason')}")
        for t in dossier["ab_tests"]:
            arm_ids = [a["arm_id"] for a in t.get("arms", [])]
            _add(t["comparison_id"], f"A/B test {t['comparison_id']} comparing {', '.join(arm_ids)}.")
        for vs in dossier["video_segments"]:
            _add(
                vs.get("segment_report_id"),
                f"Video segment {vs.get('timestamp_range')} on {vs.get('delivery_id')}: {vs.get('notes') or vs.get('segment_name') or 'retention/CTA metrics'}.",
            )
        for d in dossier["performance"]["deliveries"]:
            if d["is_peer"]:
                continue
            _add(d["delivery_id"], f"{d['ad_id']} in {d['scope_id']} on {d['delivery_date']}: spend ${d['spend_usd']}, {d['impressions']} impr, {d['clicks']} clicks.")
            if d.get("outcome_report"):
                o = d["outcome_report"]
                _add(o.get("report_id"), f"{o.get('event')} count={o.get('count')} (reported {o.get('reported_on')}).")
            if d.get("secondary_report"):
                s = d["secondary_report"]
                _add(s.get("report_id"), f"{s.get('metric')}: {s.get('numerator')}/{s.get('denominator')} (settles {s.get('settles_on')}).")
        for ref in llm_refs or []:
            if isinstance(ref, dict) and ref.get("source_id") and ref.get("detail"):
                _add(ref["source_id"], str(ref["detail"]))
        return refs

    def _finalize_plan(self, req: Dict[str, Any], dossier: Dict[str, Any], raw_plan: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize LLM output and deterministically reconcile budget, decision_metrics, and evidence_refs."""
        plan = dict(raw_plan)
        plan["case_id"] = req["case_id"]

        allocs = plan.get("allocations_json")
        if isinstance(allocs, str):
            allocs = json.loads(allocs)
        if not isinstance(allocs, list):
            allocs = []
        norm_allocs = []
        total_alloc = 0.0
        for a in allocs:
            if not isinstance(a, dict):
                continue
            sc = a.get("scope")
            sid = sc.get("scope_id") if isinstance(sc, dict) else (a.get("scope_id") or sc)
            amt = a.get("allocation_usd")
            try:
                amt_f = float(amt)
            except (TypeError, ValueError):
                continue
            if amt_f <= 0 or not a.get("ad_variant_id") or not sid:
                continue
            amt_clean: Any = int(round(amt_f)) if abs(amt_f - round(amt_f)) < 1e-6 else round(amt_f, 2)
            norm_allocs.append(
                {
                    "ad_variant_id": str(a["ad_variant_id"]),
                    "scope": {"scope_id": str(sid)},
                    "allocation_usd": amt_clean,
                }
            )
            total_alloc += float(amt_clean)

        budget_usd = float(req["budget_usd"])
        unalloc = round(budget_usd - total_alloc, 2)
        if abs(unalloc - round(unalloc)) < 1e-6:
            unalloc_clean: Any = int(round(unalloc))
        else:
            unalloc_clean = unalloc

        plan["allocations_json"] = norm_allocs
        plan["unallocated_budget_usd"] = unalloc_clean

        # Always ground decision_metrics_json & evidence_refs_json deterministically from SQLite
        plan["decision_metrics_json"] = self._assemble_decision_metrics(dossier)
        if not isinstance(plan.get("creative_recommendations_json"), list):
            plan["creative_recommendations_json"] = []
        if not isinstance(plan.get("comparisons_json"), list):
            plan["comparisons_json"] = []

        llm_refs = plan.get("evidence_refs_json") if isinstance(plan.get("evidence_refs_json"), list) else []
        plan["evidence_refs_json"] = self._assemble_evidence_refs(dossier, llm_refs)
        if not (plan.get("rationale") or "").strip():
            plan["rationale"] = f"Allocated ${total_alloc:g} of ${budget_usd:g} within eligible scopes and secondary limits."
        return plan

    def _dispatch_tool(self, name: str, args: Dict[str, Any], req: Dict[str, Any]) -> str:
        if name == "get_campaign_brief":
            res = self.db.get_campaign_brief(args["campaign_id"])
        elif name == "get_case_scopes":
            res = self.db.get_case_scopes(args["case_id"], args.get("campaign_id"))
        elif name == "get_ads_and_limits":
            res = self.db.get_ads_and_limits(args["campaign_id"], args["scope_ids"], args["as_of"])
        elif name == "query_performance":
            res = self.db.query_performance(
                case_id=args["case_id"],
                campaign_id=args["campaign_id"],
                as_of=args["as_of"],
                objective=args["objective"],
                success_event=args["success_event"],
                secondary_metric=args["secondary_metric"],
                secondary_operator=args["secondary_operator"],
                secondary_limit_pct=args.get("secondary_limit_pct"),
                outcome_value_usd=args.get("outcome_value_usd"),
                incentive_cost_usd=args.get("incentive_cost_usd"),
            )
        elif name == "get_ab_tests":
            res = self.db.get_ab_tests(
                case_id=args["case_id"],
                campaign_id=args["campaign_id"],
                as_of=args["as_of"],
                success_event=args["success_event"],
                secondary_metric=args["secondary_metric"],
                secondary_operator=args["secondary_operator"],
                secondary_limit_pct=args.get("secondary_limit_pct"),
            )
        elif name == "get_video_segments":
            res = self.db.get_video_segments(args["delivery_ids"], args["as_of"])
        elif name == "inspect_creative_media":
            res = self.media.inspect_ad_media(args["ad_id"], focus=args.get("focus"))
        elif name == "validate_plan":
            res = validate_case_plan(req, args["plan"], self.db)
        else:
            res = {"error": f"Unknown tool: {name}"}
        return json.dumps(res, ensure_ascii=False)

    def run_single_tool_agent(
        self,
        req: Dict[str, Any],
        initial_draft: Optional[Dict[str, Any]] = None,
        validation_errors: Optional[List[str]] = None,
        max_turns: int = 8,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Run interactive multi-turn tool-calling agent for a single request (with optional repair context)."""
        case_id = req["case_id"]
        dossier = self.gather_case_dossier(req)
        compact = self._compact_dossier_for_llm(dossier, include_brief=True)

        user_msg = (
            f"Solve marketing request {case_id}.\n"
            f"You may call tools (including inspect_creative_media with a specific focus if needed, and validate_plan) "
            f"to verify your plan before giving your final JSON response.\n\n"
            f"Retrieved initial evidence:\n{json.dumps(compact, ensure_ascii=False)}"
        )
        if initial_draft is not None and validation_errors:
            user_msg += (
                f"\n\nPREVIOUS DRAFT FAILED VALIDATION:\nErrors: {json.dumps(validation_errors)}\n"
                f"Previous draft: {json.dumps(initial_draft, ensure_ascii=False)}\n"
                f"Fix ALL errors, call validate_plan to confirm valid=true, then return ONLY the corrected JSON object."
            )
        else:
            user_msg += "\n\nCall validate_plan on your candidate plan before returning ONLY the final JSON object."

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        trace_steps: List[Dict[str, Any]] = []

        for turn in range(max_turns):
            resp = self.client.chat(
                model=self.model,
                messages=messages,
                stage="agent",
                case_ids=[case_id],
                tools=TOOL_DEFINITIONS,
                reasoning={"enabled": True},
                max_tokens=8192,
                note=f"single_agent_{case_id}_turn_{turn}",
            )
            msg = resp["choices"][0]["message"]
            assistant_entry: Dict[str, Any] = {"role": "assistant", "content": msg.get("content")}
            if msg.get("reasoning_details") is not None:
                assistant_entry["reasoning_details"] = msg["reasoning_details"]
            if msg.get("tool_calls"):
                assistant_entry["tool_calls"] = msg["tool_calls"]
            messages.append(assistant_entry)

            tool_calls = msg.get("tool_calls") or []
            trace_steps.append(
                {
                    "turn": turn,
                    "tool_calls": [tc["function"]["name"] for tc in tool_calls],
                    "has_content": bool(msg.get("content")),
                }
            )
            if not tool_calls:
                plan = extract_json_from_text(msg.get("content") or "")
                if isinstance(plan, list) and len(plan) == 1:
                    plan = plan[0]
                return plan, trace_steps

            for tc in tool_calls:
                fn = tc["function"]["name"]
                try:
                    fargs = json.loads(tc["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    fargs = {}
                tool_out = self._dispatch_tool(fn, fargs, req)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": tool_out,
                    }
                )

        # Fallback parse from last content if max_turns reached
        for m in reversed(messages):
            if m["role"] == "assistant" and m.get("content"):
                plan = extract_json_from_text(m["content"])
                if isinstance(plan, list) and len(plan) == 1:
                    plan = plan[0]
                return plan, trace_steps
        raise RuntimeError(f"Agent failed to produce final JSON for {case_id}")

    def run_batch(
        self,
        requests_batch: List[Dict[str, Any]],
        repair_on_invalid: bool = True,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Run tool retrieval + batched LLM reasoning + deterministic verification (+ repair if needed)."""
        dossiers = [self.gather_case_dossier(r) for r in requests_batch]
        case_ids = [r["case_id"] for r in requests_batch]

        # Group shared campaign briefs once per batch
        briefs_by_cid: Dict[str, str] = {}
        compact_cases = []
        for d in dossiers:
            cid = d["request"]["campaign_id"]
            if cid not in briefs_by_cid:
                briefs_by_cid[cid] = d["campaign_brief"]["content"]
            compact_cases.append(self._compact_dossier_for_llm(d, include_brief=False))

        if len(requests_batch) == 1:
            req0 = requests_batch[0]
            prompt = (
                f"Analyze marketing request {req0['case_id']}.\n"
                f"Use ONLY `candidate_checks` with `can_fund_by_confirmed_rules == true` (unless the question explicitly defines a worst-case/projected rule that passes) "
                f"and NEVER exceed `scope_cap` or `ad_cap` or total `budget_usd`={req0['budget_usd']}.\n"
                f"Note: `decision_metrics_json`, `unallocated_budget_usd`, and `evidence_refs_json` are populated automatically from SQLite, "
                f"so return ONLY a JSON object with these keys:\n"
                f"{{\"case_id\": \"{req0['case_id']}\", \"allocations_json\": [{{\"ad_variant_id\": \"...\", \"scope\": {{\"scope_id\": \"...\"}}, \"allocation_usd\": number}}], "
                f"\"creative_recommendations_json\": [...], \"comparisons_json\": [...], \"rationale\": \"2-4 concise sentences answering all questions\"}}\n\n"
                f"Campaign Brief:\n{briefs_by_cid.get(req0['campaign_id'], '')}\n\n"
                f"Evidence:\n{json.dumps(compact_cases[0], ensure_ascii=False)}"
            )
            resp = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                stage="agent",
                case_ids=case_ids,
                reasoning={"enabled": True},
                max_tokens=1536,
                response_format={"type": "json_object"},
                note=f"single_{case_ids[0]}",
            )
        else:
            prompt = (
                f"Analyze the following {len(requests_batch)} marketing requests carefully.\n"
                f"Each request includes its complete tool-retrieved SQLite evidence as of its `as_of` cutoff, "
                f"active and future ad_limits, candidate_checks, per-delivery metrics, A/B tests, video segments, and VLM visual analyses.\n\n"
                f"Campaign Briefs:\n{json.dumps(briefs_by_cid, ensure_ascii=False)}\n\n"
                f"Requests & Evidence:\n{json.dumps(compact_cases, ensure_ascii=False)}\n\n"
                f"Return ONLY a JSON array of exactly {len(requests_batch)} objects in the exact same order of case_ids: {case_ids}."
            )
            resp = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                stage="agent",
                case_ids=case_ids,
                reasoning={"enabled": True},
                max_tokens=16384,
                note=f"batch_{case_ids[0]}_to_{case_ids[-1]}",
            )
        msg = resp["choices"][0]["message"]
        raw = msg.get("content") or ""
        try:
            plans = extract_json_from_text(raw)
        except Exception:
            if len(requests_batch) > 1:
                mid = len(requests_batch) // 2
                p1, t1 = self.run_batch(requests_batch[:mid], repair_on_invalid=repair_on_invalid)
                p2, t2 = self.run_batch(requests_batch[mid:], repair_on_invalid=repair_on_invalid)
                return p1 + p2, t1 + t2
            raise

        if isinstance(plans, dict):
            plans = [plans]
        if not isinstance(plans, list) or len(plans) != len(requests_batch):
            if len(requests_batch) > 1:
                mid = len(requests_batch) // 2
                p1, t1 = self.run_batch(requests_batch[:mid], repair_on_invalid=repair_on_invalid)
                p2, t2 = self.run_batch(requests_batch[mid:], repair_on_invalid=repair_on_invalid)
                return p1 + p2, t1 + t2
            raise ValueError(f"Batch output length mismatch: expected {len(requests_batch)}, got {len(plans) if isinstance(plans, list) else type(plans)}")

        plan_by_id = {p.get("case_id"): p for p in plans if isinstance(p, dict)}
        final_plans: List[Dict[str, Any]] = []
        traces: List[Dict[str, Any]] = []

        for idx, req in enumerate(requests_batch):
            cid = req["case_id"]
            plan = self._finalize_plan(req, dossiers[idx], plan_by_id.get(cid) or plans[idx])
            val = validate_case_plan(req, plan, self.db)
            repaired = False
            repair_turns: List[Dict[str, Any]] = []
            if not val["valid"] and repair_on_invalid:
                # Try fast single-turn repair before multi-turn tool loop
                fix_prompt = (
                    f"Fix validation errors in plan for {cid}:\n"
                    f"Errors: {json.dumps(val['errors'])}\n"
                    f"Candidate checks: {json.dumps(compact_cases[idx]['candidate_checks'], ensure_ascii=False)}\n"
                    f"Previous allocations: {json.dumps(plan['allocations_json'], ensure_ascii=False)}\n"
                    f"Return ONLY valid JSON with corrected allocations_json, creative_recommendations_json, comparisons_json, rationale."
                )
                fix_resp = self.client.chat(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": fix_prompt},
                    ],
                    stage="agent",
                    case_ids=[cid],
                    max_tokens=1024,
                    response_format={"type": "json_object"},
                    note=f"fast_repair_{cid}",
                )
                try:
                    fixed = extract_json_from_text(fix_resp["choices"][0]["message"].get("content") or "")
                    if isinstance(fixed, list) and fixed:
                        fixed = fixed[0]
                    if isinstance(fixed, dict):
                        plan = self._finalize_plan(req, dossiers[idx], fixed)
                        val = validate_case_plan(req, plan, self.db)
                        repair_turns.append({"turn": 0, "tool_calls": ["fast_repair"], "has_content": True})
                        repaired = True
                except Exception:
                    pass
                if not val["valid"]:
                    raw_repaired, tool_turns = self.run_single_tool_agent(
                        req,
                        initial_draft=plan,
                        validation_errors=val["errors"],
                        max_turns=4,
                    )
                    plan = self._finalize_plan(req, dossiers[idx], raw_repaired)
                    val = validate_case_plan(req, plan, self.db)
                    repair_turns.extend(tool_turns)
                    repaired = True

            final_plans.append(plan)
            traces.append(
                {
                    "case_id": cid,
                    "campaign_id": req["campaign_id"],
                    "as_of": req["as_of"],
                    "tools_retrieved": [
                        "get_campaign_brief",
                        "get_case_scopes",
                        "get_ads_and_limits",
                        "query_performance",
                        "get_ab_tests",
                        "get_video_segments",
                        "inspect_creative_media",
                        "validate_plan",
                    ],
                    "repaired_with_tool_loop": repaired,
                    "repair_turns": repair_turns,
                    "validation": val,
                    "dossier_summary": {
                        "num_client_scopes": len(dossiers[idx]["scopes"]["client_scopes"]),
                        "num_deliveries": len(dossiers[idx]["performance"]["deliveries"]),
                        "num_ab_tests": len(dossiers[idx]["ab_tests"]),
                        "num_video_segments": len(dossiers[idx]["video_segments"]),
                        "num_creatives_inspected": len(dossiers[idx]["creatives_and_vlm"]),
                    },
                    "plan": plan,
                }
            )

        return final_plans, traces


def plan_to_csv_row(plan: Dict[str, Any]) -> Dict[str, str]:
    """Serialize a plan dict into compact single-line JSON CSV fields matching output.csv."""
    def _dump_json(val: Any) -> str:
        if isinstance(val, str):
            val = json.loads(val)
        return json.dumps(val if val is not None else [], ensure_ascii=False, separators=(",", ":"))

    unalloc = plan.get("unallocated_budget_usd", 0)
    if isinstance(unalloc, float) and unalloc.is_integer():
        unalloc = int(unalloc)

    return {
        "case_id": str(plan["case_id"]),
        "allocations_json": _dump_json(plan.get("allocations_json", [])),
        "unallocated_budget_usd": str(unalloc),
        "decision_metrics_json": _dump_json(plan.get("decision_metrics_json", [])),
        "creative_recommendations_json": _dump_json(plan.get("creative_recommendations_json", [])),
        "comparisons_json": _dump_json(plan.get("comparisons_json", [])),
        "evidence_refs_json": _dump_json(plan.get("evidence_refs_json", [])),
        "rationale": " ".join(str(plan.get("rationale", "")).split()),
    }
