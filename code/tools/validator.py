"""Deterministic constraint, schema, budget, and cutoff validator for campaign plans."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

from tools.db_tools import CampaignDatabase


REQUIRED_JSON_FIELDS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]


def _to_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    return float(val)


def validate_case_plan(
    request_row: Dict[str, Any],
    plan: Dict[str, Any],
    db: CampaignDatabase,
) -> Dict[str, Any]:
    """Validate one generated campaign plan against schema, math, eligibility, caps, and as_of."""
    errors: List[str] = []
    warnings: List[str] = []

    case_id = request_row["case_id"]
    campaign_id = request_row["campaign_id"]
    as_of = request_row["as_of"]
    budget_usd = float(request_row["budget_usd"])
    objective = request_row["objective"]
    success_event = request_row["success_event"]
    sec_metric = request_row["secondary_metric"]
    sec_op = request_row["secondary_operator"]
    sec_lim = _to_float(request_row.get("secondary_limit_pct"))
    ov_usd = _to_float(request_row.get("outcome_value_usd"))
    ic_usd = _to_float(request_row.get("incentive_cost_usd"))
    question_lower = (request_row.get("question") or "").lower()

    # 1. Check JSON arrays
    parsed: Dict[str, Any] = {}
    for field in REQUIRED_JSON_FIELDS:
        raw = plan.get(field)
        if isinstance(raw, str):
            try:
                val = json.loads(raw)
            except json.JSONDecodeError as e:
                errors.append(f"{field}: invalid JSON ({e})")
                val = []
        elif isinstance(raw, list):
            val = raw
        else:
            errors.append(f"{field}: must be a JSON array")
            val = []
        if not isinstance(val, list):
            errors.append(f"{field}: must be a JSON array of objects, got {type(val).__name__}")
            val = []
        parsed[field] = val

    allocs = parsed["allocations_json"]
    dms = parsed["decision_metrics_json"]
    crs = parsed["creative_recommendations_json"]
    cmps = parsed["comparisons_json"]
    evs = parsed["evidence_refs_json"]

    # 2. Check rationale & unallocated_budget_usd
    rationale = (plan.get("rationale") or "").strip()
    if not rationale:
        errors.append("rationale: missing or empty")

    try:
        unalloc = float(plan.get("unallocated_budget_usd"))
    except (TypeError, ValueError):
        errors.append("unallocated_budget_usd: not numeric")
        unalloc = -1.0

    if unalloc < -1e-6:
        errors.append(f"unallocated_budget_usd is negative ({unalloc})")

    # 3. Load ground-truth DB context as of cutoff
    scopes_info = db.get_case_scopes(case_id, campaign_id)
    client_scopes = {s["scope_id"]: s for s in scopes_info["client_scopes"]}
    all_scope_ids = list(client_scopes.keys())
    ads_limits = db.get_ads_and_limits(campaign_id, all_scope_ids, as_of)
    valid_ad_ids = {a["ad_id"]: a for a in ads_limits["ads"]}
    active_limits = {
        (lim["scope_id"], lim["ad_id"]): lim for lim in ads_limits["active_ad_limits"]
    }
    perf = db.query_performance(
        case_id=case_id,
        campaign_id=campaign_id,
        as_of=as_of,
        objective=objective,
        success_event=success_event,
        secondary_metric=sec_metric,
        secondary_operator=sec_op,
        secondary_limit_pct=sec_lim,
        outcome_value_usd=ov_usd,
        incentive_cost_usd=ic_usd,
    )
    perf_by_ad_scope = {
        (row["ad_variant_id"], row["scope_id"]): row
        for row in perf["aggregated_by_ad_scope"]
    }

    # 4. Validate allocations_json
    total_alloc = 0.0
    spend_by_scope: Dict[str, float] = {}
    seen_pairs: set = set()
    for idx, a in enumerate(allocs):
        if not isinstance(a, dict):
            errors.append(f"allocations_json[{idx}]: must be object")
            continue
        ad_id = a.get("ad_variant_id")
        sc_obj = a.get("scope") or {}
        scope_id = sc_obj.get("scope_id") if isinstance(sc_obj, dict) else None
        amt = a.get("allocation_usd")
        try:
            amt_f = float(amt)
        except (TypeError, ValueError):
            errors.append(f"allocations_json[{idx}]: allocation_usd not numeric ({amt})")
            continue
        if amt_f <= 0:
            errors.append(f"allocations_json[{idx}]: allocation_usd must be > 0, got {amt_f}")
        if (ad_id, scope_id) in seen_pairs:
            errors.append(f"allocations_json[{idx}]: duplicate (ad_variant_id={ad_id}, scope_id={scope_id})")
        seen_pairs.add((ad_id, scope_id))

        if ad_id not in valid_ad_ids:
            errors.append(f"allocations_json[{idx}]: unknown ad_variant_id {ad_id}")
        elif valid_ad_ids[ad_id]["ad_source"] == "peer":
            errors.append(f"allocations_json[{idx}]: cannot fund peer ad {ad_id}")

        if scope_id not in client_scopes:
            errors.append(f"allocations_json[{idx}]: scope_id {scope_id} does not belong to {case_id}")
        else:
            sc = client_scopes[scope_id]
            if sc["eligible"] != 1:
                errors.append(f"allocations_json[{idx}]: scope_id {scope_id} is ineligible (eligible=0)")
            if sc["max_spend_usd"] is not None and amt_f > float(sc["max_spend_usd"]) + 1e-6:
                errors.append(
                    f"allocations_json[{idx}]: allocation {amt_f} exceeds scope cap {sc['max_spend_usd']} for {scope_id}"
                )
        if (scope_id, ad_id) in active_limits:
            lim = active_limits[(scope_id, ad_id)]
            if lim["max_spend_usd"] is not None and amt_f > float(lim["max_spend_usd"]) + 1e-6:
                errors.append(
                    f"allocations_json[{idx}]: allocation {amt_f} exceeds active ad_limit {lim['max_spend_usd']} ({lim['limit_id']})"
                )

        # Secondary limit check on funded (ad, scope)
        p_row = perf_by_ad_scope.get((ad_id, scope_id))
        if p_row:
            sec = p_row["secondary"]
            if sec["status"] == "confirmed" and sec["meets_limit"] is False:
                errors.append(
                    f"allocations_json[{idx}]: funded ({ad_id}, {scope_id}) FAILS secondary limit ({sec['value']}% vs {sec_op} {sec_lim}%)"
                )
            elif sec["status"] in ("pending", "unavailable"):
                # Allow only if explicit exception/projected override, otherwise flag warning/error
                if "worst-case" not in question_lower and "unresolved" not in question_lower and "bundle" not in question_lower:
                    warnings.append(
                        f"allocations_json[{idx}]: funded ({ad_id}, {scope_id}) has secondary status={sec['status']}"
                    )

        total_alloc += amt_f
        if scope_id:
            spend_by_scope[scope_id] = spend_by_scope.get(scope_id, 0.0) + amt_f

    for sid, sp in spend_by_scope.items():
        sc = client_scopes.get(sid)
        if sc and sc["max_spend_usd"] is not None and sp > float(sc["max_spend_usd"]) + 1e-6:
            errors.append(f"Total allocation in {sid} ({sp}) exceeds scope max_spend_usd ({sc['max_spend_usd']})")

    if not math.isclose(total_alloc + unalloc, budget_usd, abs_tol=1e-4):
        errors.append(
            f"Budget mismatch: sum(allocations)={total_alloc} + unallocated={unalloc} != budget_usd={budget_usd}"
        )

    # 5. Validate decision_metrics_json structure
    for idx, dm in enumerate(dms):
        if not isinstance(dm, dict):
            errors.append(f"decision_metrics_json[{idx}]: must be object")
            continue
        for k in ("ad_variant_id", "scope", "primary", "secondary"):
            if k not in dm:
                errors.append(f"decision_metrics_json[{idx}]: missing '{k}'")
        sec = dm.get("secondary") or {}
        if isinstance(sec, dict) and "meets_limit" not in sec:
            errors.append(f"decision_metrics_json[{idx}].secondary: missing 'meets_limit'")

    # 6. Validate evidence_refs_json against source_ids and as_of cutoff
    src_dates = db.get_source_date_map()
    if not evs:
        warnings.append("evidence_refs_json is empty")
    for idx, ev in enumerate(evs):
        if not isinstance(ev, dict):
            errors.append(f"evidence_refs_json[{idx}]: must be object")
            continue
        sid = ev.get("source_id")
        if not sid:
            errors.append(f"evidence_refs_json[{idx}]: missing source_id")
        elif sid == case_id:
            continue
        elif sid not in src_dates:
            warnings.append(f"evidence_refs_json[{idx}]: unrecognized source_id '{sid}'")
        else:
            rdate = src_dates[sid]
            if rdate and rdate > as_of:
                errors.append(
                    f"evidence_refs_json[{idx}]: source_id '{sid}' has date {rdate} > as_of {as_of} (cutoff violation!)"
                )

    # 7. Soft checks for comparisons_json and creative_recommendations_json
    ab_tests = db.get_ab_tests(
        case_id=case_id,
        campaign_id=campaign_id,
        as_of=as_of,
        success_event=success_event,
        secondary_metric=sec_metric,
        secondary_operator=sec_op,
        secondary_limit_pct=sec_lim,
    )
    if ab_tests and not cmps:
        warnings.append(f"Completed A/B test(s) exist ({[t['comparison_id'] for t in ab_tests]}) but comparisons_json is empty")

    for idx, c in enumerate(cmps):
        if not isinstance(c, dict):
            continue
        if c.get("status") == "proposed":
            if "decision_rule" not in c or not c.get("decision_rule"):
                warnings.append(f"comparisons_json[{idx}]: proposed test missing decision_rule")
            if ("setup fee" in question_lower or "per arm" in question_lower or "media for each arm" in question_lower) and "estimated_cost_usd" not in c:
                warnings.append(f"comparisons_json[{idx}]: question specifies test costs but estimated_cost_usd missing")

    return {
        "case_id": case_id,
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "budget_reconciliation": {
            "allocated_usd": round(total_alloc, 4),
            "unallocated_usd": round(unalloc, 4),
            "budget_usd": budget_usd,
        },
    }
