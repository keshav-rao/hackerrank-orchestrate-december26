"""SQLite and campaign brief retrieval tools with strict as_of cutoff enforcement."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import BRIEFS_DIR, DATASET_DIR


def _fmt_ms(ms: int) -> str:
    """Format milliseconds into MM:SS or MM:SS.d matching sample_output conventions."""
    sec = ms / 1000.0
    mins = int(sec // 60)
    rem = sec - mins * 60
    if abs(rem - round(rem)) < 1e-6:
        return f"{mins:02d}:{int(round(rem)):02d}"
    return f"{mins:02d}:{rem:04.1f}"


def _eval_secondary(
    numerator: Optional[int],
    denominator: Optional[int],
    operator: str,
    limit_pct: Optional[float],
    settles_on: Optional[str],
    as_of: str,
) -> Tuple[Optional[float], str, Optional[bool]]:
    """Compute secondary metric percentage, status, and limit compliance."""
    if numerator is None or (settles_on and settles_on > as_of):
        return None, "pending", None
    if denominator is None or denominator <= 0:
        return None, "unavailable", None
    val = round(100.0 * numerator / denominator, 2)
    meets: Optional[bool] = None
    if limit_pct is not None:
        if operator == "<=":
            meets = val <= float(limit_pct) + 1e-9
        elif operator == ">=":
            meets = val >= float(limit_pct) - 1e-9
    return val, "confirmed", meets


class CampaignDatabase:
    """Read-only accessor for all campaign briefs and SQLite tables."""

    def __init__(self, dataset_dir: Path = DATASET_DIR) -> None:
        self.dataset_dir = Path(dataset_dir)
        self._conns: Dict[str, sqlite3.Connection] = {}
        self._brief_index = self._index_briefs()
        self._valid_source_ids: Optional[Dict[str, str]] = None

    def _conn(self, name: str) -> sqlite3.Connection:
        if name not in self._conns:
            db_path = self.dataset_dir / f"{name}.sqlite"
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
            con.row_factory = sqlite3.Row
            self._conns[name] = con
        return self._conns[name]

    def _index_briefs(self) -> Dict[str, Path]:
        idx: Dict[str, Path] = {}
        briefs_dir = self.dataset_dir / "campaign_briefs"
        for p in sorted(briefs_dir.glob("*.md")):
            txt = p.read_text(encoding="utf-8")
            m = re.search(r"Campaign ID\*\*?\s*`([^`]+)`", txt)
            if m:
                idx[m.group(1)] = p
        return idx

    def get_campaign_brief(self, campaign_id: str) -> Dict[str, Any]:
        p = self._brief_index.get(campaign_id)
        if not p:
            return {"campaign_id": campaign_id, "found": False, "content": ""}
        return {
            "campaign_id": campaign_id,
            "found": True,
            "file": str(p.relative_to(self.dataset_dir)).replace("\\", "/"),
            "content": p.read_text(encoding="utf-8"),
        }

    def get_case_scopes(self, case_id: str, campaign_id: Optional[str] = None) -> Dict[str, Any]:
        con_cs = self._conn("case_scopes")
        client_rows = [
            dict(r)
            for r in con_cs.execute(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
                (case_id,),
            ).fetchall()
        ]
        peer_rows: List[Dict[str, Any]] = []
        if campaign_id:
            con_a = self._conn("ads")
            peer_ad_ids = [
                r["ad_id"]
                for r in con_a.execute(
                    "SELECT ad_id FROM ads WHERE campaign_id = ? AND ad_source = 'peer'",
                    (campaign_id,),
                ).fetchall()
            ]
            if peer_ad_ids:
                con_d = self._conn("delivery_report")
                ph = ",".join("?" * len(peer_ad_ids))
                peer_scope_ids = sorted(
                    {
                        r["scope_id"]
                        for r in con_d.execute(
                            f"SELECT DISTINCT scope_id FROM delivery_report WHERE ad_id IN ({ph})",
                            peer_ad_ids,
                        ).fetchall()
                    }
                )
                if peer_scope_ids:
                    sph = ",".join("?" * len(peer_scope_ids))
                    peer_rows = [
                        dict(r)
                        for r in con_cs.execute(
                            f"SELECT * FROM case_scopes WHERE scope_id IN ({sph}) AND case_id IS NULL ORDER BY scope_id",
                            peer_scope_ids,
                        ).fetchall()
                    ]
        return {
            "case_id": case_id,
            "client_scopes": client_rows,
            "peer_scopes": peer_rows,
        }

    def get_ads_and_limits(
        self,
        campaign_id: str,
        scope_ids: List[str],
        as_of: str,
    ) -> Dict[str, Any]:
        con_a = self._conn("ads")
        ads = []
        for r in con_a.execute(
            "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
            (campaign_id,),
        ).fetchall():
            d = dict(r)
            mp = d.get("media_path") or ""
            d["media_files"] = [x.strip() for x in mp.splitlines() if x.strip()]
            ads.append(d)

        active_limits: List[Dict[str, Any]] = []
        superseded_limits: List[Dict[str, Any]] = []
        future_effective_limits: List[Dict[str, Any]] = []

        if scope_ids:
            con_l = self._conn("ad_limits")
            ph = ",".join("?" * len(scope_ids))
            rows = [
                dict(r)
                for r in con_l.execute(
                    f"""
                    SELECT * FROM ad_limits
                    WHERE scope_id IN ({ph}) AND reported_on <= ?
                    ORDER BY scope_id, ad_id, effective_on DESC, reported_on DESC, limit_id DESC
                    """,
                    (*scope_ids, as_of),
                ).fetchall()
            ]
            seen_active: set = set()
            for r in rows:
                if r["effective_on"] > as_of:
                    future_effective_limits.append(r)
                else:
                    key = (r["scope_id"], r["ad_id"])
                    if key not in seen_active:
                        seen_active.add(key)
                        active_limits.append(r)
                    else:
                        superseded_limits.append(r)

        return {
            "campaign_id": campaign_id,
            "as_of": as_of,
            "ads": ads,
            "active_ad_limits": active_limits,
            "superseded_ad_limits": superseded_limits,
            "future_effective_ad_limits": future_effective_limits,
        }

    def query_performance(
        self,
        case_id: str,
        campaign_id: str,
        as_of: str,
        objective: str,
        success_event: str,
        secondary_metric: str,
        secondary_operator: str,
        secondary_limit_pct: Optional[float],
        outcome_value_usd: Optional[float] = None,
        incentive_cost_usd: Optional[float] = None,
    ) -> Dict[str, Any]:
        scopes_info = self.get_case_scopes(case_id, campaign_id)
        scope_map = {s["scope_id"]: s for s in scopes_info["client_scopes"]}
        peer_scope_map = {s["scope_id"]: s for s in scopes_info["peer_scopes"]}
        all_scope_ids = list(scope_map.keys()) + list(peer_scope_map.keys())
        if not all_scope_ids:
            return {"case_id": case_id, "deliveries": [], "aggregated_by_ad_scope": []}

        con_d = self._conn("delivery_report")
        con_o = self._conn("outcome_reports")
        con_s = self._conn("secondary_reports")
        con_a = self._conn("ads")

        ad_map = {
            r["ad_id"]: dict(r)
            for r in con_a.execute("SELECT * FROM ads WHERE campaign_id = ?", (campaign_id,)).fetchall()
        }

        ph = ",".join("?" * len(all_scope_ids))
        deliveries = [
            dict(r)
            for r in con_d.execute(
                f"""
                SELECT * FROM delivery_report
                WHERE scope_id IN ({ph}) AND delivery_date <= ?
                ORDER BY delivery_id
                """,
                (*all_scope_ids, as_of),
            ).fetchall()
        ]
        if not deliveries:
            return {"case_id": case_id, "deliveries": [], "aggregated_by_ad_scope": []}

        dids = [d["delivery_id"] for d in deliveries]
        dph = ",".join("?" * len(dids))

        # Latest outcome snapshot per (delivery_id, event) as of cutoff
        out_rows = [
            dict(r)
            for r in con_o.execute(
                f"""
                SELECT * FROM outcome_reports
                WHERE delivery_id IN ({dph}) AND reported_on <= ?
                ORDER BY delivery_id, event, reported_on DESC, report_id DESC
                """,
                (*dids, as_of),
            ).fetchall()
        ]
        latest_outcomes: Dict[Tuple[str, str], Dict[str, Any]] = {}
        all_outcomes_by_del: Dict[str, List[Dict[str, Any]]] = {}
        for r in out_rows:
            k = (r["delivery_id"], r["event"])
            if k not in latest_outcomes:
                latest_outcomes[k] = r
                all_outcomes_by_del.setdefault(r["delivery_id"], []).append(r)

        # Latest secondary snapshot per (delivery_id, metric) as of cutoff
        sec_rows = [
            dict(r)
            for r in con_s.execute(
                f"""
                SELECT * FROM secondary_reports
                WHERE delivery_id IN ({dph}) AND reported_on <= ?
                ORDER BY delivery_id, metric, reported_on DESC, report_id DESC
                """,
                (*dids, as_of),
            ).fetchall()
        ]
        latest_sec: Dict[Tuple[str, str], Dict[str, Any]] = {}
        all_sec_by_del: Dict[str, List[Dict[str, Any]]] = {}
        for r in sec_rows:
            k = (r["delivery_id"], r["metric"])
            if k not in latest_sec:
                latest_sec[k] = r
                all_sec_by_del.setdefault(r["delivery_id"], []).append(r)

        per_delivery: List[Dict[str, Any]] = []
        pool_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

        for d in deliveries:
            did = d["delivery_id"]
            sid = d["scope_id"]
            aid = d["ad_id"]
            is_peer = sid in peer_scope_map
            sc = peer_scope_map.get(sid) or scope_map.get(sid) or {}
            ad = ad_map.get(aid) or {}

            out_rep = latest_outcomes.get((did, success_event))
            sec_rep = latest_sec.get((did, secondary_metric))
            # If secondary_metric didn't match exact name, surface whatever secondary report exists for awareness
            other_secs = [s for s in all_sec_by_del.get(did, []) if s["metric"] != secondary_metric]
            funnel_reps = [o for o in all_outcomes_by_del.get(did, []) if o["event"] != success_event]

            q_count = out_rep["count"] if out_rep else None
            p_status = "unavailable"
            if out_rep:
                mdef = (out_rep.get("measurement_definition") or "").lower()
                if q_count is None or (out_rep.get("settles_on") and out_rep["settles_on"] > as_of) or "still open" in mdef:
                    p_status = "pending"
                elif "incomplete" in mdef or "partial" in mdef:
                    p_status = "partial_window"
                elif "placeholder" in mdef:
                    p_status = "unavailable"
                    q_count = None
                else:
                    p_status = "confirmed"

            spend = float(d["spend_usd"])
            cpo = round(spend / q_count, 2) if (q_count is not None and q_count > 0) else None
            outcomes_per_100 = round(100.0 * q_count / spend, 2) if (q_count is not None and spend > 0) else None
            net_val = None
            net_per_dollar = None
            if q_count is not None and outcome_value_usd is not None:
                eff_val = float(outcome_value_usd) - float(incentive_cost_usd or 0.0)
                net_val = round(q_count * eff_val - spend, 2)
                if spend > 0:
                    net_per_dollar = round(net_val / spend, 2)

            if objective == "cost_per_outcome":
                p_val = cpo
                p_unit = "USD"
            elif objective == "max_confirmed_outcomes":
                p_val = q_count
                p_unit = "count"
            elif objective == "net_value":
                p_val = net_val
                p_unit = "USD"
            else:
                p_val = cpo
                p_unit = "USD"

            if sec_rep:
                s_val, s_status, meets = _eval_secondary(
                    sec_rep["numerator"],
                    sec_rep["denominator"],
                    secondary_operator,
                    secondary_limit_pct,
                    sec_rep.get("settles_on"),
                    as_of,
                )
            else:
                s_val, s_status, meets = None, "unavailable", None

            row_obj = {
                "delivery_id": did,
                "scope_id": sid,
                "is_peer": is_peer,
                "region": sc.get("region"),
                "country": sc.get("country"),
                "scope_eligible": sc.get("eligible"),
                "scope_max_spend_usd": sc.get("max_spend_usd"),
                "ad_id": aid,
                "ad_source": ad.get("ad_source"),
                "brand": ad.get("brand"),
                "delivery_date": d["delivery_date"],
                "impressions": d["impressions"],
                "clicks": d["clicks"],
                "interactions": d["interactions"],
                "video_starts": d["video_starts"],
                "spend_usd": spend,
                "qualifying_outcomes": q_count,
                "outcomes_per_100_usd": outcomes_per_100,
                "outcome_report": out_rep,
                "funnel_and_other_outcomes": funnel_reps,
                "primary": {
                    "name": objective,
                    "value": p_val,
                    "unit": p_unit,
                    "status": p_status,
                },
                "net_value_per_dollar": net_per_dollar,
                "secondary_report": sec_rep,
                "other_secondary_reports": other_secs,
                "secondary": {
                    "name": secondary_metric,
                    "value": s_val,
                    "unit": "percent",
                    "status": s_status,
                    "operator": secondary_operator,
                    "limit": secondary_limit_pct,
                    "meets_limit": meets,
                },
            }
            per_delivery.append(row_obj)
            pool_groups.setdefault((aid, sid), []).append(row_obj)

        aggregated: List[Dict[str, Any]] = []
        for (aid, sid), items in sorted(pool_groups.items()):
            if len(items) == 1:
                x = items[0]
                aggregated.append(
                    {
                        "ad_variant_id": aid,
                        "scope_id": sid,
                        "is_peer": x["is_peer"],
                        "scope_eligible": x["scope_eligible"],
                        "scope_max_spend_usd": x["scope_max_spend_usd"],
                        "delivery_ids": [x["delivery_id"]],
                        "spend_usd": x["spend_usd"],
                        "qualifying_outcomes": x["qualifying_outcomes"],
                        "cost_per_outcome_usd": round(x["spend_usd"] / x["qualifying_outcomes"], 2)
                        if (x["qualifying_outcomes"] is not None and x["qualifying_outcomes"] > 0)
                        else None,
                        "outcomes_per_100_usd": x["outcomes_per_100_usd"],
                        "primary": x["primary"],
                        "secondary": x["secondary"],
                        "secondary_counts": {
                            "numerator": x["secondary_report"]["numerator"] if x["secondary_report"] else None,
                            "denominator": x["secondary_report"]["denominator"] if x["secondary_report"] else None,
                        },
                    }
                )
            else:
                tot_spend = round(sum(i["spend_usd"] for i in items), 2)
                all_p_confirmed = all(i["primary"]["status"] == "confirmed" and i["qualifying_outcomes"] is not None for i in items)
                tot_q = sum(i["qualifying_outcomes"] for i in items) if all_p_confirmed else None
                p_stat = "confirmed" if all_p_confirmed else (
                    "pending" if any(i["primary"]["status"] == "pending" for i in items) else "partial_window"
                )
                cpo = round(tot_spend / tot_q, 2) if (tot_q is not None and tot_q > 0) else None
                net_val = None
                if tot_q is not None and outcome_value_usd is not None:
                    eff_val = float(outcome_value_usd) - float(incentive_cost_usd or 0.0)
                    net_val = round(tot_q * eff_val - tot_spend, 2)
                if objective == "cost_per_outcome":
                    pv, pu = cpo, "USD"
                elif objective == "max_confirmed_outcomes":
                    pv, pu = tot_q, "count"
                else:
                    pv, pu = net_val, "USD"

                sec_reps = [i["secondary_report"] for i in items]
                if all(sr and sr["numerator"] is not None and sr["denominator"] is not None for sr in sec_reps):
                    tot_num = sum(sr["numerator"] for sr in sec_reps)
                    tot_den = sum(sr["denominator"] for sr in sec_reps)
                    sv, ss, sm = _eval_secondary(
                        tot_num, tot_den, secondary_operator, secondary_limit_pct, None, as_of
                    )
                else:
                    tot_num, tot_den = None, None
                    sv, ss = None, ("pending" if any(i["secondary"]["status"] == "pending" for i in items) else "unavailable")
                    sm = None

                aggregated.append(
                    {
                        "ad_variant_id": aid,
                        "scope_id": sid,
                        "is_peer": items[0]["is_peer"],
                        "scope_eligible": items[0]["scope_eligible"],
                        "scope_max_spend_usd": items[0]["scope_max_spend_usd"],
                        "delivery_ids": [i["delivery_id"] for i in items],
                        "spend_usd": tot_spend,
                        "qualifying_outcomes": tot_q,
                        "cost_per_outcome_usd": cpo,
                        "outcomes_per_100_usd": round(100.0 * tot_q / tot_spend, 2) if (tot_q is not None and tot_spend > 0) else None,
                        "primary": {"name": objective, "value": pv, "unit": pu, "status": p_stat},
                        "secondary": {
                            "name": secondary_metric,
                            "value": sv,
                            "unit": "percent",
                            "status": ss,
                            "operator": secondary_operator,
                            "limit": secondary_limit_pct,
                            "meets_limit": sm,
                        },
                        "secondary_counts": {"numerator": tot_num, "denominator": tot_den},
                    }
                )

        return {
            "case_id": case_id,
            "as_of": as_of,
            "deliveries": per_delivery,
            "aggregated_by_ad_scope": aggregated,
        }

    def get_ab_tests(
        self,
        case_id: str,
        campaign_id: str,
        as_of: str,
        success_event: str,
        secondary_metric: str,
        secondary_operator: str,
        secondary_limit_pct: Optional[float],
    ) -> List[Dict[str, Any]]:
        scopes_info = self.get_case_scopes(case_id, campaign_id)
        scope_ids = [s["scope_id"] for s in scopes_info["client_scopes"]] + [
            s["scope_id"] for s in scopes_info["peer_scopes"]
        ]
        if not scope_ids:
            return []
        con_d = self._conn("delivery_report")
        ph = ",".join("?" * len(scope_ids))
        dids = [
            r["delivery_id"]
            for r in con_d.execute(
                f"SELECT delivery_id FROM delivery_report WHERE scope_id IN ({ph})",
                scope_ids,
            ).fetchall()
        ]
        if not dids:
            return []

        con_ab = self._conn("ab_tests")
        dph = ",".join("?" * len(dids))
        comp_ids = sorted(
            {
                r["comparison_id"]
                for r in con_ab.execute(
                    f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({dph}) AND reported_on <= ?",
                    (*dids, as_of),
                ).fetchall()
            }
        )
        if not comp_ids:
            return []

        perf = self.query_performance(
            case_id=case_id,
            campaign_id=campaign_id,
            as_of=as_of,
            objective="cost_per_outcome",
            success_event=success_event,
            secondary_metric=secondary_metric,
            secondary_operator=secondary_operator,
            secondary_limit_pct=secondary_limit_pct,
        )
        perf_by_did = {d["delivery_id"]: d for d in perf["deliveries"]}

        results: List[Dict[str, Any]] = []
        for cid in comp_ids:
            arm_rows = [
                dict(r)
                for r in con_ab.execute(
                    "SELECT * FROM ab_tests WHERE comparison_id = ? AND reported_on <= ? ORDER BY arm_id, delivery_id",
                    (cid, as_of),
                ).fetchall()
            ]
            arms_grouped: Dict[str, List[Dict[str, Any]]] = {}
            for ar in arm_rows:
                arms_grouped.setdefault(ar["arm_id"], []).append(ar)

            arms_summary = []
            for arm_id, rows in sorted(arms_grouped.items()):
                arm_dids = [r["delivery_id"] for r in rows]
                arm_perfs = [perf_by_did[did] for did in arm_dids if did in perf_by_did]
                tot_spend = round(sum(p["spend_usd"] for p in arm_perfs), 2)
                tot_q = (
                    sum(p["qualifying_outcomes"] for p in arm_perfs)
                    if arm_perfs and all(p["qualifying_outcomes"] is not None for p in arm_perfs)
                    else None
                )
                cpo = round(tot_spend / tot_q, 2) if (tot_q and tot_q > 0) else None
                secs = [p["secondary_report"] for p in arm_perfs]
                if secs and all(s and s["numerator"] is not None and s["denominator"] is not None for s in secs):
                    num = sum(s["numerator"] for s in secs)
                    den = sum(s["denominator"] for s in secs)
                    s_val, s_stat, s_meets = _eval_secondary(
                        num, den, secondary_operator, secondary_limit_pct, None, as_of
                    )
                else:
                    num, den = None, None
                    s_val, s_stat, s_meets = None, "pending", None

                arms_summary.append(
                    {
                        "arm_id": arm_id,
                        "delivery_ids": arm_dids,
                        "ad_ids": sorted({p["ad_id"] for p in arm_perfs}),
                        "scope_ids": sorted({p["scope_id"] for p in arm_perfs}),
                        "assignment_method": rows[0]["assignment_method"],
                        "changed_element": rows[0]["changed_element"],
                        "held_fixed": rows[0]["held_fixed"],
                        "reported_on": rows[0]["reported_on"],
                        "spend_usd": tot_spend,
                        "qualifying_outcomes": tot_q,
                        "cost_per_outcome_usd": cpo,
                        "secondary_numerator": num,
                        "secondary_denominator": den,
                        "secondary_rate_pct": s_val,
                        "secondary_status": s_stat,
                        "meets_secondary_limit": s_meets,
                    }
                )
            results.append({"comparison_id": cid, "arms": arms_summary})
        return results

    def get_video_segments(self, delivery_ids: List[str], as_of: str) -> List[Dict[str, Any]]:
        if not delivery_ids:
            return []
        con_v = self._conn("video_segment_metrics")
        ph = ",".join("?" * len(delivery_ids))
        rows = [
            dict(r)
            for r in con_v.execute(
                f"""
                SELECT * FROM video_segment_metrics
                WHERE delivery_id IN ({ph}) AND reported_on <= ?
                ORDER BY delivery_id, segment_start_ms
                """,
                (*delivery_ids, as_of),
            ).fetchall()
        ]
        for r in rows:
            r["timestamp_range"] = f"{_fmt_ms(r['segment_start_ms'])}–{_fmt_ms(r['segment_end_ms'])}"
            ps = r["playbacks_at_start"]
            pe = r["playbacks_at_end"]
            cc = r["cta_clicks"]
            r["retention_pct"] = round(100.0 * pe / ps, 2) if ps > 0 else None
            r["cta_clicks_per_100_playbacks"] = round(100.0 * cc / ps, 2) if (ps > 0 and cc is not None) else None
        return rows

    def get_source_date_map(self) -> Dict[str, Optional[str]]:
        """Map every known source_id in SQLite/CSVs to its reported_on date (or None if undated)."""
        if self._valid_source_ids is not None:
            return self._valid_source_ids
        m: Dict[str, Optional[str]] = {}
        for r in self._conn("outcome_reports").execute("SELECT report_id, reported_on FROM outcome_reports"):
            m[r["report_id"]] = r["reported_on"]
        for r in self._conn("secondary_reports").execute("SELECT report_id, reported_on FROM secondary_reports"):
            m[r["report_id"]] = r["reported_on"]
        for r in self._conn("ad_limits").execute("SELECT limit_id, reported_on FROM ad_limits"):
            m[r["limit_id"]] = r["reported_on"]
        for r in self._conn("ab_tests").execute("SELECT DISTINCT comparison_id, reported_on FROM ab_tests"):
            m[r["comparison_id"]] = r["reported_on"]
        for r in self._conn("video_segment_metrics").execute("SELECT segment_report_id, reported_on FROM video_segment_metrics"):
            m[r["segment_report_id"]] = r["reported_on"]
        for r in self._conn("delivery_report").execute("SELECT delivery_id, delivery_date FROM delivery_report"):
            m[r["delivery_id"]] = r["delivery_date"]
        for r in self._conn("case_scopes").execute("SELECT scope_id FROM case_scopes"):
            m[r["scope_id"]] = None
        for r in self._conn("ads").execute("SELECT ad_id FROM ads"):
            m[r["ad_id"]] = None
        for cid in self._brief_index:
            m[cid] = None
        self._valid_source_ids = m
        return m


TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_campaign_brief",
            "description": "Retrieve the campaign brief markdown for a campaign_id (goal, audience, qualifying outcome, budget, deadline).",
            "parameters": {
                "type": "object",
                "properties": {"campaign_id": {"type": "string"}},
                "required": ["campaign_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_case_scopes",
            "description": "Retrieve all client scopes (with eligibility and max_spend_usd) for case_id, plus any peer scopes for campaign_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "campaign_id": {"type": "string"},
                },
                "required": ["case_id", "campaign_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ads_and_limits",
            "description": "Retrieve campaign and peer ads (copy, CTA, media_files) and ad_limits filtered by reported_on <= as_of and split into active vs future/superseded.",
            "parameters": {
                "type": "object",
                "properties": {
                    "campaign_id": {"type": "string"},
                    "scope_ids": {"type": "array", "items": {"type": "string"}},
                    "as_of": {"type": "string"},
                },
                "required": ["campaign_id", "scope_ids", "as_of"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_performance",
            "description": "Query delivery, outcome_reports, and secondary_reports up to as_of. Returns per-delivery and pooled (ad, scope) primary and secondary metrics.",
            "parameters": {
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "campaign_id": {"type": "string"},
                    "as_of": {"type": "string"},
                    "objective": {"type": "string"},
                    "success_event": {"type": "string"},
                    "secondary_metric": {"type": "string"},
                    "secondary_operator": {"type": "string"},
                    "secondary_limit_pct": {"type": ["number", "null"]},
                    "outcome_value_usd": {"type": ["number", "null"]},
                    "incentive_cost_usd": {"type": ["number", "null"]},
                },
                "required": ["case_id", "campaign_id", "as_of", "objective", "success_event", "secondary_metric", "secondary_operator"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ab_tests",
            "description": "Retrieve completed A/B comparisons reported by as_of with arm-level deliveries, changed elements, held fixed factors, and performance.",
            "parameters": {
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "campaign_id": {"type": "string"},
                    "as_of": {"type": "string"},
                    "success_event": {"type": "string"},
                    "secondary_metric": {"type": "string"},
                    "secondary_operator": {"type": "string"},
                    "secondary_limit_pct": {"type": ["number", "null"]},
                },
                "required": ["case_id", "campaign_id", "as_of", "success_event", "secondary_metric", "secondary_operator"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_video_segments",
            "description": "Query video_segment_metrics reported by as_of for the given delivery_ids (timestamps, playbacks, retention, CTA clicks per 100 playbacks).",
            "parameters": {
                "type": "object",
                "properties": {
                    "delivery_ids": {"type": "array", "items": {"type": "string"}},
                    "as_of": {"type": "string"},
                },
                "required": ["delivery_ids", "as_of"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_creative_media",
            "description": "Inspect the image or video asset(s) for an ad_id using the VLM visual analyzer (or cached VLM analysis) with an optional specific focus question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ad_id": {"type": "string"},
                    "focus": {"type": ["string", "null"]},
                },
                "required": ["ad_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_plan",
            "description": "Run deterministic checks on a candidate campaign plan JSON against budget, eligibility, scope/ad caps, secondary limits, and as_of citations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "plan": {"type": "object"},
                },
                "required": ["case_id", "plan"],
            },
        },
    },
]
