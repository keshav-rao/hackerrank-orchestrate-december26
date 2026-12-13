"""Configuration, paths, and token/cost usage tracking."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = REPO_ROOT / "code"
DATASET_DIR = REPO_ROOT / "dataset"
MEDIA_DIR = DATASET_DIR
BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
EVAL_DIR = CODE_DIR / "evaluation"
CACHE_DIR = CODE_DIR / ".cache"
TRACES_DIR = EVAL_DIR / "scored_traces"
OUTPUT_CSV = REPO_ROOT / "output.csv"

load_dotenv(REPO_ROOT / ".env")

LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "auto").strip().lower()  # "auto", "ollama", "openrouter"
VLM_PROVIDER = os.environ.get("VLM_PROVIDER", "openrouter").strip().lower()

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:4b-instruct")
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "6144"))
OLLAMA_THINK = os.environ.get("OLLAMA_THINK", "false").strip().lower() in ("1", "true", "yes")
OLLAMA_SHORTCUT = Path(
    os.environ.get(
        "OLLAMA_SHORTCUT",
        r"C:\Users\Keshav\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\Ollama.lnk",
    )
)
OLLAMA_APP_EXE = Path(
    os.environ.get(
        "OLLAMA_APP_EXE",
        r"C:\Users\Keshav\AppData\Local\Programs\Ollama\ollama app.exe",
    )
)

DEFAULT_AGENT_MODEL = os.environ.get(
    "OPENROUTER_AGENT_MODEL",
    OLLAMA_MODEL if LLM_PROVIDER == "ollama" else "nvidia/nemotron-3-ultra-550b-a55b:free",
)
DEFAULT_VLM_MODEL = os.environ.get("OPENROUTER_VLM_MODEL", "nvidia/nemotron-3.5-super-vl:free")
DEFAULT_EVAL_MODEL = os.environ.get(
    "OPENROUTER_EVAL_MODEL",
    OLLAMA_MODEL if LLM_PROVIDER == "ollama" else "nvidia/nemotron-3-ultra-550b-a55b:free",
)

# Fallback pricing per 1M tokens (USD) if API response does not include exact cost.
MODEL_PRICING_PER_M: Dict[str, Dict[str, float]] = {
    "qwen3:4b-instruct": {"prompt": 0.0, "completion": 0.0},
    "nvidia/nemotron-3-ultra-550b-a55b:free": {"prompt": 0.0, "completion": 0.0},
    "nvidia/nemotron-3.5-super-vl:free": {"prompt": 0.0, "completion": 0.0},
    "nvidia/nemotron-3.5-lightning:free": {"prompt": 0.0, "completion": 0.0},
    "google/gemma-4-26b-a4b-it:free": {"prompt": 0.0, "completion": 0.0},
    "google/gemma-4-31b-it:free": {"prompt": 0.0, "completion": 0.0},
    "qwen/qwen3.7-flash": {"prompt": 0.03, "completion": 0.13},
    "google/gemini-2.5-flash-lite": {"prompt": 0.10, "completion": 0.40},
    "anthropic/claude-haiku-5.5": {"prompt": 0.10, "completion": 0.50},
}


@dataclass
class CallUsageRecord:
    timestamp: float
    stage: str  # "vlm", "agent", "evaluator"
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    total_tokens: int
    cost_usd: float
    case_ids: List[str] = field(default_factory=list)
    note: str = ""


class UsageTracker:
    """Thread-safe accumulator for OpenRouter model calls, tokens, and costs."""

    def __init__(self, log_path: Optional[Path] = None) -> None:
        self._lock = threading.Lock()
        self.records: List[CallUsageRecord] = []
        self.log_path = log_path or (EVAL_DIR / "usage_events.jsonl")

    def reset_file(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("", encoding="utf-8")
        with self._lock:
            self.records.clear()

    def load_existing(self) -> None:
        if not self.log_path.exists():
            return
        with self._lock:
            self.records.clear()
            for line in self.log_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                self.records.append(CallUsageRecord(**d))

    def record(
        self,
        stage: str,
        provider: str,
        model: str,
        usage: Dict[str, Any],
        case_ids: Optional[List[str]] = None,
        note: str = "",
    ) -> CallUsageRecord:
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        tt = int(usage.get("total_tokens") or (pt + ct))
        rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        raw_cost = usage.get("cost")
        if raw_cost is not None:
            cost = float(raw_cost)
        else:
            p = MODEL_PRICING_PER_M.get(model, {"prompt": 0.0, "completion": 0.0})
            cost = (pt * p["prompt"] + ct * p["completion"]) / 1_000_000.0
        rec = CallUsageRecord(
            timestamp=time.time(),
            stage=stage,
            provider=provider or "OpenRouter",
            model=model,
            prompt_tokens=pt,
            completion_tokens=ct,
            reasoning_tokens=rt,
            total_tokens=tt,
            cost_usd=cost,
            case_ids=list(case_ids or []),
            note=note,
        )
        with self._lock:
            self.records.append(rec)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
        return rec

    def summarize(self, total_requests: int = 500) -> Dict[str, Any]:
        with self._lock:
            recs = list(self.records)
        by_model: Dict[str, Dict[str, Any]] = {}
        for r in recs:
            key = (r.provider, r.model, r.stage)
            k_str = f"{r.provider}::{r.model}::{r.stage}"
            b = by_model.setdefault(
                k_str,
                {
                    "provider": r.provider,
                    "model": r.model,
                    "stage": r.stage,
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "reasoning_tokens": 0,
                    "total_tokens": 0,
                    "cost_usd": 0.0,
                },
            )
            b["calls"] += 1
            b["prompt_tokens"] += r.prompt_tokens
            b["completion_tokens"] += r.completion_tokens
            b["reasoning_tokens"] += r.reasoning_tokens
            b["total_tokens"] += r.total_tokens
            b["cost_usd"] += r.cost_usd

        tot_calls = sum(r.calls if hasattr(r, "calls") else 1 for r in recs)
        tot_in = sum(r.prompt_tokens for r in recs)
        tot_out = sum(r.completion_tokens for r in recs)
        tot_reas = sum(r.reasoning_tokens for r in recs)
        tot_tok = sum(r.total_tokens for r in recs)
        tot_cost = sum(r.cost_usd for r in recs)
        denom = max(total_requests, 1)
        return {
            "total_requests": total_requests,
            "total_calls": tot_calls,
            "total_prompt_tokens": tot_in,
            "total_completion_tokens": tot_out,
            "total_reasoning_tokens": tot_reas,
            "total_tokens": tot_tok,
            "avg_tokens_per_request": tot_tok / denom,
            "total_cost_usd": tot_cost,
            "avg_cost_per_request_usd": tot_cost / denom,
            "breakdown": list(by_model.values()),
        }
