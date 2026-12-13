"""OpenRouter LLM/VLM client with reasoning preservation, tool calling, and retries."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from config import (
    OLLAMA_APP_EXE,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_SHORTCUT,
    OLLAMA_THINK,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    UsageTracker,
)


class OpenRouterClient:
    """Thin, reliable OpenRouter chat completions client."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = OPENROUTER_BASE_URL,
        tracker: Optional[UsageTracker] = None,
        timeout: int = 180,
        max_retries: int = 6,
    ) -> None:
        self.api_key = api_key or OPENROUTER_API_KEY
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set. Put it in .env or environment.")
        self.base_url = base_url.rstrip("/")
        self.tracker = tracker
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()

    def chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        *,
        stage: str = "agent",
        case_ids: Optional[List[str]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        reasoning: Optional[Dict[str, Any]] = None,
        temperature: float = 0.0,
        max_tokens: int = 8192,
        response_format: Optional[Dict[str, Any]] = None,
        note: str = "",
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        if reasoning is not None:
            payload["reasoning"] = reasoning
        if response_format is not None:
            payload["response_format"] = response_format

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/interviewstreet/hackerrank-orchestrate-december26",
            "X-Title": "HackerRank Orchestrate Campaign Agent",
        }

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = self.session.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    wait = min(30.0, 2.0 ** attempt)
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                    time.sleep(wait)
                    continue
                if resp.status_code != 200:
                    raise RuntimeError(f"OpenRouter HTTP {resp.status_code}: {resp.text[:500]}")
                data = resp.json()
                if "error" in data and "choices" not in data:
                    code = data["error"].get("code")
                    if code in (429, 500, 502, 503, 504):
                        last_err = RuntimeError(str(data["error"]))
                        time.sleep(min(30.0, 2.0 ** attempt))
                        continue
                    raise RuntimeError(f"OpenRouter API error: {data['error']}")
                usage = data.get("usage") or {}
                provider = data.get("provider") or "OpenRouter"
                if self.tracker is not None:
                    self.tracker.record(
                        stage=stage,
                        provider=str(provider),
                        model=str(data.get("model") or model),
                        usage=usage,
                        case_ids=case_ids,
                        note=note,
                    )
                return data
            except (requests.RequestException, ValueError) as exc:
                last_err = exc
                time.sleep(min(30.0, 2.0 ** attempt))
        raise RuntimeError(f"OpenRouter request failed after {self.max_retries} retries: {last_err}")


def _resolve_ollama_launch_target() -> Optional[List[str]]:
    """Find the Ollama executable from shortcut target, default install path, or PATH."""
    if os.name == "nt" and OLLAMA_SHORTCUT.exists():
        try:
            res = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"(New-Object -ComObject WScript.Shell).CreateShortcut('{OLLAMA_SHORTCUT}').TargetPath",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            target = res.stdout.strip()
            if target and Path(target).exists():
                return [target]
        except Exception:
            pass
    if OLLAMA_APP_EXE.exists():
        return [str(OLLAMA_APP_EXE)]
    return ["ollama", "serve"]


class OllamaClient:
    """Local Ollama /api/chat client supporting explicit num_ctx, tool calls, and proxy bypass."""

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        default_model: str = OLLAMA_MODEL,
        num_ctx: int = OLLAMA_NUM_CTX,
        think: bool = OLLAMA_THINK,
        tracker: Optional[UsageTracker] = None,
        timeout: int = 300,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.num_ctx = num_ctx
        self.think = think
        self.tracker = tracker
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()
        # Bypass IDE/system HTTP_PROXY for local loopback Ollama requests
        if "127.0.0.1" in self.base_url or "localhost" in self.base_url:
            self.session.trust_env = False
        self._verified = False

    def ensure_running(self, model: Optional[str] = None) -> List[str]:
        """Verify Ollama server is reachable (auto-launching via shortcut/exe if needed) and return models."""
        def _tags() -> List[str]:
            r = self.session.get(f"{self.base_url}/api/tags", timeout=5)
            r.raise_for_status()
            return [m.get("name", "") for m in r.json().get("models", [])]

        try:
            models = _tags()
        except requests.RequestException:
            cmd = _resolve_ollama_launch_target()
            if cmd:
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=creation_flags)
            deadline = time.time() + 25.0
            models = []
            while time.time() < deadline:
                time.sleep(1.0)
                try:
                    models = _tags()
                    break
                except requests.RequestException:
                    continue
            else:
                raise RuntimeError(f"Could not connect to Ollama at {self.base_url}")

        target_model = model or self.default_model
        if target_model and models and target_model not in models and f"{target_model}:latest" not in models:
            raise RuntimeError(f"Ollama model '{target_model}' not found. Installed: {models}")
        self._verified = True
        return models

    @staticmethod
    def _normalize_messages_for_ollama(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for m in messages:
            msg: Dict[str, Any] = {"role": m["role"], "content": m.get("content") or ""}
            if m.get("tool_calls"):
                norm_tcs = []
                for tc in m["tool_calls"]:
                    fn = tc.get("function", {})
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}
                    norm_tcs.append({"function": {"name": fn.get("name", ""), "arguments": args}})
                msg["tool_calls"] = norm_tcs
            out.append(msg)
        return out

    def chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        *,
        stage: str = "agent",
        case_ids: Optional[List[str]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        reasoning: Optional[Dict[str, Any]] = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        response_format: Optional[Dict[str, Any]] = None,
        note: str = "",
    ) -> Dict[str, Any]:
        if not self._verified:
            self.ensure_running(model)

        payload: Dict[str, Any] = {
            "model": model or self.default_model,
            "messages": self._normalize_messages_for_ollama(messages),
            "stream": False,
            "think": self.think,
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if tools:
            payload["tools"] = tools
        elif response_format and response_format.get("type") == "json_object":
            payload["format"] = "json"

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                    timeout=self.timeout,
                )
                if resp.status_code != 200:
                    raise RuntimeError(f"Ollama HTTP {resp.status_code}: {resp.text[:500]}")
                raw = resp.json()
                raw_msg = raw.get("message") or {}
                norm_msg: Dict[str, Any] = {
                    "role": raw_msg.get("role", "assistant"),
                    "content": raw_msg.get("content") or "",
                }
                if raw_msg.get("thinking"):
                    norm_msg["reasoning_details"] = raw_msg["thinking"]
                if raw_msg.get("tool_calls"):
                    norm_msg["tool_calls"] = [
                        {
                            "id": f"call_{i}",
                            "type": "function",
                            "function": {
                                "name": tc.get("function", {}).get("name", ""),
                                "arguments": json.dumps(tc.get("function", {}).get("arguments", {})),
                            },
                        }
                        for i, tc in enumerate(raw_msg["tool_calls"])
                    ]

                pt = int(raw.get("prompt_eval_count") or 0)
                ct = int(raw.get("eval_count") or 0)
                usage = {
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": pt + ct,
                    "cost": 0.0,
                }
                if self.tracker is not None:
                    self.tracker.record(
                        stage=stage,
                        provider="Ollama",
                        model=str(raw.get("model") or model or self.default_model),
                        usage=usage,
                        case_ids=case_ids,
                        note=note,
                    )
                return {
                    "choices": [{"message": norm_msg}],
                    "usage": usage,
                    "provider": "Ollama",
                    "model": str(raw.get("model") or model or self.default_model),
                }
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                last_err = exc
                time.sleep(min(10.0, 2.0 ** attempt))
        raise RuntimeError(f"Ollama request failed after {self.max_retries} retries: {last_err}")


def build_llm_client(
    provider: str,
    *,
    tracker: Optional[UsageTracker] = None,
    model: Optional[str] = None,
    num_ctx: int = OLLAMA_NUM_CTX,
) -> Any:
    """Instantiate either OllamaClient or OpenRouterClient for the selected provider."""
    p = (provider or "openrouter").strip().lower()
    if p == "ollama":
        return OllamaClient(
            base_url=OLLAMA_BASE_URL,
            default_model=model or OLLAMA_MODEL,
            num_ctx=num_ctx,
            think=OLLAMA_THINK,
            tracker=tracker,
        )
    return OpenRouterClient(tracker=tracker)


def extract_json_from_text(text: str) -> Any:
    """Parse JSON from raw text or fenced markdown JSON blocks, repairing common quirks."""
    if not text:
        raise ValueError("Empty model response")
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    def _try_parse(s: str) -> Any:
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            # Remove trailing commas before } or ]
            fixed = re.sub(r",\s*([}\]])", r"\1", s)
            return json.loads(fixed)

    try:
        return _try_parse(cleaned)
    except json.JSONDecodeError:
        start_obj = cleaned.find("{")
        start_arr = cleaned.find("[")
        starts = [i for i in (start_obj, start_arr) if i != -1]
        if not starts:
            raise
        start = min(starts)
        opener = cleaned[start]
        closer = "}" if opener == "{" else "]"
        end = cleaned.rfind(closer)
        if end > start:
            return _try_parse(cleaned[start : end + 1])
        raise
