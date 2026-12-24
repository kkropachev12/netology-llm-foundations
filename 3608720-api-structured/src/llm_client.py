"""OpenAI-compatible calls with per-attempt usage and a shared cost limit."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
import tiktoken

PROJECT = Path(__file__).resolve().parents[1]
LUNA = "gpt-6-luna"
DEEPSEEK = "deepseek/deepseek-v4.1-flash-1214"
GIGACHAT = "GigaChat-4-37B-A4B"
MAX_BUDGET_USD = 0.10


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    key_env: str
    base_url: str
    token_limit_param: str
    prices: tuple[float, float]
    fixed_temperature: float | None = None
    reasoning_disabled: bool = False


# Standard text prices, USD per million tokens (uncached, conservative).
MODEL_SPECS = {
    LUNA: ModelSpec("OpenAI Platform", "OPENAI_API_KEY", "https://api.openai.com/v1",
                    "max_completion_tokens", (0.10, 0.50), fixed_temperature=1.0),
    DEEPSEEK: ModelSpec("OpenRouter", "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1",
                        "max_tokens", (0.019, 0.130), reasoning_disabled=True),
    GIGACHAT: ModelSpec("GigaChat AI Studio", "GIGACHAT_API_KEY", "https://api.aistudio.giga.chat/v1",
                        "max_tokens", (0.0, 0.0)),  # Free-tier experiment.
}


def load_credentials() -> None:
    # Existing environment values take precedence, then local files, then .env.
    root = PROJECT.parent.parent
    for folder in (PROJECT, PROJECT.parent, root):
        load_dotenv(folder / ".env.local", override=False)
    for folder in (PROJECT, PROJECT.parent, root):
        load_dotenv(folder / ".env", override=False)


def redact(value: str) -> str:
    for name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "GIGACHAT_API_KEY", "GIGACHAT_CREDENTIALS"):
        secret = os.environ.get(name)
        if secret:
            value = value.replace(secret, "[REDACTED]")
    return value


def model_prices(model: str) -> tuple[float, float]:
    if model not in MODEL_SPECS:
        raise ValueError(f"No price configured for {model}")
    return MODEL_SPECS[model].prices


def effective_temperature(model: str, temperature: float) -> float:
    fixed = MODEL_SPECS[model].fixed_temperature
    return temperature if fixed is None else fixed


def count_tokens(text: str) -> int:
    return len(tiktoken.get_encoding("o200k_base").encode(text))


@dataclass
class CallRecord:
    call_id: int
    task: str
    model: str
    provider: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_seconds: float = 0.0
    estimated_usd: float = 0.0
    error: str | None = None
    finish_reason: str | None = None
    usage_reported: bool = False
    reasoning_tokens: int | None = None


class CostTracker:
    def __init__(self, budget: float = MAX_BUDGET_USD):
        if not 0 < budget <= MAX_BUDGET_USD:
            raise ValueError(f"Budget must be within (0, {MAX_BUDGET_USD}]")
        self.budget = budget
        self.records: list[CallRecord] = []
        self._reserved = 0.0
        self._lock = Lock()

    @staticmethod
    def estimate(model: str, prompt_tokens: int, completion_tokens: int) -> float:
        inp, out = model_prices(model)
        return (prompt_tokens * inp + completion_tokens * out) / 1_000_000

    def begin(self, task: str, model: str, upper_cost: float) -> CallRecord:
        with self._lock:
            if sum(r.estimated_usd for r in self.records) + self._reserved + upper_cost > self.budget:
                raise RuntimeError("API cost budget exhausted")
            record = CallRecord(len(self.records) + 1, task, model, MODEL_SPECS[model].provider)
            self.records.append(record)
            self._reserved += upper_cost
            return record

    def finish(self, record: CallRecord, upper_cost: float, **fields: Any) -> None:
        with self._lock:
            for key, value in fields.items():
                setattr(record, key, value)
            self._reserved -= upper_cost

    def summary(self) -> dict:
        return {"calls": len(self.records),
                "successful": sum(r.error is None for r in self.records),
                "prompt_tokens": sum(r.prompt_tokens for r in self.records),
                "completion_tokens": sum(r.completion_tokens for r in self.records),
                "estimated_usd": round(sum(r.estimated_usd for r in self.records), 9),
                "budget_usd": self.budget}

    def as_rows(self) -> list[dict]:
        return [asdict(r) for r in self.records]


@dataclass
class Completion:
    text: str
    record: CallRecord


def api_error(exc: Exception) -> str:
    response = getattr(exc, "response", None)
    body = getattr(response, "text", "") if response is not None else ""
    return redact(f"{type(exc).__name__}: {exc}" + (f"; body={body}" if body and body not in str(exc) else ""))


class LLMClient:
    def __init__(self, tracker: CostTracker | None = None, clients: dict | None = None):
        load_credentials()
        self.tracker = tracker if tracker is not None else CostTracker()
        self._clients = dict(clients or {})
        self._lock = Lock()
        self._gigachat_lock = Lock()
        self._gigachat_last_start = 0.0

    def _client_for(self, spec: ModelSpec):
        with self._lock:
            if spec.provider not in self._clients:
                key = os.getenv(spec.key_env)
                if not key:
                    raise ValueError(f"Missing {spec.key_env}")
                self._clients[spec.provider] = OpenAI(
                    api_key=key, base_url=spec.base_url, timeout=45, max_retries=0,
                )
            return self._clients[spec.provider]

    def complete(self, messages: list[dict], *, task: str, model: str = LUNA,
                 temperature: float = 0.0, max_tokens: int = 450,
                 response_format: dict | None = None) -> Completion:
        spec = MODEL_SPECS[model]
        client = self._client_for(spec)
        payload = dict(model=model, messages=messages, **{spec.token_limit_param: max_tokens})
        if spec.fixed_temperature is None:
            payload["temperature"] = temperature
        if spec.reasoning_disabled:
            payload["extra_body"] = {"reasoning": {"enabled": False}}
        if response_format is not None:
            payload["response_format"] = response_format
        # Reserve a deliberately generous bound for protocol/schema overhead and output.
        upper_input = 2 * count_tokens(json.dumps(payload, ensure_ascii=False)) + 512
        reserve = self.tracker.estimate(model, upper_input, max_tokens)
        record = self.tracker.begin(task, model, reserve)
        start = time.perf_counter()
        try:
            if model == GIGACHAT:
                # Space requests for the free-tier rate limit (25 requests/minute).
                with self._gigachat_lock:
                    time.sleep(max(0.0, 2.5 - (time.monotonic() - self._gigachat_last_start)))
                    self._gigachat_last_start = time.monotonic()
                    start = time.perf_counter()
                    result = client.chat.completions.create(**payload)
            else:
                result = client.chat.completions.create(**payload)
            usage = result.usage
            reasoning = getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None)
            prompt = usage.prompt_tokens if usage else upper_input
            completion = usage.completion_tokens if usage else max_tokens
            choice = result.choices[0] if result.choices else None
            finish_reason = choice.finish_reason if choice else None
            answer = redact(choice.message.content or "") if choice else ""
        except Exception as exc:
            # HTTP 4xx rejection has no returned usage. On ambiguous failures reserve
            # the estimated maximum charge to keep the cumulative budget conservative.
            status = getattr(exc, "status_code", None)
            cost = 0.0 if status is not None and 400 <= status < 500 else reserve
            self.tracker.finish(record, reserve, latency_seconds=time.perf_counter() - start,
                                estimated_usd=cost, error=api_error(exc))
            exc.call_record = record
            raise
        error = None if choice else "Response has no choices"
        self.tracker.finish(record, reserve, prompt_tokens=prompt, completion_tokens=completion,
                            latency_seconds=time.perf_counter() - start,
                            estimated_usd=self.tracker.estimate(model, prompt, completion),
                            usage_reported=usage is not None, finish_reason=finish_reason,
                            reasoning_tokens=reasoning, error=error)
        if choice is None:
            exc = ValueError(error)
            exc.call_record = record
            raise exc
        return Completion(answer, record)
