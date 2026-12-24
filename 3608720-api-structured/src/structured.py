"""Validation, degradation paths and deterministic transaction rules."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from itertools import combinations
from typing import Callable

from pydantic import BaseModel, ValidationError

from .llm_client import LLMClient, LUNA, api_error
from .schemas import TransactionResponse, to_openai_strict_schema


def schema_format(model: type[BaseModel], strict: bool = True, schema: dict | None = None) -> dict:
    return {"type": "json_schema", "json_schema": {"name": model.__name__, "strict": strict,
            "schema": schema if schema is not None else to_openai_strict_schema(model)}}


def schema_prompt(model: type[BaseModel]) -> str:
    return "Верни только JSON по схеме: " + json.dumps(to_openai_strict_schema(model), ensure_ascii=False)


def with_schema_prompt(messages: list[dict], contract: type[BaseModel]) -> list[dict]:
    instruction = schema_prompt(contract)
    if messages and messages[0]["role"] == "system":
        return [{**messages[0], "content": messages[0]["content"] + "\n" + instruction}, *messages[1:]]
    return [{"role": "system", "content": instruction}, *messages]


def extract_json(text: str) -> str:
    """Extract a complete JSON object from prose or a Markdown code fence."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, length = decoder.raw_decode(text[match.start():])
            if isinstance(value, dict):
                return text[match.start():match.start() + length]
        except json.JSONDecodeError:
            continue
    raise ValueError("No complete JSON object in response")


def strip_json_fence(text: str) -> str:
    """Remove a single surrounding Markdown JSON fence, preserving the contents."""
    match = re.fullmatch(r"\s*```(?:json)?\s*\n(.*?)\n?\s*```\s*", text, re.I | re.S)
    return match.group(1).strip() if match else text


def validation_report(text: str, model: type[BaseModel] = TransactionResponse) -> dict:
    report = {"json_ok": False, "schema_ok": False, "extra": 0, "missing": 0,
              "type_errors": 0, "validation_errors": [], "data": None}
    try:
        json.loads(text)
        report["json_ok"] = True
    except json.JSONDecodeError as exc:
        report["validation_errors"] = [str(exc)]
        return report
    try:
        value = model.model_validate_json(text, strict=True)
        report.update(schema_ok=True, data=value.model_dump(mode="json"))
    except ValidationError as exc:
        errors = exc.errors(include_url=False, include_input=False)
        report["extra"] = sum(e["type"] == "extra_forbidden" for e in errors)
        report["missing"] = sum(e["type"] == "missing" for e in errors)
        report["type_errors"] = sum(e["type"].endswith("_type") or e["type"] == "enum" for e in errors)
        report["validation_errors"] = [f"{e['loc']}: {e['type']} — {e['msg']}" for e in errors]
    return report


@dataclass
class StructuredResult:
    level: int | None = None
    data: dict | None = None
    attempts: list[dict] = field(default_factory=list)


def fallback_complete(client: LLMClient, messages: list[dict], *, task: str,
                      model: str = LUNA, contract: type[BaseModel] = TransactionResponse,
                      strict_schema: dict | None = None) -> StructuredResult:
    result = StructuredResult()
    prompted = with_schema_prompt(messages, contract)
    formats = [schema_format(contract, schema=strict_schema), {"type": "json_object"}, None]
    for level, fmt in enumerate(formats, 1):
        request_messages = messages if level == 1 else prompted
        attempt = {"level": level, "error": None, "raw": None, "call_id": None, "usage": None,
                   "messages": request_messages, "response_format": fmt}
        result.attempts.append(attempt)
        record = None
        try:
            response = client.complete(request_messages, task=task, model=model,
                                       response_format=fmt)
            record = response.record
            attempt["raw"] = response.text
            candidate = (extract_json(response.text) if level == 3 else
                         strip_json_fence(response.text) if level == 2 else response.text)
            attempt.update(candidate=candidate, fence_stripped=level == 2 and candidate != response.text,
                           raw_json_ok=validation_report(response.text, contract)["json_ok"])
            data = contract.model_validate_json(candidate, strict=True)
        except Exception as exc:
            attempt["error"] = api_error(exc)
            record = getattr(exc, "call_record", record)
            continue
        finally:
            if record is not None:
                attempt.update(call_id=record.call_id, usage=asdict(record))
        result.level = level
        result.data = data.model_dump(mode="json")
        break
    return result


def format_adherence(text: str, style: str) -> dict:
    # Abbreviations and decimals are protected before counting sentence endings.
    clean = re.sub(r"\b(?:т\.\s*д\.|т\.\s*п\.|т\.\s*е\.|например\.)", "abbr", text, flags=re.I)
    clean = re.sub(r"(?<=\d)\.(?=\d)", ",", clean)
    sentences = len([s for s in re.split(r"[.!?]+(?:\s+|$)", clean.strip()) if s.strip()])
    bullets = re.findall(r"(?m)^\s*[-*•]\s+\S", text)
    steps = re.findall(r"(?m)^\s*(\d+)[.)]\s+\S", text)
    has_list = bool(bullets or steps)
    if style == "brief":
        ok = 2 <= sentences <= 3 and not has_list
    elif style == "bullets":
        ok = len(bullets) >= 2 and not steps
    elif style == "steps":
        ok = len(steps) >= 2 and [int(n) for n in steps] == list(range(1, len(steps) + 1)) and not bullets
    else:
        raise ValueError(f"Unknown style: {style}")
    return {"adheres": ok, "sentences": sentences, "bullets": len(bullets), "steps": len(steps)}


def jaccard_overlap(left: str, right: str) -> float:
    a, b = (set(re.findall(r"\w+", text.lower())) for text in (left, right))
    return len(a & b) / len(a | b) if a or b else 1.0


def repeatability(texts: list[str]) -> float | None:
    pairs = [jaccard_overlap(a, b) for a, b in combinations(texts, 2)]
    return sum(pairs) / len(pairs) if pairs else None


CATEGORY_ALIASES = {"еда": "food", "продукты": "food", "food": "food", "транспорт": "transport",
                    "такси": "transport", "transport": "transport", "зарплата": "salary",
                    "salary": "salary", "подписка": "subscription", "subscription": "subscription",
                    "другое": "other", "other": "other"}


def postprocess(data: TransactionResponse) -> tuple[TransactionResponse, dict]:
    counts = {"normalized": 0, "negative": 0, "zero_removed": 0, "duplicates_removed": 0}
    seen = set()
    transactions = []
    for tx in data.transactions:
        category = CATEGORY_ALIASES.get(tx.category.strip().lower(), "other")
        counts["normalized"] += category != tx.category
        counts["negative"] += tx.amount < 0
        if tx.amount == 0:
            counts["zero_removed"] += 1
            continue
        normalized = tx.model_copy(update={"category": category, "amount": abs(tx.amount)})
        fingerprint = normalized.model_dump_json()
        if fingerprint in seen:
            counts["duplicates_removed"] += 1
            continue
        seen.add(fingerprint)
        transactions.append(normalized)
    return TransactionResponse(transactions=transactions), counts


def prompt_json_repair(send: Callable[[list[dict]], str], messages: list[dict], *,
                       contract: type[BaseModel] = TransactionResponse, retries: int = 1) -> StructuredResult:
    """Provider-neutral GigaChat/OpenRouter workaround: JSON prompt, validate, retry."""
    history = with_schema_prompt(messages, contract)
    result = StructuredResult()
    for attempt_number in range(retries + 1):
        attempt = {"level": 3, "retry": attempt_number, "raw": None, "error": None, "messages": history}
        result.attempts.append(attempt)
        try:
            text = send(history)
            attempt["raw"] = text
            data = contract.model_validate_json(extract_json(text), strict=True)
        except Exception as exc:
            attempt["error"] = api_error(exc)
            history = [*history, {"role": "assistant", "content": attempt["raw"] or ""},
                       {"role": "user", "content": "Исправь JSON. Ошибка: " + attempt["error"] + " Верни только JSON."}]
            continue
        result.level = 3
        result.data = data.model_dump(mode="json")
        break
    return result


def gigachat_v1_sender(client) -> Callable[[list[dict]], str]:
    """Adapt an authenticated GigaChat v1 SDK client to prompt_json_repair.

    The optional SDK is only imported when this adapter is requested.
    """
    from gigachat.models import Chat, Messages, MessagesRole

    def send(messages: list[dict]) -> str:
        request = Chat(messages=[Messages(role=MessagesRole(m["role"]), content=m["content"])
                                 for m in messages])
        response = client.chat(request)
        return response.choices[0].message.content

    return send
