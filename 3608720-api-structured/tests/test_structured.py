import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from pydantic import BaseModel, ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments import b6, b7, live_comparison
from src.llm_client import CallRecord, Completion, CostTracker, LLMClient, LUNA, DEEPSEEK, GIGACHAT
from src.schemas import ExtendedTransactionResponse, TransactionResponse, to_openai_strict_schema
from src.structured import (extract_json, fallback_complete, format_adherence, jaccard_overlap,
                            postprocess, prompt_json_repair, repeatability, strip_json_fence, validation_report)


TX = {"merchant": {"name": "Маяк", "city": None}, "amount": 250, "category": "food",
      "type": "expense", "frequency": "once"}
VALID = json.dumps({"transactions": [TX]}, ensure_ascii=False)
MESSAGES = [{"role": "user", "content": "Кафе Маяк 250 рублей"}]


def response(text, number=1):
    return Completion(text, CallRecord(number, "B6", LUNA))


def test_schema_nested_strict_and_extended():
    schema = to_openai_strict_schema(TransactionResponse)
    assert schema["properties"]["transactions"]["items"]["$ref"] == "#/$defs/Transaction"
    for node in [schema, *schema["$defs"].values()]:
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])
    merchant = schema["$defs"]["MerchantDetails"]
    assert {"type": "null"} in merchant["properties"]["city"]["anyOf"]
    assert set(schema["$defs"]["TransactionType"]["enum"]) == {"expense", "income"}
    extended = to_openai_strict_schema(ExtendedTransactionResponse)
    assert "currency" in extended["$defs"]["TransactionWithCurrency"]["required"]
    with pytest.raises(ValidationError):
        ExtendedTransactionResponse.model_validate_json(VALID)


def test_default_removal_and_mapping_rejection():
    class Nullable(BaseModel):
        value: str | None = None
    schema = to_openai_strict_schema(Nullable)
    assert schema["required"] == ["value"]
    assert "default" not in schema["properties"]["value"]

    class Map(BaseModel):
        values: dict[str, int]
    with pytest.raises(ValueError, match="maps"):
        to_openai_strict_schema(Map)


@pytest.mark.parametrize("change,metric", [({"amount": "250"}, "type_errors"),
                                           ({"debug": True}, "extra"), ({"type": "alien"}, "type_errors")])
def test_strict_validation(change, metric):
    report = validation_report(json.dumps({"transactions": [dict(TX, **change)]}))
    assert report["json_ok"] and not report["schema_ok"] and report[metric] == 1


def test_nested_and_missing():
    result = TransactionResponse.model_validate_json(VALID)
    assert result.transactions[0].merchant.name == "Маяк"
    assert result.transactions[0].amount == 250
    tx = deepcopy(TX)
    del tx["merchant"]["city"]
    assert validation_report(json.dumps({"transactions": [tx]}))["missing"] == 1
    assert not validation_report("```json\n{}\n```")["json_ok"]


@pytest.mark.parametrize("effects,level", [([response(VALID)], 1),
    ([RuntimeError("HTTP 400"), response(VALID, 2)], 2),
    ([RuntimeError("HTTP 400"), response("{}", 2), response("Вот JSON:\n```json\n" + VALID + "\n```", 3)], 3),
    ([RuntimeError("unsupported"), response("bad"), response("no json")], None)])
@pytest.mark.parametrize("model", [LUNA, DEEPSEEK, GIGACHAT])
def test_fallback(effects, level, model):
    client = Mock()
    client.complete.side_effect = effects
    result = fallback_complete(client, MESSAGES, task="B6", model=model)
    assert result.level == level
    assert len(result.attempts) == len(effects)
    assert all(a["error"] for a in result.attempts[:len(effects) - bool(level)])
    assert client.complete.call_args_list[0].kwargs["response_format"]["json_schema"]["strict"]
    assert all(call.kwargs["model"] == model for call in client.complete.call_args_list)
    if len(effects) > 1:
        assert client.complete.call_args_list[1].kwargs["response_format"] == {"type": "json_object"}
    if len(effects) > 2:
        assert client.complete.call_args_list[2].kwargs["response_format"] is None
    if level:
        assert result.data["transactions"][0]["amount"] == 250


@pytest.mark.parametrize("text,style,ok", [("Первое предложение. Второе предложение!", "brief", True),
    ("Одно предложение.", "brief", False), ("- Первый\n- Второй", "bullets", True),
    ("1. Первый\n2. Второй", "steps", True), ("1. Первый\n3. Третий", "steps", False),
    ("- Первый\n- Второй", "steps", False)])
def test_format_adherence(text, style, ok):
    assert format_adherence(text, style)["adheres"] == ok


def test_jaccard():
    assert jaccard_overlap("A b b", "a C") == pytest.approx(1 / 3)
    assert jaccard_overlap("", "") == 1
    assert repeatability(["a", "a", "b"]) == pytest.approx(1 / 3)
    assert repeatability(["a"]) is None


def test_postprocess():
    txs = [dict(TX, amount=-250, category=" Еда "), TX, dict(TX, amount=0),
           dict(TX, category="unknown", amount=100)]
    source = TransactionResponse.model_validate_json(json.dumps({"transactions": txs}))
    result, changes = postprocess(source)
    assert changes == {"normalized": 2, "negative": 1, "zero_removed": 1, "duplicates_removed": 1}
    assert [(t.amount, t.category) for t in result.transactions] == [(250, "food"), (100, "other")]
    assert source.transactions[0].amount == -250


def test_repair_and_extract():
    send = Mock(side_effect=["ошибка", "```json\n" + VALID + "\n```"])
    result = prompt_json_repair(send, MESSAGES)
    assert result.level == 3 and len(result.attempts) == 2
    assert result.attempts[0]["error"]
    assert "Исправь JSON" in send.call_args.args[0][-1]["content"]
    assert extract_json("pre " + VALID + " post") == VALID


@pytest.mark.parametrize("model,provider,reasoning,cost", [
    (LUNA, "OpenAI Platform", 6, 0.000035),
    (DEEPSEEK, "OpenRouter", 0, 0.0000084),
])
def test_tracker_with_mock_api(model, provider, reasoning, cost):
    tracker = CostTracker()
    fake = Mock()
    fake.chat.completions.create.return_value = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50,
                              completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning)),
        choices=[SimpleNamespace(message=SimpleNamespace(content="ответ"), finish_reason="stop")])
    client = LLMClient(tracker, clients={provider: fake})
    result = client.complete(MESSAGES, task="test", model=model)
    assert result.record.usage_reported
    assert result.record.provider == provider
    assert result.record.reasoning_tokens == reasoning
    assert result.record.latency_seconds >= 0
    assert tracker.summary()["prompt_tokens"] == 100
    assert tracker.summary()["completion_tokens"] == 50
    assert tracker.summary()["estimated_usd"] == pytest.approx(cost)


def test_provider_routing_and_request_parameters(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-openrouter-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    luna, deepseek = Mock(), Mock()
    for fake in (luna, deepseek):
        fake.chat.completions.create.return_value = SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
            choices=[SimpleNamespace(message=SimpleNamespace(content=VALID), finish_reason="stop")])
    with patch("src.llm_client.OpenAI", side_effect=[luna, deepseek]) as sdk:
        client = LLMClient()
        for model in (LUNA, DEEPSEEK):
            for fmt in (None, {"type": "json_object"}):
                client.complete(MESSAGES, task="test", model=model, temperature=0.7,
                                max_tokens=128, response_format=fmt)
    assert sdk.call_count == 2
    assert sdk.call_args_list[0].kwargs == dict(
        api_key="fake-openai-key", base_url="https://api.openai.com/v1", timeout=45, max_retries=0)
    assert sdk.call_args_list[1].kwargs == dict(
        api_key="fake-openrouter-key", base_url="https://openrouter.ai/api/v1", timeout=45, max_retries=0)
    for fake, model, params in (
        (luna, LUNA, {"max_completion_tokens": 128}),
        (deepseek, DEEPSEEK, {"max_tokens": 128, "temperature": 0.7,
                            "extra_body": {"reasoning": {"enabled": False}}}),
    ):
        expected = dict(model=model, messages=MESSAGES, **params)
        requests = fake.chat.completions.create.call_args_list
        assert requests[0].kwargs == expected
        assert requests[1].kwargs == dict(expected, response_format={"type": "json_object"})


@pytest.mark.parametrize("model,key", [(LUNA, "OPENAI_API_KEY"), (DEEPSEEK, "OPENROUTER_API_KEY"),
                                      (GIGACHAT, "GIGACHAT_API_KEY")])
def test_missing_provider_key(monkeypatch, model, key):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-openrouter-key")
    monkeypatch.setenv("GIGACHAT_API_KEY", "fake-gigachat-key")
    monkeypatch.delenv(key)
    with patch("src.llm_client.load_credentials"), patch("src.llm_client.OpenAI") as sdk:
        client = LLMClient()
        with pytest.raises(ValueError, match=key):
            client.complete(MESSAGES, task="test", model=model)
        sdk.assert_not_called()


def test_budget_rejects_before_api_call():
    tracker = CostTracker(budget=0.000001)
    fake = Mock()
    client = LLMClient(tracker, clients={"OpenAI Platform": fake})
    with pytest.raises(RuntimeError, match="budget"):
        client.complete(MESSAGES, task="test")
    fake.chat.completions.create.assert_not_called()


def test_budget_cap():
    with pytest.raises(ValueError, match="Budget"):
        CostTracker(budget=0.100001)


@pytest.mark.parametrize("fence", ["json", "JSON", ""])
def test_json_fence(fence):
    wrapped = "```" + fence + "\n" + VALID + "\n```"
    assert strip_json_fence(wrapped) == VALID
    assert extract_json(wrapped) == VALID
    assert strip_json_fence(VALID) == VALID
    assert strip_json_fence("prose " + wrapped) == "prose " + wrapped


def api_response(text):
    return SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=30),
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")])


def test_gigachat_ai_studio_routing(monkeypatch):
    monkeypatch.setenv("GIGACHAT_API_KEY", "fake-gigachat-key")
    fake = Mock()
    fake.chat.completions.create.return_value = api_response(VALID)
    with patch("src.llm_client.OpenAI", return_value=fake) as sdk:
        client = LLMClient()
        result = client.complete(MESSAGES, task="B7", model=GIGACHAT, max_tokens=128,
                                 response_format={"type": "json_object"})
    sdk.assert_called_once_with(api_key="fake-gigachat-key", base_url="https://api.aistudio.giga.chat/v1",
                                timeout=45, max_retries=0)
    fake.chat.completions.create.assert_called_once_with(
        model=GIGACHAT, messages=MESSAGES, max_tokens=128, temperature=0.0,
        response_format={"type": "json_object"})
    assert result.record.provider == "GigaChat AI Studio"
    assert result.record.usage_reported
    assert result.record.estimated_usd == 0


@pytest.mark.parametrize("model,provider", [(GIGACHAT, "GigaChat AI Studio"), (DEEPSEEK, "OpenRouter")])
def test_b6_live_scenarios_offline(model, provider):
    fake = Mock()
    fake.chat.completions.create.side_effect = [
        api_response(VALID), RuntimeError("schema rejected"), api_response("```json\n" + VALID + "\n```"),
        api_response('{"transactions":"bad type"}'), api_response("{}"), api_response("JSON: " + VALID)]
    client = LLMClient(clients={provider: fake})
    with patch("src.llm_client.time.sleep"):
        rows = b6(client, model)
    assert [row["level"] for row in rows] == [1, 2, 3]
    assert rows[1]["attempts"][1]["fence_stripped"]
    assert not rows[1]["attempts"][1]["raw_json_ok"]
    messages = rows[1]["attempts"][1]["messages"]
    assert sum(m["role"] == "system" for m in messages) == 1
    assert "Верни только JSON по схеме:" in messages[0]["content"]
    assert rows[2]["attempts"][0]["error"]
    assert rows[2]["attempts"][2]["candidate"] == VALID
    assert [a["call_id"] for row in rows for a in row["attempts"]] == list(range(1, 7))
    assert [a["usage"] for row in rows for a in row["attempts"]] == client.tracker.as_rows()


def test_b7_live_comparison_offline():
    inputs = []
    for model, provider in [(GIGACHAT, "GigaChat AI Studio"), (DEEPSEEK, "OpenRouter")]:
        fake = Mock()
        invalid = json.dumps({"transactions": [dict(TX, amount="250")]})
        fake.chat.completions.create.side_effect = [
            api_response(VALID), api_response("```json\n" + VALID + "\n```"),
            api_response(VALID), api_response(invalid), api_response(VALID), api_response(VALID),
            api_response(VALID), api_response("```json\n" + VALID + "\n```")]
        with patch("src.llm_client.time.sleep"):
            rows = b7(LLMClient(clients={provider: fake}), model)
        assert len(rows) == 8
        assert rows[1]["schema_ok"] and rows[1]["fence_stripped"] and not rows[1]["raw_json_ok"]
        assert rows[3]["type_errors"] == 1 and not rows[3]["schema_ok"]
        assert all(row["usage_reported"] and row["prompt_tokens"] == 100 for row in rows)
        inputs.append([(row["messages"], row["response_format"]) for row in rows])
    assert inputs[0] == inputs[1]


def test_b6_budget_rejection_does_not_shift_usage(monkeypatch):
    tracker = CostTracker(budget=0.00008)
    fake = Mock()
    fake.chat.completions.create.side_effect = [api_response('{"transactions":"bad type"}'),
                                               api_response(VALID)]
    client = LLMClient(tracker, clients={"OpenRouter": fake})
    monkeypatch.setattr("src.llm_client.count_tokens", lambda payload:
                        1000 if json.loads(payload).get("response_format", {}).get("type") == "json_object" else 1)
    row, = b6(client, DEEPSEEK, only="несовместимый тип transactions")
    attempts = row["attempts"]
    assert row["level"] == 3
    assert fake.chat.completions.create.call_count == 2
    assert "budget" in attempts[1]["error"]
    assert [a["call_id"] for a in attempts] == [1, None, 2]
    first, third = tracker.as_rows()
    assert [a["usage"] for a in attempts] == [first, None, third]


def test_live_comparison_refresh_preserves_saved_history(tmp_path, monkeypatch):
    path = tmp_path / "results.json"
    history = {"experiments": {"B6": [{"level": 2}]}, "usage": [{"call_id": 1}]}
    original = {"experiments": {"A1": [{"answer": "original"}]},
                "live_comparison": {"experiments": {"B6": []}, "follow_up": history, "note": "saved"}}
    path.write_text(json.dumps(original), encoding="utf-8")
    monkeypatch.setattr("src.experiments.REPORTS", tmp_path)
    client = Mock(tracker=CostTracker())
    with patch("src.experiments.LLMClient", return_value=client), patch(
            "src.experiments.TASKS", {task: Mock(return_value=[{"task": task}]) for task in ("B6", "B7")}):
        result = live_comparison(refresh=True)
    assert result["follow_up"] == history
    assert result["note"] == "saved"
    assert result["experiments"] == {task: [{"task": task}] * 2 for task in ("B6", "B7")}
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["experiments"] == original["experiments"]
    assert saved["live_comparison"] == json.loads(json.dumps(result))
