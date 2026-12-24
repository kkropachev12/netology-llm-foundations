"""Typed transaction contract and JSON Schema for strict generation."""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class TransactionType(str, Enum):
    expense = "expense"
    income = "income"


class TransactionFrequency(str, Enum):
    once = "once"
    recurring = "recurring"


class MerchantDetails(Contract):
    name: str
    city: str | None


class Transaction(Contract):
    merchant: MerchantDetails
    amount: float
    category: str
    type: TransactionType
    frequency: TransactionFrequency


class TransactionResponse(Contract):
    transactions: list[Transaction]


class TransactionWithCurrency(Transaction):
    currency: str


class ExtendedTransactionResponse(Contract):
    transactions: list[TransactionWithCurrency]


def to_openai_strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Transform named-object schemas, including definitions and nullable fields.

    Optional values are represented by explicit null. Open-ended maps and root
    non-object schemas are outside the strict contract supported here.
    """
    schema = model.model_json_schema()
    if schema.get("type") != "object":
        raise ValueError("Strict response schema must have an object root")

    def visit(node: dict) -> None:
        node.pop("default", None)
        unsupported = {"allOf", "oneOf", "not", "dependentRequired", "dependentSchemas",
                       "if", "then", "else", "prefixItems", "patternProperties"} & node.keys()
        if unsupported:
            raise ValueError(f"Unsupported strict schema keywords: {sorted(unsupported)}")
        if node.get("type") == "object":
            properties = node.get("properties")
            if properties is None or isinstance(node.get("additionalProperties"), dict):
                raise ValueError("Open-ended maps are unsupported in strict response schemas")
            node["additionalProperties"] = False
            node["required"] = list(properties)
        for key in ("properties", "$defs"):
            for item in node.get(key, {}).values():
                visit(item)
        if isinstance(node.get("items"), dict):
            visit(node["items"])
        for item in node.get("anyOf", []):
            visit(item)

    visit(schema)
    return schema
