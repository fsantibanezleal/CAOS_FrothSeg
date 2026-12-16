"""Shared JSON Schema registry for the FrothSeg contract guards."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

ROOT = Path(__file__).resolve().parents[2]
CONTRACTS = ROOT / "docs" / "contracts"
SCHEMAS = CONTRACTS / "schemas"
OPENAPI = CONTRACTS / "api.openapi.json"
BASE = "https://contracts.invalid/"


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def registry() -> Registry:
    resources = [
        (
            f"{BASE}schemas/{path.name}",
            Resource.from_contents(load_json(path), default_specification=DRAFT202012),
        )
        for path in sorted(SCHEMAS.glob("*.schema.json"))
    ]
    resources.append(
        (
            f"{BASE}api.openapi.json",
            Resource.from_contents(load_json(OPENAPI), default_specification=DRAFT202012),
        )
    )
    return Registry().with_resources(resources)


def _validator_for(ref: str) -> Draft202012Validator:
    return Draft202012Validator(
        {"$schema": "https://json-schema.org/draft/2020-12/schema", "$ref": ref},
        registry=registry(),
    )


@lru_cache(maxsize=None)
def validator(name: str) -> Draft202012Validator:
    path = SCHEMAS / f"{name}.schema.json"
    Draft202012Validator.check_schema(load_json(path))
    return _validator_for(f"{BASE}schemas/{path.name}")


def _messages(checker: Draft202012Validator, instance: Any) -> list[str]:
    found = sorted(checker.iter_errors(instance), key=lambda error: [str(p) for p in error.absolute_path])
    return [
        f"{'/'.join(str(p) for p in error.absolute_path) or '$'}: {error.message}"
        for error in found
    ]


def errors(name: str, instance: Any) -> list[str]:
    return _messages(validator(name), instance)


def component_errors(name: str, instance: Any) -> list[str]:
    return _messages(
        _validator_for(f"{BASE}api.openapi.json#/components/schemas/{name}"),
        instance,
    )
