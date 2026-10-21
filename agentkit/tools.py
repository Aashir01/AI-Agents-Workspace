"""Typed tools: plain Python functions become Claude tool definitions.

The JSON schema is generated from type hints with pydantic, and every call is
validated against it before the function runs (tool inputs are streamed eagerly,
so validation happens client-side).
"""
from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable, get_type_hints

from pydantic import BaseModel, ValidationError, create_model


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    args_model: type[BaseModel]
    requires_approval: bool = False
    tags: set[str] = field(default_factory=set)

    @property
    def schema(self) -> dict[str, Any]:
        s = self.args_model.model_json_schema()
        s.pop("title", None)
        for prop in s.get("properties", {}).values():
            prop.pop("title", None)
        s.setdefault("properties", {})
        s["additionalProperties"] = False
        return {"name": self.name, "description": self.description, "input_schema": s}

    def run(self, args: dict[str, Any]) -> str:
        try:
            parsed = self.args_model.model_validate(args)
        except ValidationError as e:
            raise ToolInputError(f"invalid input for {self.name}: {e.errors(include_url=False)}") from e
        result = self.fn(**parsed.model_dump())
        return to_text(result)


class ToolInputError(ValueError):
    pass


def to_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, BaseModel):
        return result.model_dump_json(indent=2)
    if isinstance(result, list) and result and isinstance(result[0], BaseModel):
        return json.dumps([r.model_dump(mode="json") for r in result], indent=2)
    return json.dumps(result, indent=2, default=str)


def tool(fn: Callable[..., Any] | None = None, *, name: str | None = None, description: str | None = None,
         requires_approval: bool = False, tags: set[str] | None = None):
    """Decorator: ``@tool`` or ``@tool(requires_approval=True)``."""

    def wrap(f: Callable[..., Any]) -> Tool:
        hints = get_type_hints(f)
        fields: dict[str, Any] = {}
        for pname, p in inspect.signature(f).parameters.items():
            ann = hints.get(pname, str)
            default = ... if p.default is inspect.Parameter.empty else p.default
            fields[pname] = (ann, default)
        model = create_model(f"{f.__name__}_args", **fields)  # type: ignore[call-overload]
        doc = inspect.getdoc(f) or f.__name__
        return Tool(name or f.__name__, description or doc, f, model, requires_approval, tags or set())

    return wrap(fn) if fn else wrap


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.add(t)

    def add(self, t: Tool) -> None:
        self._tools[t.name] = t

    def extend(self, tools: list[Tool]) -> None:
        for t in tools:
            self.add(t)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __iter__(self):
        return iter(self._tools.values())

    def schemas(self) -> list[dict[str, Any]]:
        # Deterministic order keeps the prompt-cache prefix stable.
        return [self._tools[n].schema for n in sorted(self._tools)]
