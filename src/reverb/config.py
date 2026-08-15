from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterator, Type, TypeVar

import yaml
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

_ENV_RE = re.compile(r"\$\{([A-Z0-9_]+)\}")


def _expand(obj):
    if isinstance(obj, str):
        return _ENV_RE.sub(lambda m: os.environ.get(m.group(1), m.group(0)), obj)
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v) for v in obj]
    return obj


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    return _expand(cfg)


def read_jsonl(path: str | Path, model: Type[T]) -> list[T]:
    out: list[T] = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(model.model_validate_json(line))
            except Exception as e:
                raise ValueError(f"{path}:{i + 1} invalid {model.__name__}: {e}") from e
    return out


def write_jsonl(path: str | Path, records: Iterator[BaseModel] | list[BaseModel]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")
            n += 1
    return n


def parse_llm_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?|```$", "", text, flags=re.M).strip()
    start = text.find("{")
    if start == -1:
        raise ValueError(f"no JSON object in: {text[:200]!r}")
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError(f"unbalanced JSON in: {text[:200]!r}")
