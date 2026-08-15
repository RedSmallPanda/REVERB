from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

MAX_RETRIES = 5


class ChatClient:

    def __init__(self, cache_dir: str | Path, region: Optional[str] = None):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._log_lock = threading.Lock()
        self._local = None

    def _local_client(self):
        if self._local is None:
            from openai import OpenAI
            self._local = OpenAI(
                base_url=os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"),
                api_key=os.environ.get("VLLM_API_KEY", "EMPTY"))
        return self._local

    def _cache_path(self, payload: dict) -> Path:
        key = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        return self.cache_dir / f"{key}.json"

    def chat(self, model: str, messages: list[dict], *, temperature: float = 0.0,
             top_p: Optional[float] = None, max_tokens: int = 1024,
             sample_index: int = 0, system: Optional[list | str] = None,
             cache_system: bool = False) -> dict:
        payload: dict[str, Any] = {
            "backend": "local", "model": model, "messages": messages,
            "temperature": temperature, "top_p": top_p,
            "max_tokens": max_tokens, "sample_index": sample_index,
        }
        cpath = self._cache_path(payload)
        if cpath.exists():
            return json.loads(cpath.read_text())

        model_name = model.split(":", 1)[1] if model.startswith("local:") else model
        last_err: Exception | None = None
        for attempt in range(MAX_RETRIES):
            try:
                resp = self._local_client().chat.completions.create(
                    model=model_name, messages=messages,
                    max_tokens=max_tokens, temperature=temperature,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}})
                usage = {"input_tokens": resp.usage.prompt_tokens,
                         "output_tokens": resp.usage.completion_tokens}
                out = {"text": resp.choices[0].message.content or "", "usage": usage}
                tmp = cpath.with_suffix(f".tmp{os.getpid()}-{threading.get_ident()}")
                tmp.write_text(json.dumps(out, ensure_ascii=False))
                os.replace(tmp, cpath)
                with self._log_lock, open(self.cache_dir / "usage_log.jsonl", "a") as log:
                    log.write(json.dumps({"model": model, **usage}) + "\n")
                return out
            except Exception as e:
                if getattr(e, "status_code", None) == 400:
                    raise
                last_err = e
                time.sleep(min(2 ** attempt, 30))
        raise RuntimeError(f"chat failed after {MAX_RETRIES} retries: {last_err}")
