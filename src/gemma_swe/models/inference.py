"""OpenAI-compatible HTTP provider (vLLM, SGLang, TGI…) and the provider factory.

Uses only the standard library so no SDK is required. The API key is read from the
environment variable *named* in ``model.api_key_env``; the key itself never appears in
config files, logs or trajectories.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from gemma_swe.config import ModelSection
from gemma_swe.models.interface import Generation, Message, ModelError, ModelProvider, ProviderInfo


class OpenAICompatibleProvider(ModelProvider):
    def __init__(self, config: ModelSection, *, max_retries: int = 3) -> None:
        if not config.base_url:
            raise ModelError("openai_compatible provider requires model.base_url")
        self.config = config
        self.url = config.base_url.rstrip("/") + "/chat/completions"
        self.max_retries = max_retries
        self._key = os.environ.get(config.api_key_env, "") if config.api_key_env else ""

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(
            provider="openai_compatible",
            name=self.config.name,
            revision=self.config.revision,
            adapter_path=self.config.adapter_path,
        )

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        body = json.dumps(payload).encode()
        delay = 2.0
        last: Exception | None = None
        for _ in range(self.max_retries + 1):
            req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.config.request_timeout_s) as resp:
                    result: dict[str, Any] = json.loads(resp.read())
                    return result
            except urllib.error.HTTPError as e:
                last = e
                if e.code not in (429, 500, 502, 503, 504):
                    raise ModelError(f"HTTP {e.code} from model server: {e.read()[:500]!r}") from e
            except (urllib.error.URLError, TimeoutError) as e:
                last = e
            time.sleep(delay)
            delay *= 2
        raise ModelError(f"model server unavailable after retries: {last}")

    def generate(
        self,
        messages: list[Message],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> Generation:
        started = time.monotonic()
        data = self._post(
            {
                "model": self.config.name,
                "messages": [m.model_dump() for m in messages],
                "max_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
            }
        )
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise ModelError(f"malformed response: {str(data)[:500]}") from e
        usage = data.get("usage") or {}
        return Generation(
            text=text,
            tokens_in=int(usage.get("prompt_tokens", 0)),
            tokens_out=int(usage.get("completion_tokens", 0)),
            finish_reason=str(choice.get("finish_reason") or "stop"),
            latency_s=round(time.monotonic() - started, 3),
        )


def build_provider(config: ModelSection) -> ModelProvider:
    if config.provider == "mock":
        from gemma_swe.models.mock import MockProvider

        return MockProvider.from_file(config.mock_script) if config.mock_script else MockProvider()
    if config.provider == "openai_compatible":
        return OpenAICompatibleProvider(config)
    from gemma_swe.models.gemma import GemmaProvider

    return GemmaProvider(config)
