"""Model provider tests (no GPU). The OpenAI-compatible client is tested against a local
stdlib HTTP server that mimics a vLLM endpoint."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

from gemma_swe.config import ConfigError, ModelSection, build_config
from gemma_swe.models.gemma import fold_system_prompt
from gemma_swe.models.inference import OpenAICompatibleProvider, build_provider
from gemma_swe.models.interface import Message, ModelError
from gemma_swe.models.mock import MockProvider

MSGS = [Message(role="system", content="sys"), Message(role="user", content="hi")]


def _gen(p, msgs=MSGS):  # type: ignore[no-untyped-def]
    return p.generate(msgs, max_new_tokens=16, temperature=0.0, top_p=1.0, seed=1)


def test_mock_mode_aware_scripts() -> None:
    p = MockProvider({"structured:t": ["a"], "t": ["b"]})
    p.begin_task("t", mode="structured")
    assert _gen(p).text == "a"
    p.begin_task("t", mode="unconstrained")
    assert _gen(p).text == "b"
    p.begin_task("other")
    assert "give_up" in _gen(p).text


def test_mock_from_bad_file(tmp_path: Path) -> None:
    f = tmp_path / "s.json"
    f.write_text("[1, 2]")
    with pytest.raises(ModelError):
        MockProvider.from_file(f)


def test_fold_system_prompt() -> None:
    out = fold_system_prompt(MSGS)
    assert out == [{"role": "user", "content": "sys\n\nhi"}]


def test_openai_provider_requires_base_url() -> None:
    with pytest.raises(ConfigError, match="base_url"):
        build_config({"experiment": {"name": "x"}, "model": {"provider": "openai_compatible"}})


class _Handler(BaseHTTPRequestHandler):
    requests: ClassVar[list[dict]] = []
    fail_first = 0

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.requests.append({"body": body, "auth": self.headers.get("Authorization")})
        if _Handler.fail_first > 0:
            _Handler.fail_first -= 1
            self.send_response(503)
            self.end_headers()
            return
        payload = {
            "choices": [{"message": {"content": "pong"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 1},
        }
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[str]:
    _Handler.requests = []
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_openai_compatible_roundtrip(server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_MODEL_KEY", "secret-key")
    cfg = ModelSection(
        provider="openai_compatible",
        name="google/gemma-4-E4B-it",
        base_url=server,
        api_key_env="TEST_MODEL_KEY",
    )
    p = build_provider(cfg)
    assert isinstance(p, OpenAICompatibleProvider)
    g = _gen(p)
    assert g.text == "pong" and g.tokens_in == 7 and g.tokens_out == 1
    req = _Handler.requests[-1]
    assert req["body"]["model"] == "google/gemma-4-E4B-it" and req["body"]["seed"] == 1
    assert req["auth"] == "Bearer secret-key"


def test_openai_compatible_retries_5xx(server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda s: None)
    _Handler.fail_first = 2
    p = OpenAICompatibleProvider(
        ModelSection(provider="openai_compatible", name="m", base_url=server)
    )
    assert _gen(p).text == "pong"
    assert len(_Handler.requests) == 3
