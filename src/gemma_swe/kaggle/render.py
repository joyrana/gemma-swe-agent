"""Render tool-calling conversations with the model's own chat template, masking non-assistant text.

Gemma 4's template has no ``{% generation %}`` markers, so TRL's ``assistant_only_loss`` cannot
be used. Instead each assistant turn's text is located by rendering the conversation
incrementally: ``render(messages[:i], add_generation_prompt=True)`` must be a prefix of
``render(messages[:i+1])`` and the difference is the assistant's turn. Conversations whose
template is not prefix-stable are skipped rather than mis-masked.
"""

from __future__ import annotations

from typing import Any, Protocol

IGNORE_INDEX = -100


class ChatTokenizer(Protocol):
    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any: ...

    def __call__(self, text: str, **kwargs: Any) -> Any: ...


class RenderError(ValueError):
    pass


def segments(
    tok: ChatTokenizer, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
) -> list[tuple[str, bool]]:
    """Split the rendered conversation into ``(text, trainable)`` segments."""

    def render(msgs: list[dict[str, Any]], gen: bool) -> str:
        out = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=gen)
        if not isinstance(out, str):
            raise RenderError("chat template did not return text")
        return out

    segs: list[tuple[str, bool]] = []
    done = ""
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        prefix = render(messages[:i], True)
        full = render(messages[: i + 1], False)
        if not prefix.startswith(done) or not full.startswith(prefix):
            raise RenderError(f"template is not prefix-stable at message {i}")
        if len(prefix) > len(done):
            segs.append((prefix[len(done) :], False))
        segs.append((full[len(prefix) :], True))
        done = full
    final = render(messages, False)
    if not final.startswith(done):
        raise RenderError("final render does not extend the assistant turns")
    if len(final) > len(done):
        segs.append((final[len(done) :], False))
    return segs


def tokenize_conversation(
    tok: ChatTokenizer,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    max_length: int,
) -> dict[str, list[int]]:
    """``input_ids`` / ``labels`` with labels = IGNORE_INDEX outside assistant turns."""
    ids: list[int] = []
    labels: list[int] = []
    for text, train in segments(tok, messages, tools):
        piece = list(tok(text, add_special_tokens=False)["input_ids"])
        ids += piece
        labels += piece if train else [IGNORE_INDEX] * len(piece)
    if len(ids) > max_length:
        raise RenderError(f"conversation has {len(ids)} tokens > max_length {max_length}")
    if all(lab == IGNORE_INDEX for lab in labels):
        raise RenderError("no trainable tokens")
    return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}
