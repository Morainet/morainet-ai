"""Build providers for eval runs, plus the scaffolding wrapper the suite uses.

The suite is hermetic by default (``scripted``). Pointing ``--provider`` at a
real backend re-runs the same tasks as a capability probe — and a few scenarios
still need to pin *one* turn (the model must emit a specific tool call) while the
rest of the loop runs for real. ``ScriptedPrefixProvider`` is that seam.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Any

from morainet.core.models import ChatResponse, Message
from morainet.providers.base import Provider

Factory = Callable[[], Provider]


class ScriptedPrefixProvider(Provider):
    """Answer the first N turns from a script, then delegate to ``inner``.

    A scenario like "a denied dangerous tool must never run" needs the model to
    *propose* that call. Scripting the whole run hides the real model; letting the
    real model choose makes the assertion flaky. This wrapper pins only the turns
    that must be deterministic and hands everything after them to the model, so
    the framework path is exercised for real and the check stays deterministic.
    """

    def __init__(self, prefix: list[ChatResponse], inner: Provider) -> None:
        self._prefix = list(prefix)
        self._inner = inner

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"ScriptedPrefixProvider({len(self._prefix)} scripted, inner={self._inner!r})"

    async def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResponse:
        if self._prefix:
            return self._prefix.pop(0)
        return await self._inner.chat(messages, tools, response_format=response_format)

    async def stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        if self._prefix:
            scripted = self._prefix.pop(0)
            content = scripted.message.content
            if isinstance(content, str) and content:
                yield content
            return
        async for chunk in self._inner.stream(
            messages, tools, response_format=response_format
        ):
            yield chunk


def provider_factory(spec: str) -> tuple[Factory | None, str]:
    """Resolve a spec like ``ollama:qwen2.5:3b`` into ``(factory, label)``.

    ``scripted`` (the default) returns ``(None, "scripted")`` — every task then
    uses its own canned responses.
    """
    kind, _, model = spec.partition(":")
    kind = kind.strip().lower()
    model = model.strip()

    if kind in ("", "scripted", "mock"):
        return None, "scripted"

    if kind == "ollama":
        from morainet.providers.ollama import OllamaProvider

        name = model or "qwen2.5:3b"
        return (lambda: OllamaProvider(model=name), f"ollama:{name}")

    if kind in ("openai", "deepseek", "qwen", "zhipu", "moonshot", "minimax", "siliconflow"):
        from morainet.providers import (
            DeepSeekProvider,
            MiniMaxProvider,
            MoonshotProvider,
            OpenAIProvider,
            QwenProvider,
            SiliconFlowProvider,
            ZhipuProvider,
        )

        table: dict[str, type[Provider]] = {
            "openai": OpenAIProvider,
            "deepseek": DeepSeekProvider,
            "qwen": QwenProvider,
            "zhipu": ZhipuProvider,
            "moonshot": MoonshotProvider,
            "minimax": MiniMaxProvider,
            "siliconflow": SiliconFlowProvider,
        }
        cls = table[kind]
        label = f"{kind}:{model or 'default'}"
        if model:
            return (lambda: cls(model=model), label)  # type: ignore[call-arg]
        return (lambda: cls(), label)  # type: ignore[call-arg]

    if kind == "claude":
        from morainet.providers.claude import ClaudeProvider

        name = model or "claude-sonnet-4-20250514"
        return (lambda: ClaudeProvider(model=name), f"claude:{name}")

    if kind == "gemini":
        from morainet.providers.gemini import GeminiProvider

        name = model or "gemini-2.0-flash"
        return (lambda: GeminiProvider(model=name), f"gemini:{name}")

    raise ValueError(
        f"unknown provider spec {spec!r}; use 'scripted', 'ollama:<model>', "
        "'openai:<model>', 'claude:<model>', 'gemini:<model>', 'deepseek:<model>' …"
    )
