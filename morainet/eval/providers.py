"""Build providers for eval runs from a short CLI spec.

The suite is hermetic by default (``scripted``). Pointing ``--provider`` at a
real backend re-runs the same tasks as a capability probe.
"""

from __future__ import annotations

from collections.abc import Callable

from morainet.providers.base import Provider

Factory = Callable[[], Provider]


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
