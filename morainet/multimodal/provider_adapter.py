"""Provider adapters for multimodal content translation.

Each LLM vendor has a different multimodal format. This module provides a
unified adapter that translates Morainet's vendor-neutral ``Content`` format
to each vendor's native representation.

Supported vendors / image handling:
- **OpenAI / GPT-4V** — ``image_url`` content parts (URL or data-URI)
- **Anthropic / Claude 3 Vision** — ``content`` blocks with ``source``
- **Google / Gemini** — ``inlineData`` parts
- **Ollama** — ``images`` field (base64 list)

Usage::

    from morainet.multimodal import default_adapter

    openai_msgs = default_adapter.to_openai(messages)
    anthropic_msgs = default_adapter.to_anthropic(messages)
    ollama_msgs = default_adapter.to_ollama(messages)
    gemini_content = default_adapter.to_gemini(messages)
"""

from __future__ import annotations

from typing import Any

from morainet.core.models import Message, Role


# ---------------------------------------------------------------------------
# Content block type detection
# ---------------------------------------------------------------------------


def _is_multimodal(content: Any) -> bool:
    """Check if content is a multimodal block list (not plain str)."""
    return isinstance(content, list) and len(content) > 0


_MIME_BY_SUFFIX = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".pdf": "application/pdf",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
}


def _guess_mime_type(url: str, default: str = "application/octet-stream") -> str:
    """Best-effort mime type from a URL/path suffix (Gemini needs one with fileData)."""
    path = url.split("?", 1)[0].split("#", 1)[0]
    suffix = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    return _MIME_BY_SUFFIX.get(f".{suffix}", default)


def _extract_images(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract image parts from a content list."""
    images: list[dict[str, Any]] = []
    for item in content:
        if item.get("type") in ("image_url", "image"):
            image_url = item.get("image_url", {})
            if isinstance(image_url, dict):
                images.append(image_url)
            else:
                images.append({"url": str(image_url)})
    return images


def _extract_text(content: list[dict[str, Any]]) -> str:
    """Flatten a content list into text for vendors that cannot carry parts.

    Every part leaves a trace: an image becomes ``[Image]``, an audio clip falls
    back to its transcript, an attachment to its name. A part type the framework
    does not know yet is marked rather than dropped — silently discarding content
    a caller supplied is the worst of the available failures.
    """
    parts: list[str] = []
    for item in content:
        kind = item.get("type", "text")
        if kind == "text":
            parts.append(item.get("text", ""))
        elif kind in ("image_url", "image", "image_base64"):
            parts.append("[Image]")
        elif kind == "audio":
            a = item.get("audio", {})
            parts.append(a.get("transcript", "[Audio]"))
        elif kind == "file":
            f = item.get("file", {})
            parts.append(f"[File: {f.get('file_name', 'unknown')}]")
        else:
            parts.append(f"[unsupported content part: {kind}]")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Multimodal adapter — registry pattern
# ---------------------------------------------------------------------------


class MultimodalAdapter:
    """Translate Morainet Messages to vendor-specific multimodal formats.

    This is the central switchboard. Each ``to_*`` method inspects
    ``Message.content`` and routes plain text directly or builds rich
    multimodal blocks for the target vendor.

    Extend by registering custom adapters::

        adapter.register("my_vendor", lambda msg: ...)
    """

    def __init__(self) -> None:
        self._custom: dict[str, Any] = {}

    def register(self, vendor: str, adapter_fn: Any) -> None:
        """Register a custom vendor adapter function.

        Adapter receives ``(messages: list[Message])`` and returns
        ``list[dict]``.
        """
        self._custom[vendor] = adapter_fn

    # -- OpenAI / GPT-4V ------------------------------------------------

    def to_openai(self, messages: list[Message]) -> list[dict[str, Any]]:
        """Convert messages to OpenAI Chat Completions format.

        Text-only messages → ``{"role": ..., "content": "..."}``
        Multimodal messages → ``{"role": ..., "content": [...]}``
        """
        result: list[dict[str, Any]] = []
        for m in messages:
            msg: dict[str, Any] = {"role": m.role.value}

            if m.role == Role.TOOL:
                msg["content"] = m.content or ""
                msg["tool_call_id"] = m.tool_call_id
            elif _is_multimodal(m.content) and m.role == Role.USER:
                # Build OpenAI multimodal content array
                blocks: list[dict[str, Any]] = []
                for item in m.content:  # type: ignore[union-attr]
                    if item.get("type") == "image_base64":  # type: ignore[union-attr]
                        # Normalize to standard image_url + data URI
                        b64 = item.get("data", "")  # type: ignore[union-attr]
                        media = item.get("media_type", "image/jpeg")  # type: ignore[union-attr]
                        data_uri = f"data:{media};base64,{b64}"
                        blocks.append({
                            "type": "image_url",
                            "image_url": {"url": data_uri, "detail": item.get("detail", "auto")},  # type: ignore[union-attr]
                        })
                    elif item.get("type") == "audio":  # type: ignore[union-attr]
                        # OpenAI doesn't support native audio input blocks
                        audio = item.get("audio", {})  # type: ignore[union-attr]
                        transcript = audio.get("transcript", "")
                        if transcript:
                            blocks.append({"type": "text", "text": f"[Audio transcript]: {transcript}"})
                        else:
                            blocks.append({"type": "text", "text": f"[Audio: {audio.get('format', 'unknown')}]"})
                    elif item.get("type") == "file":  # type: ignore[union-attr]
                        f = item.get("file", {})  # type: ignore[union-attr]
                        blocks.append({"type": "text", "text": f"[File: {f.get('file_name', 'unknown')}]"})
                    else:
                        blocks.append(item)  # type: ignore[arg-type]
                msg["content"] = blocks if blocks else ""
            else:
                msg["content"] = m.content or ""

            if m.tool_calls:
                import json
                msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for tc in m.tool_calls
                ]
            result.append(msg)
        return result

    # -- Anthropic / Claude 3 Vision -----------------------------------

    def to_anthropic(
        self, messages: list[Message]
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Convert messages to Anthropic Messages API format.

        Returns (system_prompt, converted_messages).
        Image parts become ``source`` blocks with base64 data.
        """
        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []

        for m in messages:
            if m.role == Role.SYSTEM:
                if m.content:
                    system_parts.append(
                        m.content if isinstance(m.content, str)
                        else _extract_text(m.content)
                    )
                continue

            if m.role == Role.TOOL:
                converted.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": m.tool_call_id,
                        "content": m.content or "",
                    }],
                })
                continue

            if m.role == Role.ASSISTANT and m.tool_calls:
                blocks: list[dict[str, Any]] = []
                if m.content:
                    blocks.append(
                        {"type": "text", "text": m.content if isinstance(m.content, str) else ""}
                    )
                for tc in m.tool_calls:
                    blocks.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments,
                    })
                converted.append({"role": "assistant", "content": blocks})
                continue

            # User / plain assistant
            if _is_multimodal(m.content) and m.role == Role.USER:
                blocks = self._build_anthropic_blocks(m.content)  # type: ignore[arg-type]
                converted.append({"role": "user", "content": blocks})
            else:
                text = m.content if isinstance(m.content, str) else _extract_text(m.content or [])
                converted.append({"role": m.role.value, "content": text or ""})

        system = "\n\n".join(system_parts) if system_parts else None
        return system, converted

    def _build_anthropic_blocks(self, content: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Build Anthropic content blocks from a multimodal content list."""
        blocks: list[dict[str, Any]] = []

        for item in content:
            t = item.get("type", "text")
            if t == "text":
                blocks.append({"type": "text", "text": item.get("text", "")})
            elif t in ("image_url", "image"):
                img = item.get("image_url", {})
                if isinstance(img, dict):
                    url = img.get("url", "")
                else:
                    url = str(img)

                if url.startswith("data:"):
                    # data:image/png;base64,...
                    header, b64 = url.split(",", 1)
                    media_type = "image/jpeg"
                    if ":" in header.split(";")[0]:
                        media_type = header.split(":")[1].split(";")[0]
                    blocks.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": b64,
                        },
                    })
                else:
                    blocks.append({
                        "type": "image",
                        "source": {"type": "url", "url": url},
                    })

            elif t == "image_base64":
                b64 = item.get("data", "")
                media = item.get("media_type", "image/jpeg")
                blocks.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media,
                        "data": b64,
                    },
                })
            elif t == "audio":
                audio = item.get("audio", {})
                transcript = audio.get("transcript", "")
                if transcript:
                    blocks.append({"type": "text", "text": f"[Audio transcript]: {transcript}"})
                else:
                    blocks.append({"type": "text", "text": f"[Audio: {audio.get('format', 'unknown')}]"})
            elif t == "file":
                f = item.get("file", {})
                blocks.append({"type": "text", "text": f"[File: {f.get('file_name', 'unknown')}]"})
            else:
                blocks.append({"type": "text", "text": str(item)})
        return blocks

    # -- Google / Gemini --------------------------------------------------

    def to_gemini(
        self, messages: list[Message]
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        """Convert messages to Gemini GenerateContent format.

        Returns (system_instruction, contents).
        """
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []

        for m in messages:
            if m.role == Role.SYSTEM:
                if m.content:
                    system_parts.append(
                        m.content if isinstance(m.content, str)
                        else _extract_text(m.content)
                    )
                continue

            if m.role == Role.TOOL:
                # Gemini matches a functionResponse by *name*, not by call id. The
                # name only exists on the assistant turn that made the call, so
                # look it up; falling back to the id is better than dropping it.
                contents.append({
                    "role": "user",
                    "parts": [{
                        "functionResponse": {
                            "name": self._tool_name_for(messages, m.tool_call_id) or (m.tool_call_id or ""),
                            "response": {"result": m.content or ""},
                        }
                    }],
                })
                continue

            if m.role == Role.ASSISTANT and m.tool_calls:
                parts: list[dict[str, Any]] = []
                if m.content:
                    parts.append({"text": m.content if isinstance(m.content, str) else ""})
                for tc in m.tool_calls:
                    parts.append({"functionCall": {"name": tc.name, "args": tc.arguments}})
                contents.append({"role": "model", "parts": parts})
                continue

            # User / plain assistant — build parts
            role_str = "model" if m.role == Role.ASSISTANT else "user"

            if _is_multimodal(m.content) and m.role == Role.USER:
                parts = self._build_gemini_parts(m.content)  # type: ignore[arg-type]
                contents.append({"role": role_str, "parts": parts})
            else:
                text = m.content if isinstance(m.content, str) else _extract_text(m.content or [])
                contents.append({"role": role_str, "parts": [{"text": text or ""}]})

        system = (
            {"parts": [{"text": "\n\n".join(system_parts)}]}
            if system_parts else None
        )
        return system, contents

    @staticmethod
    def _tool_name_for(messages: list[Message], call_id: str | None) -> str:
        """Resolve the function name behind a tool_call_id."""
        if not call_id:
            return ""
        for message in messages:
            for call in message.tool_calls:
                if call.id == call_id:
                    return call.name
        return ""

    def _build_gemini_parts(self, content: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Build Gemini parts from a multimodal content list.

        Gemini rejects an ``inlineData`` without a payload, so a part that only
        carries an audio transcript or a file name degrades to text instead of
        being sent as empty bytes — losing it either way would silently drop
        information the model was supposed to see.
        """
        parts: list[dict[str, Any]] = []

        for item in content:
            t = item.get("type", "text")
            if t == "text":
                parts.append({"text": item.get("text", "")})
            elif t in ("image_url", "image"):
                img = item.get("image_url", {})
                if isinstance(img, dict):
                    url = img.get("url", "")
                else:
                    url = str(img)

                if url.startswith("data:"):
                    header, b64 = url.split(",", 1)
                    media_type = "image/jpeg"
                    if ":" in header.split(";")[0]:
                        media_type = header.split(":")[1].split(";")[0]
                    parts.append({
                        "inlineData": {"mimeType": media_type, "data": b64},
                    })
                else:
                    # Gemini requires a mimeType alongside a file URI.
                    parts.append({
                        "fileData": {
                            "mimeType": _guess_mime_type(url, "image/jpeg"),
                            "fileUri": url,
                        },
                    })

            elif t == "image_base64":
                parts.append({
                    "inlineData": {
                        "mimeType": item.get("media_type", "image/jpeg"),
                        "data": item.get("data", ""),
                    },
                })
            elif t == "audio":
                audio = item.get("audio", {})
                data = audio.get("data", "")
                if data:
                    parts.append({
                        "inlineData": {
                            "mimeType": f"audio/{audio.get('format', 'mp3')}",
                            "data": data,
                        },
                    })
                else:
                    transcript = audio.get("transcript", "")
                    parts.append({
                        "text": f"[Audio transcript]: {transcript}" if transcript
                        else f"[Audio: {audio.get('format', 'unknown')}]",
                    })
            elif t == "file":
                f = item.get("file", {})
                data = f.get("data", "")
                if data:
                    parts.append({
                        "inlineData": {
                            "mimeType": f.get("mime_type", "application/octet-stream"),
                            "data": data,
                        },
                    })
                else:
                    parts.append({"text": f"[File: {f.get('file_name', 'unknown')}]"})
            else:
                parts.append({"text": str(item)})
        return parts

    # -- Ollama ------------------------------------------------------------

    def to_ollama(self, messages: list[Message]) -> list[dict[str, Any]]:
        """Convert messages to Ollama /api/chat format.

        Ollama supports an ``images`` field on user messages (list of base64).
        """
        converted: list[dict[str, Any]] = []
        for m in messages:
            msg: dict[str, Any] = {"role": m.role.value}

            if _is_multimodal(m.content) and m.role == Role.USER:
                # Text and images are built in one pass so an image is either
                # carried in `images` or announced as "[Image]" — never both,
                # which would show the model the same picture twice.
                chunks: list[str] = []
                ollama_images: list[str] = []
                for item in m.content:  # type: ignore[union-attr]
                    kind = item.get("type", "text")  # type: ignore[union-attr]
                    if kind == "text":
                        chunks.append(item.get("text", ""))  # type: ignore[union-attr]
                    elif kind in ("image_url", "image"):  # type: ignore[union-attr]
                        img = item.get("image_url", {})  # type: ignore[union-attr]
                        url = img.get("url", "") if isinstance(img, dict) else str(img)
                        if url.startswith("data:image/"):
                            ollama_images.append(url.split(",", 1)[1])
                        else:
                            # Ollama takes base64 only; it cannot fetch a URL.
                            chunks.append("[Image]")
                    elif kind == "image_base64":  # type: ignore[union-attr]
                        ollama_images.append(item.get("data", ""))  # type: ignore[union-attr]
                    elif kind == "audio":  # type: ignore[union-attr]
                        audio = item.get("audio", {})  # type: ignore[union-attr]
                        chunks.append(audio.get("transcript", "[Audio]"))
                    elif kind == "file":  # type: ignore[union-attr]
                        f = item.get("file", {})  # type: ignore[union-attr]
                        chunks.append(f"[File: {f.get('file_name', 'unknown')}]")
                    else:
                        chunks.append(f"[unsupported content part: {kind}]")

                msg["content"] = " ".join(chunks)
                if ollama_images:
                    msg["images"] = ollama_images
            else:
                msg["content"] = m.content if isinstance(m.content, str) else (
                    _extract_text(m.content or []) if m.content else ""
                )

            if m.tool_calls:
                msg["tool_calls"] = [
                    {"function": {"name": tc.name, "arguments": tc.arguments}}
                    for tc in m.tool_calls
                ]
            converted.append(msg)
        return converted

    # -- Generic (best-effort) ---------------------------------------------

    def to_generic(self, messages: list[Message]) -> list[dict[str, Any]]:
        """Convert to a best-effort generic format.

        Images are desugared to text placeholders; text is preserved.
        Suitable for text-only models.
        """
        converted: list[dict[str, Any]] = []
        for m in messages:
            msg: dict[str, Any] = {"role": m.role.value}
            if m.content is None:
                msg["content"] = ""
            elif isinstance(m.content, str):
                msg["content"] = m.content
            else:
                msg["content"] = _extract_text(m.content)
            if m.tool_calls:
                msg["tool_calls"] = [
                    {"function": {"name": tc.name, "arguments": tc.arguments}}
                    for tc in m.tool_calls
                ]
            if m.tool_call_id is not None:
                msg["tool_call_id"] = m.tool_call_id
            converted.append(msg)
        return converted


# ---------------------------------------------------------------------------
# Default instance
# ---------------------------------------------------------------------------


default_adapter = MultimodalAdapter()
"""The default multimodal adapter instance used throughout the framework."""


def get_adapter(vendor: str) -> "MultimodalAdapter":
    """Get a configured adapter for a specific vendor.

    Args:
        vendor: ``"openai"``, ``"anthropic"``, ``"gemini"``, ``"ollama"``.

    Returns a MultimodalAdapter. The same adapter handles all vendors.
    """
    return default_adapter


def register_adapter(vendor: str, adapter_fn: Any) -> None:
    """Register a custom vendor adapter on the default instance."""
    default_adapter.register(vendor, adapter_fn)
