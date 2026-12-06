"""One contract, every multimodal vendor adapter.

Morainet's vendor-neutral content parts must survive translation to each
vendor's native format. The shapes differ wildly (OpenAI content blocks,
Anthropic source objects, Gemini parts, Ollama's `images` array), so the
contract is stated over *meaning*, not structure:

1. every text the caller supplied still reaches the model,
2. every image is carried native where the vendor supports it, and is at least
   represented as a placeholder where it is not,
3. roles and order survive,
4. nothing raises on an empty, plain-string or unknown part.

Case in point: the Gemini adapter used to send `inlineData` with `data: ""` for
audio and files — an empty payload the API rejects — while dropping the audio
transcript on the floor. A text-only assertion would never have noticed; the
"every text survives" invariant does.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest

from morainet.core.models import Message, ToolCall
from morainet.multimodal import default_adapter

TEXT = "Describe what you see."
TRANSCRIPT = "hello there"
FILE_NAME = "contract.pdf"
IMAGE_URL = "https://example.com/photo.png"
B64_PAYLOAD = "QUJDMTIz"


def _multimodal_message() -> Message:
    return Message.user([
        {"type": "text", "text": TEXT},
        {"type": "image_url", "image_url": {"url": IMAGE_URL}},
        {"type": "image_base64", "data": B64_PAYLOAD, "media_type": "image/png"},
        {"type": "file", "file": {"file_name": FILE_NAME}},
        {"type": "audio", "audio": {"format": "mp3", "transcript": TRANSCRIPT}},
    ])


# ---------------------------------------------------------------------------
# Vendor views: (flattened text, native image carriers, roles)
# ---------------------------------------------------------------------------

def _view_openai(out: Any) -> tuple[str, int, list[str]]:
    texts: list[str] = []
    images = 0
    roles: list[str] = []
    for msg in out:
        roles.append(msg["role"])
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if block.get("type") == "text":
                    texts.append(block.get("text", ""))
                elif block.get("type") == "image_url":
                    images += 1
        else:
            texts.append(content or "")
    return "\n".join(texts), images, roles


def _view_anthropic(out: Any) -> tuple[str, int, list[str]]:
    system, messages = out
    texts = [system] if system else []
    images = 0
    roles: list[str] = []
    for msg in messages:
        roles.append(msg["role"])
        content = msg.get("content")
        if isinstance(content, str):
            texts.append(content)
            continue
        for block in content or []:
            kind = block.get("type")
            if kind == "text":
                texts.append(block.get("text", ""))
            elif kind == "image":
                images += 1
            elif kind == "tool_result":
                texts.append(str(block.get("content", "")))
    return "\n".join(texts), images, roles


def _view_gemini(out: Any) -> tuple[str, int, list[str]]:
    system, contents = out
    texts = [system["parts"][0]["text"]] if system else []
    images = 0
    roles: list[str] = []
    for entry in contents:
        roles.append(entry["role"])
        for part in entry["parts"]:
            if "text" in part:
                texts.append(part["text"])
            elif "inlineData" in part or "fileData" in part:
                images += 1
            elif "functionResponse" in part:
                texts.append(str(part["functionResponse"]["response"].get("result", "")))
    return "\n".join(texts), images, roles


def _view_flat(out: Any) -> tuple[str, int, list[str]]:
    """Ollama and the generic adapter share a flat message shape."""
    texts: list[str] = []
    images = 0
    roles: list[str] = []
    for msg in out:
        roles.append(msg["role"])
        texts.append(msg.get("content") or "")
        images += len(msg.get("images", []))
    return "\n".join(texts), images, roles


@dataclass(frozen=True)
class Vendor:
    name: str
    convert: Callable[[list[Message]], Any]
    view: Callable[[Any], tuple[str, int, list[str]]]
    carries_images: bool
    hoists_system: bool


VENDORS = [
    Vendor("openai", default_adapter.to_openai, _view_openai, True, False),
    Vendor("anthropic", default_adapter.to_anthropic, _view_anthropic, True, True),
    Vendor("gemini", default_adapter.to_gemini, _view_gemini, True, True),
    Vendor("ollama", default_adapter.to_ollama, _view_flat, True, False),
    Vendor("generic", default_adapter.to_generic, _view_flat, False, False),
]

VENDOR_PARAMS = pytest.mark.parametrize("vendor", VENDORS, ids=[v.name for v in VENDORS])


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------

@VENDOR_PARAMS
def test_text_survives_translation(vendor: Vendor) -> None:
    text, _, _ = vendor.view(vendor.convert([_multimodal_message()]))
    assert TEXT in text, f"{vendor.name} dropped the user's text"


@VENDOR_PARAMS
def test_audio_transcript_survives(vendor: Vendor) -> None:
    """A part with no binary payload must degrade to text, never to empty bytes."""
    text, _, _ = vendor.view(vendor.convert([_multimodal_message()]))
    assert TRANSCRIPT in text, f"{vendor.name} lost the audio transcript"


@VENDOR_PARAMS
def test_file_name_survives(vendor: Vendor) -> None:
    text, _, _ = vendor.view(vendor.convert([_multimodal_message()]))
    assert FILE_NAME in text, f"{vendor.name} lost the attachment name"


@VENDOR_PARAMS
def test_every_image_is_accounted_for(vendor: Vendor) -> None:
    """An image is either carried natively or announced in text — never lost.

    Ollama cannot fetch a URL and the generic adapter carries no images at all;
    both must degrade to a placeholder instead of silently discarding the part.
    """
    text, carried, _ = vendor.view(vendor.convert([_multimodal_message()]))
    placeholders = text.count("[Image]")
    assert carried + placeholders == 2, (
        f"{vendor.name}: 2 images in, {carried} carried + {placeholders} placeholder(s)"
    )


@VENDOR_PARAMS
def test_text_only_vendor_names_the_images(vendor: Vendor) -> None:
    if vendor.carries_images:
        pytest.skip("vendor carries images natively")
    text, carried, _ = vendor.view(vendor.convert([_multimodal_message()]))
    assert carried == 0, "the generic adapter must not fabricate image payloads"
    assert "[Image]" in text, "a text-only vendor must still signal that an image existed"


@VENDOR_PARAMS
def test_plain_text_messages_pass_through(vendor: Vendor) -> None:
    messages = [Message.system("be brief"), Message.user("hi"), Message.assistant("hello")]
    text, images, roles = vendor.view(vendor.convert(messages))
    assert "hi" in text and "hello" in text
    assert images == 0
    if vendor.hoists_system:
        assert "system" not in roles, f"{vendor.name} should hoist the system message"
        assert "be brief" in text
    else:
        assert "system" in roles


@VENDOR_PARAMS
def test_roles_and_order_are_preserved(vendor: Vendor) -> None:
    messages = [Message.user("first"), Message.assistant("second"), Message.user("third")]
    _, _, roles = vendor.view(vendor.convert(messages))
    assert len(roles) == 3
    assert roles[0] == "user"
    assert roles[1] in ("assistant", "model")
    assert roles[2] == "user"


@VENDOR_PARAMS
def test_empty_and_none_content_do_not_crash(vendor: Vendor) -> None:
    messages = [Message(role="user", content=""), Message(role="assistant", content=None)]
    vendor.view(vendor.convert(messages))  # must not raise


@VENDOR_PARAMS
def test_unknown_part_type_is_not_silently_dropped(vendor: Vendor) -> None:
    """Forward compatibility: a part type this version doesn't know must survive.

    Vendors that pass blocks through keep it structurally; vendors that flatten
    to text must mark it. Searched over the whole payload rather than one field,
    because "where" is each vendor's business and "lost" is not.
    """
    message = Message.user([{"type": "hologram", "payload": "SHOULD_SURVIVE"}])
    payload = json.dumps(vendor.convert([message]), default=str, ensure_ascii=False)
    assert "SHOULD_SURVIVE" in payload or "hologram" in payload, (
        f"{vendor.name} silently dropped an unknown content part"
    )


# ---------------------------------------------------------------------------
# Vendor-specific shapes worth pinning
# ---------------------------------------------------------------------------

def test_openai_turns_base64_into_a_data_uri() -> None:
    out = default_adapter.to_openai([_multimodal_message()])
    blocks = out[0]["content"]
    data_uris = [
        b["image_url"]["url"] for b in blocks
        if b.get("type") == "image_url" and b["image_url"]["url"].startswith("data:")
    ]
    assert data_uris == [f"data:image/png;base64,{B64_PAYLOAD}"]


def test_anthropic_keeps_media_type_for_base64() -> None:
    _, messages = default_adapter.to_anthropic([_multimodal_message()])
    blocks = [b for b in messages[0]["content"] if b["type"] == "image"]
    assert blocks[0]["source"] == {"type": "url", "url": IMAGE_URL}
    assert blocks[1]["source"]["type"] == "base64"
    assert blocks[1]["source"]["media_type"] == "image/png"


def test_ollama_strips_the_data_uri_prefix() -> None:
    out = default_adapter.to_ollama([_multimodal_message()])
    assert out[0]["images"] == [B64_PAYLOAD], "Ollama wants raw base64, not a data URI"


def test_gemini_file_uri_carries_a_mime_type() -> None:
    _, contents = default_adapter.to_gemini([_multimodal_message()])
    file_parts = [p["fileData"] for p in contents[0]["parts"] if "fileData" in p]
    assert file_parts == [{"mimeType": "image/png", "fileUri": IMAGE_URL}]


def test_gemini_function_response_uses_the_function_name() -> None:
    """Gemini matches tool results by name; a call id is not a name."""
    messages = [
        Message.user("look it up"),
        Message.assistant("calling", tool_calls=[
            ToolCall(id="call-1", name="lookup", arguments={"q": "x"}),
        ]),
        Message.tool("42", tool_call_id="call-1"),
    ]
    _, contents = default_adapter.to_gemini(messages)
    response = contents[-1]["parts"][0]["functionResponse"]
    assert response["name"] == "lookup"
    assert response["response"]["result"] == "42"


def test_anthropic_maps_tool_calls_and_results() -> None:
    messages = [
        Message.user("look it up"),
        Message.assistant("calling", tool_calls=[
            ToolCall(id="call-1", name="lookup", arguments={"q": "x"}),
        ]),
        Message.tool("42", tool_call_id="call-1"),
    ]
    _, converted = default_adapter.to_anthropic(messages)
    tool_use = [b for b in converted[1]["content"] if b["type"] == "tool_use"][0]
    tool_result = [b for b in converted[2]["content"] if b["type"] == "tool_result"][0]
    assert tool_use["id"] == "call-1"
    assert tool_result["tool_use_id"] == "call-1"
