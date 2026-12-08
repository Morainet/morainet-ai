"""Mermaid exporters: the HTML artifact, the CLI path, and node-name handling.

Three things here were only nominally working:

* the CLI exporters assumed `mmdc` was installed — a missing binary raised
  `FileNotFoundError` from `subprocess`, not a hint;
* `_trace_to_status_map` keyed on `Span.name` (the tool description) instead of
  `Span.node_id`, so execution colouring never matched a node;
* node names went into the diagram verbatim, so `add_node("fetch data", ...)`
  produced a chart Mermaid cannot parse.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from morainet.debug_panel import mermaid_export
from morainet.debug_panel.mermaid_export import (
    _build_enhanced_mermaid,
    _trace_to_status_map,
    export_mermaid_html,
    export_mermaid_png,
    export_mermaid_svg,
)
from morainet.exceptions import MorainetError
from morainet.observability.trace import Span
from morainet.workflow import Workflow
from morainet.workflow.mermaid import MermaidNames


def _workflow(*names: str) -> Workflow:
    wf = Workflow()
    for name in names:
        wf.add_node(name, lambda ctx: 1)
    for src, dst in zip(names, names[1:]):
        wf.connect(src, dst)
    return wf


# ---------------------------------------------------------------------------
# Node identifiers
# ---------------------------------------------------------------------------

def test_safe_names_are_left_alone() -> None:
    names = MermaidNames(["a", "b_2", "_x"])
    assert names.ref("a") == "a"
    assert names.id("b_2") == "b_2"


def test_unsafe_names_get_an_id_and_keep_their_label() -> None:
    names = MermaidNames(["fetch data"])
    assert names.id("fetch data") == "fetch_data"
    assert names.ref("fetch data") == 'fetch_data["fetch data"]'


def test_id_collisions_are_disambiguated() -> None:
    names = MermaidNames(["a b", "a-b", "a.b"])
    ids = {names.id(n) for n in ["a b", "a-b", "a.b"]}
    assert len(ids) == 3, f"sanitising must not merge nodes: {ids}"


def test_labels_escape_quotes() -> None:
    names = MermaidNames(['say "hi"'])
    assert names.ref('say "hi"').endswith('#quot;hi#quot;"]')


def test_diagram_renders_unsafe_names_as_labelled_nodes() -> None:
    wf = _workflow("fetch data", "next")
    diagram = wf.to_mermaid()
    assert 'fetch_data["fetch data"] --> next' in diagram


def test_enhanced_diagram_uses_bare_ids_for_class_statements() -> None:
    wf = _workflow("fetch data", "next")
    diagram = _build_enhanced_mermaid(wf)
    assert 'fetch_data["fetch data"] -->|depends| next' in diagram
    assert "class fetch_data root" in diagram
    assert 'click fetch_data callback "Node: fetch data"' in diagram


# ---------------------------------------------------------------------------
# Execution status
# ---------------------------------------------------------------------------

def test_status_is_attributed_by_node_id_not_tool_name() -> None:
    """A tool span's `name` is the tool, never the workflow node."""

    class Trace:
        spans = [
            Span(kind="tool", name="lookup", node_id="fetch", detail="success"),
            Span(kind="tool", name="explode", node_id="transform", detail="failed"),
        ]

    assert _trace_to_status_map(Trace()) == {"fetch": "success", "transform": "failed"}


def test_failed_wins_over_success_for_the_same_node() -> None:
    class Trace:
        spans = [
            Span(kind="tool", name="a", node_id="n", detail="success"),
            Span(kind="tool", name="b", node_id="n", detail="failed"),
            Span(kind="tool", name="c", node_id="n", detail="success"),
        ]

    assert _trace_to_status_map(Trace()) == {"n": "failed"}


def test_spans_without_a_node_are_ignored() -> None:
    class Trace:
        spans = [Span(kind="tool", name="lookup", node_id="", detail="success")]

    assert _trace_to_status_map(Trace()) == {}


def test_llm_spans_do_not_colour_nodes() -> None:
    class Trace:
        spans = [Span(kind="llm", name="gpt", node_id="n", detail="stop")]

    assert _trace_to_status_map(Trace()) == {}


def test_dict_trace_shape_is_supported() -> None:
    trace = {"spans": [{"kind": "tool", "node_id": "n", "detail": "failed"}]}
    assert _trace_to_status_map(trace) == {"n": "failed"}


def test_unknown_trace_shape_colours_nothing() -> None:
    assert _trace_to_status_map(object()) == {}


# ---------------------------------------------------------------------------
# HTML export
# ---------------------------------------------------------------------------

def test_html_export_creates_nested_directories(tmp_path: Path) -> None:
    out = export_mermaid_html(_workflow("a", "b"), tmp_path / "deep" / "dir" / "flow.txt")
    assert out.suffix == ".html", "the suffix is forced regardless of the input"
    assert out.exists()
    assert "flowchart TD" in out.read_text(encoding="utf-8")


def test_html_export_escapes_the_title(tmp_path: Path) -> None:
    out = export_mermaid_html(
        _workflow("a"), tmp_path / "f.html", title='<script>alert("x")</script>'
    )
    content = out.read_text(encoding="utf-8")
    assert "<script>alert" not in content
    assert "&lt;script&gt;" in content


def test_html_export_cannot_be_escaped_through_a_node_name(tmp_path: Path) -> None:
    """Node names reach both the diagram text and an embedded JSON literal.

    The diagram is HTML-escaped; the JSON keeps `</` escaped so it cannot close
    the script block. `<img>` inside a script literal is inert text, so the
    property to assert is that the literal still parses and keeps its value.
    """
    name = "</script><img onerror=x>"
    out = export_mermaid_html(_workflow(name), tmp_path / "f.html")
    content = out.read_text(encoding="utf-8")

    assert "</script><img" not in content, "the script block must not be closed early"
    assert "&lt;/script&gt;" in content, "the diagram text must be escaped"

    start = content.index("const dag = ") + len("const dag = ")
    dag = json.loads(content[start : content.index(";", start)])
    assert name in dag["nodes"], f"the name did not survive the literal: {dag['nodes']}"


def test_html_export_embeds_the_dag_as_json(tmp_path: Path) -> None:
    out = export_mermaid_html(_workflow("a", "b"), tmp_path / "f.html")
    content = out.read_text(encoding="utf-8")
    start = content.index("const dag = ") + len("const dag = ")
    dag = json.loads(content[start : content.index(";", start)])
    assert dag["node_count"] == 2
    assert dag["edges"] == [{"from": "a", "to": "b"}]


@pytest.mark.parametrize("theme", ["default", "neutral", "dark", "forest", "base"])
def test_html_export_accepts_known_themes(tmp_path: Path, theme: str) -> None:
    out = export_mermaid_html(_workflow("a"), tmp_path / "f.html", theme=theme)
    assert f"theme: '{theme}'" in out.read_text(encoding="utf-8")


def test_unknown_theme_is_rejected_before_writing(tmp_path: Path) -> None:
    target = tmp_path / "f.html"
    with pytest.raises(MorainetError, match="unknown mermaid theme"):
        export_mermaid_html(_workflow("a"), target, theme="neon")
    assert not target.exists(), "must fail before touching the filesystem"


# ---------------------------------------------------------------------------
# CLI exporters (mmdc is simulated)
# ---------------------------------------------------------------------------

class _RecordingRun:
    def __init__(self, exc: Exception | None = None) -> None:
        self.calls: list[list[str]] = []
        self._exc = exc

    def __call__(self, args: list[str], **kwargs: Any) -> None:
        self.calls.append(list(args))
        if self._exc is not None:
            raise self._exc

    @property
    def input_path(self) -> Path:
        args = self.calls[0]
        return Path(args[args.index("-i") + 1])


@pytest.fixture
def fake_run(monkeypatch: pytest.MonkeyPatch) -> _RecordingRun:
    recorder = _RecordingRun()
    monkeypatch.setattr(subprocess, "run", recorder)
    return recorder


def test_svg_export_passes_the_expected_flags(tmp_path: Path, fake_run: _RecordingRun) -> None:
    out = export_mermaid_svg(_workflow("a"), tmp_path / "chart", theme="dark")

    assert out == (tmp_path / "chart.svg")
    args = fake_run.calls[0]
    assert args[0] == "mmdc"
    assert args[args.index("-t") + 1] == "dark"
    assert args[args.index("--backgroundColor") + 1] == "transparent"
    assert args[args.index("-o") + 1] == str(out)


def test_png_export_passes_the_scale(tmp_path: Path, fake_run: _RecordingRun) -> None:
    out = export_mermaid_png(_workflow("a"), tmp_path / "chart", scale=3)
    args = fake_run.calls[0]
    assert out.suffix == ".png"
    assert args[args.index("-s") + 1] == "3"


def test_cli_export_creates_the_output_directory(
    tmp_path: Path, fake_run: _RecordingRun
) -> None:
    out = export_mermaid_svg(_workflow("a"), tmp_path / "deep" / "chart.svg")
    assert out.parent.is_dir()


def test_cli_export_cleans_up_the_temp_source(
    tmp_path: Path, fake_run: _RecordingRun
) -> None:
    export_mermaid_svg(_workflow("a"), tmp_path / "chart.svg")
    assert not fake_run.input_path.exists(), "the .mmd scratch file must not linger"


def test_missing_mmdc_becomes_an_install_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_fnf(*args: Any, **kwargs: Any) -> None:
        raise FileNotFoundError(2, "No such file or directory", "mmdc")

    monkeypatch.setattr(subprocess, "run", raise_fnf)
    with pytest.raises(MorainetError, match="mermaid-cli"):
        export_mermaid_svg(_workflow("a"), tmp_path / "chart.svg")


def test_mmdc_failure_reports_its_stderr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_failed(*args: Any, **kwargs: Any) -> None:
        raise subprocess.CalledProcessError(1, "mmdc", stderr="Parse error on line 2")

    monkeypatch.setattr(subprocess, "run", raise_failed)
    with pytest.raises(MorainetError, match="Parse error on line 2"):
        export_mermaid_png(_workflow("a"), tmp_path / "chart.png")


def test_mmdc_failure_still_cleans_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[str] = []

    def raise_failed(args: list[str], **kwargs: Any) -> None:
        captured.extend(args)
        raise subprocess.CalledProcessError(1, "mmdc", stderr="boom")

    monkeypatch.setattr(subprocess, "run", raise_failed)
    with pytest.raises(MorainetError):
        export_mermaid_svg(_workflow("a"), tmp_path / "chart.svg")

    scratch = captured[captured.index("-i") + 1]
    assert not Path(scratch).exists()


def test_export_all_three_formats_from_one_workflow(tmp_path: Path, fake_run: _RecordingRun) -> None:
    wf = _workflow("fetch data", "transform", "write")
    targets = [
        export_mermaid_html(wf, tmp_path / "w"),
        export_mermaid_svg(wf, tmp_path / "w"),
        export_mermaid_png(wf, tmp_path / "w"),
    ]
    assert [p.suffix for p in targets] == [".html", ".svg", ".png"]
    assert mermaid_export.__all__ == [
        "export_mermaid_html",
        "export_mermaid_svg",
        "export_mermaid_png",
    ]
