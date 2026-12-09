"""Document parsing and chunking.

The chunker had a hang rather than a visible bug: an overlap at or above the
chunk size left the splitter's cursor standing still, so `split()` never
returned. The shipped default overlap is 200, so `DocumentLoader(chunk_size=150)`
— "I want smaller chunks" — hung an embedding job forever, with no error and no
output.

The rest are quiet data problems: `.tsv` was handed the comma-delimited parser,
an uppercase `.PDF` was rejected as an unknown format, and a CSV whose first row
is a one-cell title had every later column truncated away.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from morainet.memory.document_parser import (
    CSVParser,
    DocumentLoader,
    DocumentParser,
    MarkdownParser,
    ParsedChunk,
    ParsedDocument,
    TextChunker,
    _get_parser,
    register_parser,
)
from morainet.memory.embeddings import HashEmbedder
from morainet.memory.stores import InMemoryVectorStore


def _has(module: str) -> bool:
    try:
        __import__(module)
    except ImportError:
        return False
    return True


# ===========================================================================
# Chunker configuration
# ===========================================================================

@pytest.mark.parametrize(
    ("size", "overlap", "message"),
    [
        (0, 0, "chunk_size must be positive"),
        (-10, 0, "chunk_size must be positive"),
        (100, 100, "must be smaller than"),
        (100, 200, "must be smaller than"),   # the shipped default overlap
        (100, -1, "must not be negative"),
    ],
)
def test_rejects_configurations_that_cannot_terminate(size: int, overlap: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        TextChunker(chunk_size=size, chunk_overlap=overlap)


def test_rejects_an_unknown_mode() -> None:
    with pytest.raises(ValueError, match="unknown chunk mode"):
        TextChunker(mode="semantic")


@pytest.mark.parametrize("mode", ["fixed", "recursive"])
def test_accepts_valid_configurations(mode: str) -> None:
    assert TextChunker(chunk_size=10, chunk_overlap=0, mode=mode).mode == mode


def test_small_chunks_no_longer_hang() -> None:
    """Regression: chunk_size=100 with the default overlap of 200 looped forever."""
    chunks = TextChunker(chunk_size=100, chunk_overlap=99).split("x" * 500)
    assert chunks
    assert max(len(c) for c in chunks) <= 100


def test_fixed_splitter_terminates_even_if_attributes_are_mutated() -> None:
    """The attributes are public; bypassing the constructor must not hang."""
    chunker = TextChunker(chunk_size=50, chunk_overlap=10)
    chunker.chunk_overlap = 10_000
    assert len(chunker._split_fixed("y" * 120)) == 120, "one char per chunk beats looping"


# ===========================================================================
# Chunker behaviour
# ===========================================================================

def test_text_chunker_fixed() -> None:
    chunker = TextChunker(chunk_size=10, chunk_overlap=2, mode="fixed")
    chunks = chunker.split("a" * 25)
    assert len(chunks) >= 3
    assert chunks[0][-2:] == chunks[1][:2]  # overlap preserved across the boundary


def test_text_chunker_recursive() -> None:
    chunker = TextChunker(chunk_size=20, chunk_overlap=0, mode="recursive")
    chunks = chunker.split("First sentence. Second sentence. Third sentence here.")
    assert len(chunks) >= 1
    assert all(len(c) <= 20 for c in chunks)


def test_text_chunker_empty() -> None:
    assert TextChunker().split("") == []


@pytest.mark.parametrize("mode", ["fixed", "recursive"])
def test_chunks_respect_the_size_limit(mode: str) -> None:
    text = "\n\n".join(f"Paragraph {i}. " + "sentence. " * 20 for i in range(5))
    chunks = TextChunker(chunk_size=200, chunk_overlap=40, mode=mode).split(text)

    assert chunks
    assert max(len(c) for c in chunks) <= 200
    assert all(c.strip() for c in chunks), "an empty chunk is a wasted embedding call"


@pytest.mark.parametrize("mode", ["fixed", "recursive"])
def test_no_content_is_lost(mode: str) -> None:
    """Every word must appear in some chunk, overlap or not."""
    words = [f"w{i:04d}" for i in range(300)]
    chunks = TextChunker(chunk_size=120, chunk_overlap=30, mode=mode).split(" ".join(words))

    seen = {word for chunk in chunks for word in chunk.split()}
    assert seen == set(words), f"missing: {sorted(set(words) - seen)[:5]}"


def test_cjk_text_is_split() -> None:
    chunks = TextChunker(chunk_size=40, chunk_overlap=5).split("句子。" * 60)
    assert max(len(c) for c in chunks) <= 40


# ===========================================================================
# Format parsers
# ===========================================================================

def test_markdown_parser_strips_frontmatter(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text("---\ntitle: Hello\n---\n\n# Heading\n\nBody text.\n", encoding="utf-8")
    text = MarkdownParser().parse(doc)
    assert "title: Hello" not in text
    assert "Body text." in text


def test_markdown_keeps_body_only_files(tmp_path: Path) -> None:
    doc = tmp_path / "b.md"
    doc.write_text("# Title\n\ntext", encoding="utf-8")
    assert MarkdownParser().parse(doc) == "# Title\n\ntext"


def test_markdown_strips_a_byte_order_mark(tmp_path: Path) -> None:
    doc = tmp_path / "c.md"
    doc.write_bytes("\ufeff# Body".encode("utf-8"))
    assert MarkdownParser().parse(doc) == "# Body"


def test_csv_parser(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("name,age\nalice,30\nbob,25\n", encoding="utf-8")
    text = CSVParser().parse(path)
    assert "name" in text
    assert "alice" in text


def test_csv_renders_a_pipe_table(tmp_path: Path) -> None:
    path = tmp_path / "t.csv"
    path.write_text("name,age\nAlice,30\n", encoding="utf-8")
    assert CSVParser().parse(path) == "name | age\n--- | ---\nAlice | 30"


def test_csv_keeps_columns_beyond_the_header(tmp_path: Path) -> None:
    """A one-cell title row above the real header used to truncate the rest."""
    path = tmp_path / "w.csv"
    path.write_text("Report 2026\nname,age,city\nAlice,30,NYC\n", encoding="utf-8")
    text = CSVParser().parse(path)
    assert "Alice | 30 | NYC" in text
    assert "--- | --- | ---" in text


def test_csv_pads_short_rows(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    path.write_text("a,b,c\n1,2\n", encoding="utf-8")
    assert CSVParser().parse(path).endswith("1 | 2 | ")


def test_csv_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "e.csv"
    path.write_text("", encoding="utf-8")
    assert CSVParser().parse(path) == ""


def test_csv_truncation_is_visible(tmp_path: Path) -> None:
    path = tmp_path / "m.csv"
    path.write_text("a\n1\n2\n3\n", encoding="utf-8")
    text = CSVParser(max_rows=2).parse(path)
    assert "truncated" in text
    assert "\n3" not in text


def test_csv_handles_a_bom(tmp_path: Path) -> None:
    path = tmp_path / "b.csv"
    path.write_bytes("\ufeffname,age\nAlice,30\n".encode("utf-8"))
    assert CSVParser().parse(path).startswith("name | age")


# ===========================================================================
# Registry
# ===========================================================================

def test_tsv_uses_a_tab_delimiter() -> None:
    """`.tsv` used to get the comma-delimited parser: one column, no error."""
    parser = _get_parser(".tsv")
    assert isinstance(parser, CSVParser)
    assert parser.delimiter == "\t"


def test_get_parser_unknown_extension() -> None:
    with pytest.raises(ValueError, match="No parser"):
        _get_parser(".xyz")


def test_unknown_extension_lists_the_formats() -> None:
    with pytest.raises(ValueError, match="Supported formats"):
        _get_parser(".xyz")


def test_extension_lookup_is_case_insensitive() -> None:
    assert isinstance(_get_parser(".MD"), MarkdownParser)


def test_register_parser_custom() -> None:
    class MyParser(MarkdownParser):
        pass

    register_parser(".mypy", MyParser)
    assert _get_parser(".mypy") is not None


def test_register_parser_accepts_a_preconfigured_parser(tmp_path: Path) -> None:
    """A factory, so a parser with a custom delimiter can be registered."""
    register_parser(".semi", lambda: CSVParser(delimiter=";"))
    path = tmp_path / "a.semi"
    path.write_text("a;b\n1;2\n", encoding="utf-8")
    assert _get_parser(".SEMI").parse(path) == "a | b\n--- | ---\n1 | 2"


def test_register_parser_adds_the_leading_dot() -> None:
    class Upper(DocumentParser):
        def parse(self, path: str | Path) -> str:
            return Path(path).read_text(encoding="utf-8").upper()

    register_parser("upper", Upper)
    assert isinstance(_get_parser(".upper"), Upper)


# ===========================================================================
# Optional-format parsers
# ===========================================================================

def _pdf_with_text(text: str) -> bytes:
    """A one-page PDF with a real text stream and correct xref offsets."""
    stream = f"BT /F1 18 Tf 20 100 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 144]/Contents 4 0 R"
        b"/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length " + str(len(stream)).encode() + b">>stream\n" + stream + b"\nendstream",
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<</Size {len(objects) + 1}/Root 1 0 R>>\n"
        f"startxref\n{xref_at}\n%%EOF\n"
    ).encode()
    return bytes(out)


@pytest.mark.skipif(not _has("pypdf"), reason="pip install pypdf (dev extra)")
def test_pdf_text_is_extracted(tmp_path: Path) -> None:
    from morainet.memory.document_parser import PDFParser

    path = tmp_path / "doc.pdf"
    path.write_bytes(_pdf_with_text("Hello Morainet PDF"))
    assert PDFParser().parse(path) == "Hello Morainet PDF"


def test_pdf_without_pypdf_names_the_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from morainet.memory.document_parser import PDFParser

    monkeypatch.setitem(sys.modules, "pypdf", None)
    with pytest.raises(ImportError, match="morainet-ai\\[pdf\\]"):
        PDFParser().parse(tmp_path / "doc.pdf")


@pytest.mark.skipif(not _has("docx"), reason="pip install python-docx (dev extra)")
def test_docx_paragraphs_are_joined(tmp_path: Path) -> None:
    from docx import Document

    from morainet.memory.document_parser import WordParser

    path = tmp_path / "doc.docx"
    document = Document()
    document.add_paragraph("First paragraph.")
    document.add_paragraph("")            # blank paragraphs carry no content
    document.add_paragraph("Second paragraph.")
    document.save(str(path))

    assert WordParser().parse(path) == "First paragraph.\n\nSecond paragraph."


def test_docx_without_python_docx_names_the_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from morainet.memory.document_parser import WordParser

    monkeypatch.setitem(sys.modules, "docx", None)
    with pytest.raises(ImportError, match="morainet-ai\\[docx\\]"):
        WordParser().parse(tmp_path / "doc.docx")


# ===========================================================================
# Loader
# ===========================================================================

def test_document_loader_load_file_md(tmp_path: Path) -> None:
    path = tmp_path / "doc.md"
    path.write_text("# Title\n\nSome content here for testing.\n", encoding="utf-8")
    doc = DocumentLoader(chunk_size=50, chunk_overlap=0).load_file(path)
    assert isinstance(doc, ParsedDocument)
    assert doc.chunks
    assert doc.title == "doc"


def test_load_file_records_metadata(tmp_path: Path) -> None:
    path = tmp_path / "notes.md"
    path.write_text("# Title\n\nbody text", encoding="utf-8")

    doc = DocumentLoader(chunk_size=500, chunk_overlap=50).load_file(path)

    assert doc.source == str(path)
    assert doc.metadata["format"] == ".md"
    assert doc.metadata["chunk_count"] == len(doc.chunks) == 1
    assert doc.chunks[0].total_chunks == 1
    assert doc.full_text == "# Title\n\nbody text"


def test_load_file_accepts_an_uppercase_extension(tmp_path: Path) -> None:
    path = tmp_path / "README.MD"
    path.write_text("# hi", encoding="utf-8")
    assert DocumentLoader().load_file(path).metadata["format"] == ".md"


def test_load_directory_skips_unsupported_files(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("hello", encoding="utf-8")
    (tmp_path / "b.CSV").write_text("x,y\n1,2\n", encoding="utf-8")
    (tmp_path / "c.bin").write_bytes(b"\x00\x01")

    docs = DocumentLoader().load_directory(tmp_path)
    assert sorted(Path(d.source).name for d in docs) == ["a.md", "b.CSV"]


def test_load_directory_honours_a_glob(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("hello", encoding="utf-8")
    (tmp_path / "b.csv").write_text("x\n1\n", encoding="utf-8")

    docs = DocumentLoader().load_directory(tmp_path, glob="*.csv")
    assert [Path(d.source).name for d in docs] == ["b.csv"]


async def test_document_loader_build_knowledge_base(tmp_path: Path) -> None:
    d = tmp_path / "kb"
    d.mkdir()
    (d / "a.md").write_text("Morainet agent runtime framework documentation.\n", encoding="utf-8")
    (d / "b.md").write_text("RAG pipeline retrieval augmented generation notes.\n", encoding="utf-8")
    store = InMemoryVectorStore()
    loader = DocumentLoader(chunk_size=50, chunk_overlap=0, embedder=HashEmbedder())
    count = await loader.build_knowledge_base(d, store=store)
    assert count == 2
    assert await store.count() == 2


async def test_build_knowledge_base_ingests_every_chunk(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("alpha " * 200, encoding="utf-8")
    (tmp_path / "b.md").write_text("beta " * 200, encoding="utf-8")

    store = InMemoryVectorStore()
    loader = DocumentLoader(chunk_size=100, chunk_overlap=20)
    inserted = await loader.build_knowledge_base(tmp_path, store=store)

    docs = loader.load_directory(tmp_path)
    assert inserted == sum(len(d.chunks) for d in docs)
    assert await store.count() == inserted


async def test_build_knowledge_base_accepts_a_single_file(tmp_path: Path) -> None:
    path = tmp_path / "one.md"
    path.write_text("solo", encoding="utf-8")
    assert await DocumentLoader().build_knowledge_base(path) == 1


async def test_build_knowledge_base_creates_defaults(tmp_path: Path) -> None:
    """No store and no embedder: it builds an in-memory store and hashes."""
    path = tmp_path / "one.md"
    path.write_text("content", encoding="utf-8")
    loader = DocumentLoader()
    assert loader.embedder is None
    assert await loader.build_knowledge_base(path) == 1
    assert loader.embedder is not None


def test_full_text_joins_chunks() -> None:
    doc = ParsedDocument(
        source="x",
        chunks=[ParsedChunk(text="a"), ParsedChunk(text="b")],
    )
    assert doc.full_text == "a\nb"


# ===========================================================================
# Overlap policy (the merge step that assembles chunks)
# ===========================================================================

def test_merge_carries_overlap_when_it_fits() -> None:
    chunker = TextChunker(chunk_size=100, chunk_overlap=10)
    chunks = chunker._merge_with_overlap(["a" * 60, "b" * 60], " ")
    assert chunks[0] == "a" * 60
    assert chunks[1].startswith("a" * 10 + " "), "the tail of the previous chunk leads"
    assert len(chunks[1]) <= 100


def test_merge_drops_overlap_when_the_part_fills_the_chunk() -> None:
    """Overlap is a convenience; exceeding chunk_size is not acceptable."""
    chunker = TextChunker(chunk_size=100, chunk_overlap=10)
    chunks = chunker._merge_with_overlap(["a" * 60, "b" * 99], " ")
    assert chunks[1] == "b" * 99, "no room for the overlap, so it is skipped"
    assert max(len(c) for c in chunks) <= 100


def test_parser_name_defaults_to_the_class_name() -> None:
    assert MarkdownParser().name() == "MarkdownParser"
