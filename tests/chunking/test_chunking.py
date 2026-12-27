"""Chunking behaviour on tiny in-memory documents, the synthetic Acme agreement and (if present)
the real corpus. Real text is never asserted on, only counts and ids."""

import re
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from rag.chunking import ChunkConfig, DocMeta, find_anomalies
from rag.chunking.anomalies import errors
from rag.chunking.boilerplate import find_boilerplate
from rag.chunking.build import chunk_document
from rag.chunking.cache import BUILT, CACHED, chunk_cached, load_chunks
from rag.parsing import ParsedDocument, parse_markdown
from rag.parsing.models import Block
from tests.chunking.builders import (
    chunk,
    clause,
    heading,
    make_doc,
    para,
    paragraph_of,
    sentences,
)
from tests.parsing.corpus_paths import corpus_present
from tests.parsing.factories import SHARED_PARAGRAPH

ACME = (
    Path(__file__).resolve().parents[2]
    / "data/corpus/synthetic/agreement__acme-seller-agreement__2026-01-15.md"
)


def _scope_doc() -> ParsedDocument:
    return make_doc([heading("1. Scope", ref="1"), para(sentences(3))])


def test_ids_are_deterministic_and_the_cache_is_byte_identical(tmp_config: ChunkConfig) -> None:
    doc = _scope_doc()
    meta = DocMeta.from_parsed(doc)
    first, status = chunk_cached(doc, meta, tmp_config)
    assert status == BUILT
    assert all(re.fullmatch(r"doc-a:\d{4}:[0-9a-f]{8}", c.chunk_id) for c in first.chunks)
    assert [c.chunk_id for c in first.chunks] == [c.chunk_id for c in chunk(doc).chunks]

    def snapshot() -> dict[str, bytes]:
        return {f.name: f.read_bytes() for f in tmp_config.chunks_dir.iterdir()}

    before = snapshot()
    assert sorted(n.split(".", 1)[1][9:] for n in before) == ["jsonl", "parents.json"]
    shutil.rmtree(tmp_config.chunks_dir)
    assert chunk_cached(doc, meta, tmp_config)[1] == BUILT
    assert snapshot() == before  # same input -> byte-identical files
    again, status = chunk_cached(doc, meta, tmp_config)
    assert (status, again.chunks) == (CACHED, first.chunks)
    assert load_chunks("doc-a", tmp_config).chunks == first.chunks


def test_cache_is_invalidated_by_config_parse_and_boilerplate_changes(
    tmp_config: ChunkConfig,
) -> None:
    doc = _scope_doc()
    meta = DocMeta.from_parsed(doc)
    small = replace(tmp_config, max_tokens=200)
    assert chunk_cached(doc, meta, tmp_config)[1] == BUILT
    assert chunk_cached(doc, meta, small)[1] == BUILT
    assert chunk_cached(doc, meta, small, {1: "dup-x"})[1] == BUILT
    edited = make_doc([*doc.blocks, para("One more paragraph about fees.")])
    assert chunk_cached(edited, meta, small, {1: "dup-x"})[1] == BUILT
    assert len(list(tmp_config.chunks_dir.glob("*.jsonl"))) == 1  # older parse output is pruned


def test_a_long_clause_is_split_and_keeps_its_section_path_and_clause_ref() -> None:
    doc = make_doc([heading("3. Duties", ref="3"), clause(sentences(12), "3(b)", "3. Duties")])
    result = chunk(doc, ChunkConfig(max_tokens=100, overlap_tokens=30))
    assert len(result.chunks) > 2
    for number, piece in enumerate(result.chunks, start=1):
        shape = (piece.section_path, piece.clause_ref, piece.kind)
        assert shape == (["3. Duties"], "3(b)", "clause")
        assert (piece.part, piece.parts) == (number, len(result.chunks))
        assert piece.token_count <= 100
    for before, after in zip(result.chunks, result.chunks[1:], strict=False):
        last_sentence = "Rule number" + before.text.rsplit("Rule number", 1)[1]
        assert after.text.startswith(last_sentence)  # overlap = last sentence of the previous
    assert len({c.parent_id for c in result.chunks}) == 1


def test_a_faq_question_and_answer_stay_in_one_chunk() -> None:
    path = "Frequently asked questions"
    question = Block("faq_question", "Can I appeal a termination?", [path], 1, 1, {"faq_id": 1})
    answer = Block("faq_answer", "No, termination is final.", [path], 1, 1, {"faq_id": 1})
    result = chunk(make_doc([heading(path), question, answer]))
    (only,) = result.chunks
    assert only.kind == "faq"
    assert only.text == "Q: Can I appeal a termination?\nA: No, termination is final."


def test_table_rows_carry_their_headers_and_a_headerless_row_is_flagged() -> None:
    meta = {
        "mode": "columns",
        "table_title": "Policy basics",
        "header": ["Prohibited", "Allowed"],
        "column": "Allowed",
        "item": "cleaning kits",
    }
    path = ["Policy basics", "Allowed"]
    good = Block("table_row", "[Table: x | Column: Allowed] y", path, 1, 1, meta)
    bad = Block("table_row", "[Table: Fees | Row: a] b", ["Fees"], 1, 1, {"mode": "rows"})
    doc = make_doc([heading("Policy basics"), good, heading("Fees"), bad])
    result = chunk(doc)
    ok, flagged = result.chunks
    assert ok.text == "[Category | Policy basics] [Status | Allowed] cleaning kits"
    assert (ok.kind, ok.section_path, ok.flags) == ("table_row", ["Policy basics"], [])
    assert flagged.flags == ["table_row_no_headers"]
    codes = {(a.code, a.level) for a in find_anomalies({doc.doc_id: result})}
    assert codes == {("table-row-no-headers", "error")}


def test_tiny_paragraphs_merge_and_headings_never_become_chunks() -> None:
    tiny = [para(f"Note {n} is short.", path="A") for n in ("one", "two", "three")]
    doc = make_doc(
        [heading("A"), *tiny, heading("B"), heading("C"), para(paragraph_of(60), path="C")]
    )
    result = chunk(doc)
    merged, big = result.chunks
    assert merged.text == "Note one is short.\nNote two is short.\nNote three is short."
    assert big.section_path == ["C"]
    assert sorted(p.section_path for p in result.parents.values()) == [["A"], ["C"]]  # no 'B'


def test_a_paragraph_found_in_three_documents_is_flagged_as_boilerplate() -> None:
    docs = [
        make_doc([para(f"Unique intro {n}."), para(SHARED_PARAGRAPH)], doc_id=f"doc-{n}")
        for n in "abc"
    ]
    flagged = find_boilerplate(docs)
    assert find_boilerplate(docs[:2]) == {}  # two documents are not enough
    assert len({g for blocks in flagged.values() for g in blocks.values()}) == 1
    for doc in docs:
        intro, shared = chunk(doc, boilerplate=flagged[doc.doc_id]).chunks
        assert (intro.boilerplate, intro.weight, intro.dedup_group) == (False, 1.0, None)
        assert (shared.boilerplate, shared.weight) == (True, 0.5)
        assert shared.dedup_group == flagged[doc.doc_id][1]


def test_near_identical_paragraphs_are_not_boilerplate() -> None:
    template = [f"term{i}" for i in range(120)]
    docs = []
    for n in "abc":
        words = [*template[:60], f"category{n}", *template[61:]]  # one word differs per doc
        docs.append(make_doc([para(" ".join(words))], doc_id=f"doc-{n}"))
    assert find_boilerplate(docs) == {}


@pytest.mark.skipif(not ACME.is_file(), reason="synthetic Acme agreement not present")
def test_the_acme_agreement_chunks_without_error_anomalies() -> None:
    parsed = parse_markdown(ACME)
    result = chunk(parsed)
    assert {"1(a)", "5(d)", "6(c)", "11(b)", "13(a)"} <= {c.clause_ref for c in result.chunks}
    freeze = next(c for c in result.chunks if c.clause_ref == "6(c)")
    assert "Payment Freeze" in freeze.text and "(ii)" in freeze.text  # sub-clauses stay attached
    assert all(c.section_path for c in result.chunks)
    assert errors(find_anomalies({parsed.doc_id: result})) == []


@pytest.mark.skipif(not corpus_present, reason="real corpus not present (data/corpus/real)")
def test_real_corpus_chunks_with_zero_error_anomalies(corpus: dict[str, ParsedDocument]) -> None:
    config = ChunkConfig()
    flagged = find_boilerplate(list(corpus.values()), config.boilerplate_min_docs)
    chunked = {
        doc_id: chunk_document(doc, DocMeta.from_parsed(doc), config, flagged.get(doc_id))
        for doc_id, doc in corpus.items()
    }
    assert chunked and all(d.chunks for d in chunked.values())
    assert [(a.doc_id, a.code) for a in errors(find_anomalies(chunked, config))] == []
