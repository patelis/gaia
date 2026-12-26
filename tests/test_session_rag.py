"""Unit tests for gaia.session_rag and gaia.tools.rag."""
import pytest

from gaia.session_rag import SessionDocStore, maybe_ingest_document
from gaia.tools.rag import search_session_docs


def _pad(prefix: str, target_len: int) -> str:
    """Pad prose with neutral filler paragraphs to exceed a character threshold."""
    filler = (
        "General background context covering historical records, archival notes, "
        "and geographic descriptions across multiple regions and decades. "
    )
    parts = [prefix]
    while sum(len(p) for p in parts) < target_len:
        parts.append(filler)
    return "\n\n".join(parts)


class TestSessionDocStoreThresholdAndReceipt:
    def test_short_document_passes_through_unchanged(self):
        store = SessionDocStore(threshold_chars=4000)
        short_text = "Short note about Ada Lovelace." * 10
        assert len(short_text) <= 4000

        out = store.ingest(short_text, source="https://example.com/ada", title="Ada")
        assert out == short_text
        # Nothing should have been stored in the index
        assert "No documents" in store.search("Ada")

    def test_exact_threshold_passes_through_unchanged(self):
        store = SessionDocStore(threshold_chars=100)
        exact_text = "a" * 100
        assert store.ingest(exact_text, source="mem://exact") == exact_text

    def test_long_document_returns_concise_receipt(self):
        store = SessionDocStore(threshold_chars=4000, chunk_size=700, chunk_overlap=100)
        doc = (
            "# Solar System Overview\n\n"
            "The Solar System formed 4.6 billion years ago.\n\n"
            "## Inner Planets\n\n"
            + _pad("Mercury, Venus, Earth, and Mars are terrestrial planets.", 2200)
            + "\n\n## Outer Giants\n\n"
            + _pad("Jupiter, Saturn, Uranus, and Neptune dominate the outer system.", 2200)
        )
        assert len(doc) > 4000

        receipt = store.ingest(doc, source="https://example.com/solar", title="Solar System")
        assert len(receipt) <= 1500
        assert "doc_1" in receipt
        assert "Solar System" in receipt
        assert "https://example.com/solar" in receipt
        assert f"{len(doc):,} chars" in receipt
        assert "chunks" in receipt
        assert "Inner Planets" in receipt
        assert "Outer Giants" in receipt
        assert "search_session_docs" in receipt


class TestStructureAwareChunking:
    def test_markdown_headings_preserved_in_search_headers(self):
        store = SessionDocStore(threshold_chars=200, chunk_size=500, chunk_overlap=80)
        doc = (
            "# Alpine Expeditions\n\n"
            "Introductory overview of mountaineering history.\n\n"
            "## 1953 Ascent\n\n"
            "### Summit Team\n\n"
            "Edmund Hillary and Tenzing Norgay reached the Everest summit on May 29, 1953.\n\n"
            "## Equipment Evolution\n\n"
            + _pad("Modern crampons and lightweight ropes transformed alpine climbs.", 500)
        )
        store.ingest(doc, source="wiki://alpine", title="Alpine Expeditions")

        result = store.search("Tenzing Norgay Everest summit", doc_id="doc_1", top_k=3)
        assert "[doc_1#" in result
        assert "Alpine Expeditions > 1953 Ascent > Summit Team" in result
        assert "May 29, 1953" in result

    def test_small_markdown_table_not_split_mid_row(self):
        store = SessionDocStore(threshold_chars=200, chunk_size=500, chunk_overlap=50)
        table = "\n".join([
            "| Year | Host City | Gold Leader |",
            "| --- | --- | --- |",
            "| 1924 | Paris | United States |",
            "| 1928 | Amsterdam | United States |",
            "| 1932 | Los Angeles | United States |",
            "| 1936 | Berlin | Germany |",
        ])
        doc = (
            "# Olympic Summary\n\n"
            + _pad("Opening narrative before the medal table.", 350)
            + "\n\n## Medal Table\n\n"
            + table
            + "\n\n## Closing Notes\n\n"
            + _pad("Concluding commentary after the table.", 350)
        )
        store.ingest(doc, source="wiki://olympics", title="Olympics")

        # Locate the table chunk directly in the stored document
        stored_chunks = store._docs["doc_1"].chunks
        table_chunks = [c for c in stored_chunks if "| 1928 | Amsterdam | United States |" in c.text]
        assert len(table_chunks) == 1
        # Entire small table stayed intact in a single chunk
        assert table_chunks[0].text.strip() == table.strip()
        assert "Medal Table" in table_chunks[0].heading

    def test_large_markdown_table_splits_on_row_boundaries_with_headers(self):
        store = SessionDocStore(threshold_chars=100, chunk_size=260, chunk_overlap=40)
        header = [
            "| Code | Facility Name | City |",
            "| --- | --- | --- |",
        ]
        rows = [f"| FAC-{i:03d} | Observatory Station Number {i:03d} | Sector {i:03d} |" for i in range(1, 20)]
        doc = "# Facilities\n\n" + "\n".join(header + rows)
        store.ingest(doc, source="local://facilities", title="Facilities")

        chunks = store._docs["doc_1"].chunks
        assert len(chunks) > 1
        for chunk in chunks:
            lines = chunk.text.splitlines()
            # Every table chunk starts with the header + separator
            assert lines[0] == header[0]
            assert lines[1] == header[1]
            # Every row is complete (starts and ends with '|')
            for line in lines:
                assert line.startswith("|") and line.endswith("|")

        res = store.search("FAC-017 Observatory", doc_id="doc_1", top_k=2)
        assert "FAC-017" in res

    def test_navbox_blocks_preserved_and_searchable(self):
        store = SessionDocStore(threshold_chars=200, chunk_size=500, chunk_overlap=50)
        doc = (
            "# Nippon-Ham Fighters\n\n"
            + _pad("Main article text describing the franchise history in Sapporo.", 500)
            + "\n\n--- Related (navbox) ---\n"
            "Pacific League teams · Hokkaido Nippon-Ham Fighters · Orix Buffaloes · "
            "Fukuoka SoftBank Hawks · Chiba Lotte Marines · Tohoku Rakuten Golden Eagles\n\n"
            "Award winners · Shohei Ohtani · Yu Darvish · Taisho Tamai"
        )
        receipt = store.ingest(doc, source="wiki://fighters", title="Fighters")
        assert "Related (navbox)" in receipt

        res = store.search("Taisho Tamai Yu Darvish", doc_id="doc_1", top_k=3)
        assert "Related (navbox)" in res
        assert "Taisho Tamai" in res

    def test_html_navbox_block_isolated(self):
        store = SessionDocStore(threshold_chars=100, chunk_size=400, chunk_overlap=50)
        doc = (
            "# Chemistry\n\n"
            + _pad("Introductory chemistry text covering elements and bonding.", 300)
            + '\n\n<div class="navbox">\nNoble gases: Helium, Neon, Argon, Krypton, Xenon, Radon, Oganesson\n</div>\n'
        )
        store.ingest(doc, source="wiki://chem", title="Chemistry")
        res = store.search("Oganesson Krypton", doc_id="doc_1")
        assert "Related (navbox)" in res
        assert "Oganesson" in res


class TestDeepEvidenceAndFiltering:
    def test_deep_evidence_retrieval_beyond_16k_chars(self):
        store = SessionDocStore(threshold_chars=4000, chunk_size=700, chunk_overlap=100)
        prefix = _pad("# Long Historical Report\n\n## Early Chapters\n\nGeneral narrative.", 18500)
        deep_section = (
            "\n\n## Appendix Z: Rare Isotope Measurement\n\n"
            "On October 14, 1997, Dr. Helga Lindqvist recorded the exact calibration "
            "constant of 48291.75 millitesla at the Tromso Observatory.\n\n"
        )
        suffix = _pad("## Concluding Remarks\n\nAdditional archival summary.", 3000)
        full_doc = prefix + deep_section + suffix
        assert len(full_doc) > 20000
        assert full_doc.index("48291.75") > 16000

        receipt = store.ingest(full_doc, source="report.pdf", title="Long Report")
        assert len(receipt) <= 1500
        assert "48291.75" not in receipt  # deep fact is beyond excerpt

        hits = store.search("Helga Lindqvist millitesla Tromso", doc_id="doc_1", top_k=3)
        assert "48291.75" in hits
        assert "Appendix Z: Rare Isotope Measurement" in hits

    def test_doc_id_filtering_and_cross_doc_search(self):
        store = SessionDocStore(threshold_chars=100, chunk_size=400, chunk_overlap=50)
        doc1 = _pad("# Botanical Catalog\n\nRare orchid species Dendrobium nobile thrives in cool climates.", 300)
        doc2 = _pad("# Marine Catalog\n\nRare coral species Acropora millepora thrives in warm reefs.", 300)

        r1 = store.ingest(doc1, source="doc1.txt", title="Botany")
        r2 = store.ingest(doc2, source="doc2.txt", title="Marine")
        assert "doc_1" in r1
        assert "doc_2" in r2

        # Scoped to doc_1 only
        only_d1 = store.search("thrives", doc_id="doc_1", top_k=5)
        assert "[doc_1#" in only_d1
        assert "[doc_2#" not in only_d1

        # Scoped to doc_2 only
        only_d2 = store.search("Acropora millepora", doc_id="doc_2", top_k=5)
        assert "[doc_2#" in only_d2
        assert "Acropora millepora" in only_d2

        # Cross-document search (doc_id=None)
        both = store.search("Rare species thrives", doc_id=None, top_k=5)
        assert "[doc_1#" in both
        assert "[doc_2#" in both

        # Unknown doc_id handled gracefully
        missing = store.search("orchid", doc_id="doc_99")
        assert "not found" in missing
        assert "doc_1" in missing and "doc_2" in missing

    def test_empty_store_and_zero_match_queries(self):
        store = SessionDocStore(threshold_chars=100, chunk_size=400, chunk_overlap=50)
        assert "No documents" in store.search("anything")

        store.ingest(_pad("# Weather\n\nRainfall measurements in Lisbon.", 250), source="w.txt")
        assert "non-empty" in store.search("   ")
        no_match = store.search("zxqjv_unmatched_token_999")
        assert "No matching passages" in no_match

    def test_punctuation_only_document_does_not_crash(self):
        store = SessionDocStore(threshold_chars=10, chunk_size=100, chunk_overlap=10)
        receipt = store.ingest("!!! ??? --- ..." * 5, source="punct.txt")
        assert "doc_1" in receipt
        out = store.search("nonexistent")
        assert "No matching passages" in out

    def test_invalid_init_params(self):
        with pytest.raises(ValueError):
            SessionDocStore(chunk_size=0)
        with pytest.raises(ValueError):
            SessionDocStore(chunk_size=100, chunk_overlap=100)
        with pytest.raises(ValueError):
            SessionDocStore(chunk_size=100, chunk_overlap=-1)


class TestIsolationAndClear:
    def test_clear_removes_all_docs_and_resets_ids(self):
        store = SessionDocStore(threshold_chars=100, chunk_size=400, chunk_overlap=50)
        store.ingest(_pad("# Secret\n\nProject Zephyr launch date is March 3.", 250), source="a.txt")
        assert "Project Zephyr" in store.search("Zephyr")

        store.clear()
        assert "No documents" in store.search("Zephyr")

        # Next ingest starts cleanly at doc_1
        receipt = store.ingest(_pad("# Fresh\n\nProject Orion details.", 250), source="b.txt")
        assert "doc_1" in receipt
        assert "Project Zephyr" not in store.search("Zephyr")
        assert "Project Orion" in store.search("Orion")

    def test_separate_instances_are_isolated(self):
        store_a = SessionDocStore(threshold_chars=100)
        store_b = SessionDocStore(threshold_chars=100)

        store_a.ingest(_pad("# Task A\n\nUnique token AlphaNine.", 250), source="a.txt")
        store_b.ingest(_pad("# Task B\n\nUnique token BetaSeven.", 250), source="b.txt")

        assert "AlphaNine" in store_a.search("AlphaNine")
        assert "No matching passages" in store_a.search("BetaSeven")
        assert "BetaSeven" in store_b.search("BetaSeven")
        assert "No matching passages" in store_b.search("AlphaNine")


class TestSearchSessionDocsToolAndMaybeIngest:
    def test_search_session_docs_via_runnable_config(self):
        store = SessionDocStore(threshold_chars=200, chunk_size=500, chunk_overlap=50)
        doc = _pad("# Archive\n\n## Discovery\n\nThe Rosetta Stone was found in 1799 near Rashid.", 400)
        store.ingest(doc, source="wiki://rosetta", title="Rosetta Stone")

        config = {"configurable": {"session_store": store}}
        result = search_session_docs.invoke(
            {"query": "Rosetta Stone Rashid 1799", "doc_id": "doc_1", "top_k": 3},
            config=config,
        )
        assert "[doc_1#" in result
        assert "1799" in result

    def test_search_session_docs_hides_config_from_tool_schema(self):
        schema = search_session_docs.tool_call_schema.model_json_schema()
        assert "config" not in schema["properties"]
        assert "query" in schema["properties"]
        assert "doc_id" in schema["properties"]
        assert "top_k" in schema["properties"]

    def test_search_session_docs_handles_missing_or_empty_store(self):
        no_store = search_session_docs.invoke({"query": "test"})
        assert "not available" in no_store.lower()

        empty_store = SessionDocStore()
        empty_res = search_session_docs.invoke(
            {"query": "test"},
            config={"configurable": {"session_store": empty_store}},
        )
        assert "No documents" in empty_res

    def test_maybe_ingest_document_uses_store_when_present(self):
        store = SessionDocStore(threshold_chars=200)
        long_doc = _pad("# Physics\n\nPlanck constant h equals 6.626e-34 J s.", 450)
        config = {"configurable": {"session_store": store}}

        out = maybe_ingest_document(long_doc, source="physics.txt", config=config, title="Physics")
        assert "doc_1" in out
        assert "search_session_docs" in out
        assert "6.626e-34" in store.search("Planck constant")

    def test_maybe_ingest_document_fallback_truncation_without_store(self):
        long_doc = "x" * 2000
        # Under fallback cap -> unchanged
        assert maybe_ingest_document("short", source="s.txt", config=None, fallback_max_chars=500) == "short"

        # Over fallback cap -> cleanly truncated with [Truncated ...] suffix
        truncated = maybe_ingest_document(long_doc, source="s.txt", config=None, fallback_max_chars=500)
        assert "[Truncated:" in truncated
        assert len(truncated) <= 500
        assert truncated.startswith("xxxx")

        # Explicit empty configurable dict also falls back cleanly
        truncated2 = maybe_ingest_document(
            long_doc,
            source="s.txt",
            config={"configurable": {}},
            fallback_max_chars=300,
        )
        assert "[Truncated:" in truncated2
        assert len(truncated2) <= 300
