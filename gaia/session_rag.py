"""Ephemeral in-memory session document store with structure-aware chunking and BM25 retrieval."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import bm25s
from langchain_core.runnables import RunnableConfig


_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_WIKI_HEADING_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$")
_NAVBOX_HEADER_RE = re.compile(r"^---\s*Related\s*\(navbox\)\s*---$", re.IGNORECASE)
_HTML_NAVBOX_OPEN_RE = re.compile(r"<(div|table)\b[^>]*class=[\"'][^\"']*\bnavbox\b[^\"']*[\"'][^>]*>", re.IGNORECASE)
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_MAX_RECEIPT_CHARS = 1500


@dataclass(frozen=True)
class DocChunk:
    """Single indexed chunk belonging to a session document."""

    doc_id: str
    chunk_idx: int
    heading: str
    text: str
    source: str
    title: str = ""


@dataclass
class _StoredDocument:
    """Metadata, chunks, and per-document BM25 index for one ingested document."""

    doc_id: str
    source: str
    title: str
    char_count: int
    headings: list[str]
    chunks: list[DocChunk]
    retriever: bm25s.BM25 | None = field(default=None)


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _TABLE_SEP_RE.match(stripped):
        return True
    return stripped.startswith("|") and stripped.count("|") >= 2


def _extract_heading(line: str) -> tuple[int, str] | None:
    stripped = line.strip()
    if _NAVBOX_HEADER_RE.match(stripped):
        return (2, "Related (navbox)")
    md_match = _MD_HEADING_RE.match(stripped)
    if md_match:
        return (len(md_match.group(1)), md_match.group(2).strip())
    wiki_match = _WIKI_HEADING_RE.match(stripped)
    if wiki_match:
        return (len(wiki_match.group(1)), wiki_match.group(2).strip())
    return None


def _snap_tail_overlap(text: str, overlap: int) -> str:
    """Take up to ``overlap`` trailing chars snapped cleanly to a word boundary."""
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text.strip()
    tail = text[-overlap:]
    space_idx = tail.find(" ")
    if 0 <= space_idx < len(tail) - 1:
        tail = tail[space_idx + 1:]
    return tail.strip()


def _split_long_block(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split an oversized prose or navbox block along sentence or word boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    units = [u.strip() for u in _SENTENCE_SPLIT_RE.split(text) if u.strip()]
    if len(units) <= 1:
        # Fall back to navbox delimiter or word-level splitting.
        if " · " in text:
            units = [u.strip() for u in text.split(" · ") if u.strip()]
        else:
            units = text.split()
        sep = " · " if " · " in text else " "
    else:
        sep = " "

    chunks: list[str] = []
    current = ""

    def _append_unit(piece: str) -> None:
        nonlocal current
        if len(piece) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            # Character-level fallback for single tokens larger than chunk_size
            step = max(1, chunk_size - chunk_overlap)
            start = 0
            while start < len(piece):
                sub = piece[start:start + chunk_size].strip()
                if sub:
                    chunks.append(sub)
                if start + chunk_size >= len(piece):
                    break
                start += step
            return

        candidate = f"{current}{sep}{piece}" if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            prefix = _snap_tail_overlap(current, chunk_overlap)
            if prefix and len(prefix) + len(sep) + len(piece) <= chunk_size:
                current = f"{prefix}{sep}{piece}"
            else:
                current = piece

    for unit in units:
        _append_unit(unit)
    if current:
        chunks.append(current)
    return chunks


def _split_table_block(lines: list[str], chunk_size: int) -> list[str]:
    """Keep small tables intact; split large tables strictly on row boundaries."""
    full_table = "\n".join(lines).strip()
    if not full_table:
        return []
    if len(full_table) <= chunk_size:
        return [full_table]

    # Identify header row(s) so continuation chunks stay self-contained.
    if len(lines) >= 2 and _TABLE_SEP_RE.match(lines[1].strip()):
        header_lines = lines[:2]
        body_lines = lines[2:]
    else:
        header_lines = lines[:1]
        body_lines = lines[1:]

    header_block = "\n".join(header_lines)
    if not body_lines:
        return [full_table]

    chunks: list[str] = []
    current_lines: list[str] = list(header_lines)
    current_len = len(header_block)

    for row in body_lines:
        added_len = 1 + len(row)
        if len(current_lines) > len(header_lines) and current_len + added_len > chunk_size:
            chunks.append("\n".join(current_lines))
            current_lines = list(header_lines) + [row]
            current_len = len(header_block) + added_len
        else:
            current_lines.append(row)
            current_len += added_len

    if len(current_lines) > len(header_lines) or not chunks:
        chunks.append("\n".join(current_lines))
    return chunks


def _chunk_structured_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    default_heading: str = "Document",
) -> tuple[list[tuple[str, str]], list[str]]:
    """Split a document into ``(heading, chunk_text)`` pairs and extract a TOC.

    Preserves Markdown/MediaWiki headings, keeps tables intact on row boundaries,
    and isolates Wikipedia ``.navbox`` sections cleanly.
    """
    lines = text.splitlines()
    heading_stack: list[tuple[int, str]] = []
    headings_toc: list[str] = []
    current_heading = default_heading or "Document"

    # Blocks are tuples of (block_type, heading, content_or_lines)
    # block_type in {"prose", "table", "navbox"}
    blocks: list[tuple[str, str, list[str]]] = []
    para_lines: list[str] = []
    in_navbox = False

    def flush_para() -> None:
        nonlocal para_lines
        if para_lines:
            btype = "navbox" if in_navbox else "prose"
            blocks.append((btype, current_heading, para_lines))
            para_lines = []

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Check HTML navbox block (<div class="navbox"> or <table class="navbox">)
        html_nav_match = _HTML_NAVBOX_OPEN_RE.search(stripped)
        if html_nav_match:
            flush_para()
            tag_name = html_nav_match.group(1).lower()
            close_tag = f"</{tag_name}>"
            nav_lines = [line]
            i += 1
            while i < n and close_tag not in nav_lines[-1].lower():
                nav_lines.append(lines[i])
                i += 1
            nav_heading = "Related (navbox)"
            if not headings_toc or headings_toc[-1] != nav_heading:
                headings_toc.append(nav_heading)
            blocks.append(("navbox", nav_heading, nav_lines))
            continue

        # Check Markdown / MediaWiki / navbox delimiter heading
        heading_info = _extract_heading(line)
        if heading_info is not None:
            flush_para()
            level, title = heading_info
            if title == "Related (navbox)":
                in_navbox = True
                heading_stack = [(level, title)]
                current_heading = title
            else:
                in_navbox = "navbox" in title.lower()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                current_heading = " > ".join(h for _, h in heading_stack)
            if title and (not headings_toc or headings_toc[-1] != title):
                headings_toc.append(title)
            i += 1
            continue

        # Check Markdown pipe table
        if _is_table_line(line) or (
            "|" in stripped
            and i + 1 < n
            and _TABLE_SEP_RE.match(lines[i + 1].strip())
        ):
            flush_para()
            table_lines = [line]
            i += 1
            while i < n and (
                _is_table_line(lines[i])
                or ("|" in lines[i] and lines[i].strip() != "")
            ):
                table_lines.append(lines[i])
                i += 1
            blocks.append(("table", current_heading, table_lines))
            continue

        # Blank line separates paragraphs
        if not stripped:
            flush_para()
            i += 1
            continue

        para_lines.append(line)
        i += 1

    flush_para()

    # Pack blocks into chunks without crossing heading boundaries or splitting tables mid-row.
    result_chunks: list[tuple[str, str]] = []
    acc_heading: str | None = None
    acc_type: str | None = None
    acc_text = ""

    def flush_acc() -> None:
        nonlocal acc_heading, acc_type, acc_text
        if acc_text.strip():
            result_chunks.append((acc_heading or default_heading, acc_text.strip()))
        acc_heading = None
        acc_type = None
        acc_text = ""

    for btype, heading, content_lines in blocks:
        if btype == "table":
            flush_acc()
            for tbl_chunk in _split_table_block(content_lines, chunk_size):
                result_chunks.append((heading, tbl_chunk))
            continue

        para_text = "\n".join(content_lines).strip()
        if not para_text:
            continue

        # Start fresh when crossing heading or block-type boundaries
        if acc_heading != heading or acc_type != btype:
            flush_acc()
            acc_heading = heading
            acc_type = btype

        if len(para_text) > chunk_size:
            flush_acc()
            for piece in _split_long_block(para_text, chunk_size, chunk_overlap):
                result_chunks.append((heading, piece))
            continue

        candidate = f"{acc_text}\n\n{para_text}" if acc_text else para_text
        if len(candidate) <= chunk_size:
            acc_text = candidate
        else:
            prev_text = acc_text
            flush_acc()
            acc_heading = heading
            acc_type = btype
            overlap_prefix = _snap_tail_overlap(prev_text, chunk_overlap)
            if overlap_prefix and len(overlap_prefix) + 2 + len(para_text) <= chunk_size:
                acc_text = f"{overlap_prefix}\n\n{para_text}"
            else:
                acc_text = para_text

    flush_acc()

    # Guarantee at least one chunk for non-empty input
    if not result_chunks and text.strip():
        result_chunks.append((default_heading or "Document", text.strip()[:chunk_size]))

    return result_chunks, headings_toc


def _build_bm25_index(chunks: list[DocChunk]) -> bm25s.BM25 | None:
    """Build a pure in-memory bm25s index over chunk headings and texts."""
    if not chunks:
        return None
    corpus = [f"{c.heading}\n{c.text}" for c in chunks]
    tokens = bm25s.tokenize(corpus, stopwords="en", stemmer=None, show_progress=False)
    if not tokens.vocab:
        return None
    retriever = bm25s.BM25()
    retriever.index(tokens, show_progress=False)
    return retriever


def _fallback_keyword_search(
    query: str,
    chunks: list[DocChunk],
    top_k: int,
) -> list[DocChunk]:
    """Case-insensitive substring / token fallback when BM25 has zero positive hits."""
    q_lower = query.lower().strip()
    if not q_lower:
        return []
    terms = [t for t in re.findall(r"[\w-]+", q_lower) if t]
    scored: list[tuple[int, int, DocChunk]] = []
    for idx, chunk in enumerate(chunks):
        haystack = f"{chunk.heading}\n{chunk.text}".lower()
        score = 0
        if q_lower in haystack:
            score += 10
        for term in terms:
            if term in haystack:
                score += 1
        if score > 0:
            scored.append((score, -idx, chunk))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[:top_k]]


class SessionDocStore:
    """In-memory ephemeral document store scoped to a single agent session.

    Long documents exceeding ``threshold_chars`` are split into structure-aware
    chunks, indexed with pure in-memory BM25, and replaced by a concise Document
    Receipt so the agent can query deep evidence on demand without context overflow.
    """

    def __init__(
        self,
        threshold_chars: int = 4000,
        chunk_size: int = 700,
        chunk_overlap: int = 100,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.threshold_chars = threshold_chars
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self._docs: dict[str, _StoredDocument] = {}
        self._all_chunks: list[DocChunk] = []
        self._global_retriever: bm25s.BM25 | None = None
        self._global_dirty: bool = False
        self._next_doc_num: int = 1

    def ingest(self, text: str, source: str, title: str = "") -> str:
        """Store a long document and return a concise receipt, or pass short text through."""
        content = text or ""
        if len(content) <= self.threshold_chars:
            return content

        doc_id = f"doc_{self._next_doc_num}"
        self._next_doc_num += 1

        default_heading = title.strip() if title.strip() else "Document"
        raw_chunks, headings = _chunk_structured_text(
            content,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            default_heading=default_heading,
        )

        chunks = [
            DocChunk(
                doc_id=doc_id,
                chunk_idx=idx,
                heading=heading,
                text=chunk_text,
                source=source,
                title=title,
            )
            for idx, (heading, chunk_text) in enumerate(raw_chunks)
        ]

        doc_retriever = _build_bm25_index(chunks)
        stored = _StoredDocument(
            doc_id=doc_id,
            source=source,
            title=title,
            char_count=len(content),
            headings=headings,
            chunks=chunks,
            retriever=doc_retriever,
        )
        self._docs[doc_id] = stored
        self._all_chunks.extend(chunks)
        self._global_dirty = True

        return self._format_receipt(stored, content)

    def _format_receipt(self, doc: _StoredDocument, full_text: str) -> str:
        """Build a concise Document Receipt capped at ~1,500 characters."""
        source_display = doc.source if len(doc.source) <= 200 else doc.source[:197] + "..."
        title_display = doc.title if len(doc.title) <= 160 else doc.title[:157] + "..."

        header_lines = [
            "[Document Stored in Session Store]",
            f"doc_id: {doc.doc_id}",
        ]
        if title_display:
            header_lines.append(f"title: {title_display}")
        header_lines.append(f"source: {source_display}")
        header_lines.append(f"size: {doc.char_count:,} chars ({len(doc.chunks)} chunks)")
        header = "\n".join(header_lines)

        footer = (
            f'To inspect relevant sections, call search_session_docs(query="<keywords>", doc_id="{doc.doc_id}").'
        )

        remaining = _MAX_RECEIPT_CHARS - len(header) - len(footer) - 6  # newlines between blocks

        # Section TOC
        toc_block = ""
        if doc.headings and remaining > 80:
            toc_budget = min(450, remaining // 2)
            toc_items: list[str] = []
            used = len("sections: ")
            for idx, heading in enumerate(doc.headings):
                item = heading if len(heading) <= 60 else heading[:57] + "..."
                sep_len = 2 if toc_items else 0
                if used + sep_len + len(item) + 16 > toc_budget:
                    leftover = len(doc.headings) - idx
                    if toc_items:
                        toc_items.append(f"... (+{leftover} more)")
                    break
                toc_items.append(item)
                used += sep_len + len(item)
            if toc_items:
                toc_block = "sections: " + ", ".join(toc_items)
                remaining -= len(toc_block) + 1

        # Opening excerpt
        excerpt_block = ""
        if remaining > 40:
            excerpt_budget = max(0, remaining - len("excerpt:\n") - 4)
            cleaned_prefix = re.sub(r"\n{3,}", "\n\n", full_text[: excerpt_budget + 80]).strip()
            if len(cleaned_prefix) > excerpt_budget:
                snippet = cleaned_prefix[:excerpt_budget].rstrip()
                if " " in snippet[max(0, len(snippet) - 40):]:
                    snippet = snippet.rsplit(" ", 1)[0].rstrip()
                snippet += "..."
            else:
                snippet = cleaned_prefix
            if snippet:
                excerpt_block = f"excerpt:\n{snippet}"

        parts = [header]
        if toc_block:
            parts.append(toc_block)
        if excerpt_block:
            parts.append(excerpt_block)
        parts.append(footer)

        receipt = "\n\n".join(parts)
        if len(receipt) > _MAX_RECEIPT_CHARS:
            # Hard safety cap preserving footer instructions
            keep = max(0, _MAX_RECEIPT_CHARS - len(footer) - 6)
            receipt = receipt[:keep].rstrip() + "\n\n" + footer
        return receipt

    def _ensure_global_index(self) -> bm25s.BM25 | None:
        if self._global_dirty:
            self._global_retriever = _build_bm25_index(self._all_chunks)
            self._global_dirty = False
        return self._global_retriever

    def search(self, query: str, doc_id: str | None = None, top_k: int = 5) -> str:
        """Retrieve top-k matching chunks across all session documents or one ``doc_id``."""
        if not self._docs:
            return "No documents are currently stored in the session document store."

        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return "Please provide a non-empty search query."

        if doc_id is not None:
            doc = self._docs.get(doc_id)
            if doc is None:
                available = ", ".join(self._docs.keys())
                return f"Document '{doc_id}' not found in session store. Available doc_ids: {available}."
            candidates = doc.chunks
            retriever = doc.retriever
            scope_note = f" in {doc_id}"
        else:
            candidates = self._all_chunks
            retriever = self._ensure_global_index()
            scope_note = ""

        if not candidates:
            return f"No searchable content available{scope_note}."

        k = max(1, min(int(top_k), len(candidates)))
        matched_chunks: list[DocChunk] = []

        if retriever is not None:
            query_tokens = bm25s.tokenize(
                [cleaned_query],
                stopwords="en",
                stemmer=None,
                show_progress=False,
            )
            if query_tokens.ids and query_tokens.ids[0]:
                indices, scores = retriever.retrieve(
                    query_tokens,
                    k=k,
                    show_progress=False,
                )
                for chunk_pos, score in zip(indices[0], scores[0]):
                    if float(score) > 0.0:
                        matched_chunks.append(candidates[int(chunk_pos)])

        if not matched_chunks:
            matched_chunks = _fallback_keyword_search(cleaned_query, candidates, k)

        if not matched_chunks:
            return (
                f"No matching passages found for query '{cleaned_query}'{scope_note}. "
                "Try different keywords or synonyms."
            )

        formatted = [
            f"[{chunk.doc_id}#{chunk.chunk_idx} | {chunk.heading}]\n{chunk.text}"
            for chunk in matched_chunks
        ]
        return "\n\n---\n\n".join(formatted)

    def clear(self) -> None:
        """Clear all stored documents and in-memory indices."""
        self._docs.clear()
        self._all_chunks.clear()
        self._global_retriever = None
        self._global_dirty = False
        self._next_doc_num = 1


def maybe_ingest_document(
    text: str,
    source: str,
    config: RunnableConfig | None = None,
    title: str = "",
    fallback_max_chars: int = 16000,
) -> str:
    """Ingest a document into the session store when configured, else truncate cleanly."""
    content = text or ""
    configurable = (config or {}).get("configurable") or {}
    store = configurable.get("session_store")
    if isinstance(store, SessionDocStore):
        return store.ingest(content, source=source, title=title)

    if len(content) <= fallback_max_chars:
        return content

    suffix = f"\n\n[Truncated: showing first {{kept:,}} of {len(content):,} chars from {source}]"
    sample_suffix = suffix.format(kept=fallback_max_chars)
    if fallback_max_chars > len(sample_suffix) + 20:
        budget = fallback_max_chars - len(sample_suffix)
        kept_text = content[:budget].rstrip()
        final_suffix = suffix.format(kept=len(kept_text))
        return kept_text + final_suffix

    kept_text = content[:fallback_max_chars]
    return kept_text + f"\n\n[Truncated: showing first {len(kept_text):,} of {len(content):,} chars]"
