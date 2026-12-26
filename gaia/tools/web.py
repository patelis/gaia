"""Web search, Wikipedia, arXiv, webpage fetch, and YouTube transcript tools."""
import os
import re
from datetime import datetime
from typing import Annotated

import arxiv
import requests
import trafilatura
import wikipedia
from bs4 import BeautifulSoup
from ddgs import DDGS
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolArg, tool
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
)

from gaia.session_rag import maybe_ingest_document
from gaia.utils import extract_youtube_id

_USER_AGENT = (
    "gaia-agent/0.1 (https://huggingface.co/spaces/KPatelis/Agents_Course_Assignment)"
)
wikipedia.set_user_agent(_USER_AGENT)

_WIKI_API_ENDPOINT = "https://en.wikipedia.org/w/api.php"
_NAVBOX_MIN_CHARS = 200
_NAVBOX_MAX_CHARS = 15000
_WEB_SEARCH_MAX_CHARS = 8000
_WIKI_SEARCH_MAX_CHARS = 4000

_tavily_client = None
_tavily_client_key: str | None = None


def _cap_text(text: str, max_chars: int) -> str:
    """Truncate text cleanly to max_chars characters."""
    if max_chars > 0 and len(text) > max_chars:
        omitted = len(text) - max_chars
        return f"{text[:max_chars]}\n... [truncated {omitted} chars]"
    return text


def _get_tavily_client(api_key: str):
    global _tavily_client, _tavily_client_key
    if _tavily_client is None or _tavily_client_key != api_key:
        from tavily import TavilyClient

        _tavily_client = TavilyClient(api_key=api_key)
        _tavily_client_key = api_key
    return _tavily_client


@tool
def duck_web_search(query: str) -> str:
    """Search the web using DuckDuckGo and return formatted text snippets.

    Args:
        query: The search query.
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5) or [])
        if not results:
            return f"No DuckDuckGo results found for query: {query}"

        formatted = []
        for idx, item in enumerate(results, start=1):
            title = str(item.get("title", "Untitled")).strip()
            href = str(item.get("href", "")).strip()
            body = str(item.get("body", "")).strip()
            header = f"{idx}. {title}"
            if href:
                header += f"\nURL: {href}"
            formatted.append(f"{header}\n{body}".strip())

        return _cap_text("\n\n---\n\n".join(formatted), _WEB_SEARCH_MAX_CHARS)
    except Exception as exc:
        return f"[duck_web_search] failed: {type(exc).__name__}: {exc}"


@tool
def tavily_web_search(query: str) -> str:
    """Search the web using Tavily and return up to 5 formatted results.

    Args:
        query: The search query.
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return (
            "[tavily_web_search] TAVILY_API_KEY is not set. "
            "Set TAVILY_API_KEY or use duck_web_search instead."
        )

    try:
        client = _get_tavily_client(api_key)
        response = client.search(query=query, max_results=5)
        results = response.get("results", []) if isinstance(response, dict) else []
        if not results:
            return f"No Tavily results found for query: {query}"

        formatted = []
        for idx, item in enumerate(results, start=1):
            title = item.get("title", "Untitled")
            url = item.get("url", "")
            score = item.get("score")
            content = item.get("content", "").strip()
            header = f"{idx}. {title}"
            if url:
                header += f"\nURL: {url}"
            if score is not None:
                header += f"\nRelevance Score: {score}"
            formatted.append(f"{header}\n{content}".strip())

        return _cap_text("\n\n---\n\n".join(formatted), _WEB_SEARCH_MAX_CHARS)
    except Exception as exc:
        return f"[tavily_web_search] failed: {type(exc).__name__}: {exc}"


@tool
def wiki_search(query: str) -> str:
    """Search Wikipedia for a query and return up to 3 distinct article summaries.

    Args:
        query: The search query.
    """
    try:
        titles = wikipedia.search(query, results=5)
        if not titles:
            return f"No Wikipedia articles found for query: {query}"

        seen_titles: set[str] = set()
        formatted = []
        for raw_title in titles:
            if len(formatted) >= 3:
                break
            try:
                page = wikipedia.page(raw_title, auto_suggest=False)
            except (wikipedia.exceptions.DisambiguationError, wikipedia.exceptions.PageError):
                continue

            if page.title in seen_titles:
                continue
            seen_titles.add(page.title)

            summary = (page.summary or "").strip()
            block = f"Title: {page.title}\nURL: {page.url}"
            if summary:
                block += f"\nSummary: {summary[:1200]}"
            formatted.append(block)

        if not formatted:
            return f"No Wikipedia articles found for query: {query}"

        return _cap_text("\n\n---\n\n".join(formatted), _WIKI_SEARCH_MAX_CHARS)
    except Exception as exc:
        return f"[wiki_search] failed: {type(exc).__name__}: {exc}"


def _extract_navbox_text(html: str) -> str:
    """Extract flattened text from all ``.navbox`` divs on a Wikipedia page."""
    soup = BeautifulSoup(html, "html.parser")
    parts = []
    for navbox in soup.find_all("div", class_="navbox"):
        text = re.sub(r"\s+", " ", navbox.get_text(" ", strip=True))
        if text:
            parts.append(text)
    joined = "\n\n".join(parts).strip()
    if len(joined) < _NAVBOX_MIN_CHARS:
        return ""
    return joined[:_NAVBOX_MAX_CHARS]


def _render_wikipedia_page(page, resolved_from: str | None = None) -> str:
    """Render a wikipedia.WikipediaPage into header + body + navbox text."""
    suffix = f" (resolved from '{resolved_from}')" if resolved_from else ""
    header = f"Wikipedia: {page.title}{suffix}\nURL: {page.url}"

    body = None
    downloaded = trafilatura.fetch_url(page.url)
    if downloaded is not None:
        body = trafilatura.extract(downloaded, include_tables=True, include_links=False)
    if not body:
        body = page.content

    navbox_section = ""
    try:
        navbox_text = _extract_navbox_text(page.html())
        if navbox_text:
            navbox_section = f"\n\n--- Related (navbox) ---\n{navbox_text}"
    except Exception:
        pass

    return f"{header}\n\n{body}{navbox_section}"


def _wikipedia_page_fetch_raw(title: str) -> str:
    """Fetch a Wikipedia page by title and return raw header + body + navbox text."""
    try:
        page = wikipedia.page(title, auto_suggest=False)
        return _render_wikipedia_page(page)
    except wikipedia.exceptions.DisambiguationError as exc:
        return (
            f"[wikipedia_page_fetch] '{title}' is a disambiguation page. "
            f"Options: {exc.options[:10]}"
        )
    except wikipedia.exceptions.PageError:
        try:
            hits = wikipedia.search(title, results=1)
        except Exception as exc:
            return (
                f"[wikipedia_page_fetch] page not found: '{title}'; "
                f"search fallback failed: {exc}"
            )
        if not hits:
            return f"[wikipedia_page_fetch] page not found: '{title}' and no search hits."
        resolved = hits[0]
        if resolved == title:
            return (
                f"[wikipedia_page_fetch] page not found: '{title}'. "
                "Try wiki_search to find the correct title."
            )
        try:
            page = wikipedia.page(resolved, auto_suggest=False)
        except Exception as exc:
            return f"[wikipedia_page_fetch] resolved title '{resolved}' but fetch failed: {exc}"
        return _render_wikipedia_page(page, resolved_from=title)
    except Exception as exc:
        return f"[wikipedia_page_fetch] failed: {exc}"


@tool
def wikipedia_page_fetch(
    title: str,
    config: Annotated[RunnableConfig, InjectedToolArg] = None,
) -> str:
    """Fetch a Wikipedia page by title including body text, tables, and navbox links.

    Args:
        title: Exact Wikipedia page title (optionally with a namespace prefix).

    Returns:
        Formatted Wikipedia content or a Document Receipt if indexed into session
        storage for targeted search.
    """
    raw = _wikipedia_page_fetch_raw(title)
    if raw.startswith("[wikipedia_page_fetch]"):
        return raw
    return maybe_ingest_document(
        raw,
        source=f"wikipedia:{title}",
        config=config,
        title=title,
    )


def _resolve_revision_at(
    title: str, iso_timestamp: str
) -> tuple[int | None, str | None, str | None]:
    """Look up the Wikipedia revision ID active for ``title`` at ``iso_timestamp``."""
    params = {
        "action": "query",
        "format": "json",
        "prop": "revisions",
        "titles": title,
        "rvprop": "ids|timestamp",
        "rvlimit": 1,
        "rvdir": "older",
        "rvstart": iso_timestamp,
    }
    try:
        resp = requests.get(
            _WIKI_API_ENDPOINT,
            params=params,
            headers={"User-Agent": _USER_AGENT},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        return None, None, f"API request failed: {type(exc).__name__}: {exc}"

    pages = data.get("query", {}).get("pages", {})
    if not pages:
        return None, None, "API returned no pages"
    page = next(iter(pages.values()))
    if "missing" in page:
        return None, None, f"page not found: '{title}'"
    revisions = page.get("revisions") or []
    if not revisions:
        return None, None, f"no revisions for '{title}' on or before {iso_timestamp}"
    return revisions[0]["revid"], page.get("title", title), None


def _wikipedia_page_as_of_raw(title: str, date: str) -> str:
    """Fetch a Wikipedia page as it existed at 23:59:59 UTC on ``date`` (YYYY-MM-DD)."""
    try:
        dt = datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        return f"[wikipedia_page_as_of] invalid date '{date}'; expected YYYY-MM-DD."
    iso_ts = dt.strftime("%Y-%m-%dT23:59:59Z")

    revid, resolved_title, err = _resolve_revision_at(title, iso_ts)
    if err and err.startswith("page not found"):
        try:
            hits = wikipedia.search(title, results=1)
        except Exception as exc:
            return f"[wikipedia_page_as_of] page not found and search failed: {exc}"
        if not hits or hits[0] == title:
            return f"[wikipedia_page_as_of] page not found: '{title}'"
        revid, resolved_title, err = _resolve_revision_at(hits[0], iso_ts)
    if err:
        return f"[wikipedia_page_as_of] {err}"

    url = f"https://en.wikipedia.org/w/index.php?oldid={revid}"
    try:
        resp = requests.get(url, headers={"User-Agent": _USER_AGENT}, timeout=30)
        resp.raise_for_status()
        html = resp.text
    except Exception as exc:
        return (
            f"[wikipedia_page_as_of] could not fetch revision URL {url}: "
            f"{type(exc).__name__}: {exc}"
        )

    body = trafilatura.extract(html, include_tables=True, include_links=False)
    if not body:
        return f"[wikipedia_page_as_of] no body extracted from {url}"

    navbox_section = ""
    try:
        navbox_text = _extract_navbox_text(html)
        if navbox_text:
            navbox_section = f"\n\n--- Related (navbox) ---\n{navbox_text}"
    except Exception:
        pass

    header = f"Wikipedia: {resolved_title} (as of {date}, revid {revid})\nURL: {url}"
    return f"{header}\n\n{body}{navbox_section}"


@tool
def wikipedia_page_as_of(
    title: str,
    date: str,
    config: Annotated[RunnableConfig, InjectedToolArg] = None,
) -> str:
    """Fetch a Wikipedia page as it existed at end of day UTC on a specific date.

    Args:
        title: Wikipedia page title.
        date: Target date in ISO ``YYYY-MM-DD`` format.

    Returns:
        Historical Wikipedia snapshot or a Document Receipt if indexed into
        session storage for targeted search.
    """
    raw = _wikipedia_page_as_of_raw(title, date)
    if raw.startswith("[wikipedia_page_as_of]"):
        return raw
    return maybe_ingest_document(
        raw,
        source=f"wikipedia:{title}@{date}",
        config=config,
        title=f"{title} ({date})",
    )


@tool
def arxiv_search(
    query: str,
    config: Annotated[RunnableConfig, InjectedToolArg] = None,
) -> str:
    """Search arXiv for papers matching a query and return up to 3 results.

    Args:
        query: The arXiv search query.
    """
    try:
        client = arxiv.Client()
        search = arxiv.Search(query=query, max_results=3)
        results = list(client.results(search))
        if not results:
            return f"No arXiv papers found for query: {query}"

        formatted = []
        for paper in results:
            title = (paper.title or "").strip()
            authors = ", ".join(getattr(a, "name", str(a)) for a in (paper.authors or []))
            published = (
                paper.published.strftime("%Y-%m-%d")
                if getattr(paper, "published", None) is not None
                else ""
            )
            summary = (paper.summary or "").strip()
            pdf_url = getattr(paper, "pdf_url", "") or getattr(paper, "entry_id", "")

            header_lines = [f"Title: {title}"]
            if authors:
                header_lines.append(f"Authors: {authors}")
            if published:
                header_lines.append(f"Published: {published}")
            if pdf_url:
                header_lines.append(f"URL: {pdf_url}")
            if summary:
                header_lines.append(f"Summary:\n{summary}")
            formatted.append("\n".join(header_lines))

        combined = "\n\n---\n\n".join(formatted)
        return maybe_ingest_document(
            combined,
            source=f"arxiv:{query}",
            config=config,
            title=f"arXiv: {query}",
        )
    except Exception as exc:
        return f"[arxiv_search] failed: {type(exc).__name__}: {exc}"


@tool
def fetch_webpage(
    url: str,
    config: Annotated[RunnableConfig, InjectedToolArg] = None,
) -> str:
    """Fetch and extract the main text and tables from a webpage URL.

    Args:
        url: Full URL of the webpage to fetch.

    Returns:
        Extracted webpage content or a Document Receipt if indexed into session
        storage for targeted search.
    """
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded is None:
            return f"[fetch_webpage] could not fetch {url}"
        text = trafilatura.extract(downloaded, include_tables=True, include_links=False)
        if text is None:
            return f"[fetch_webpage] could not extract content from {url}"
        content = f"Page content from {url}:\n\n{text}"
        return maybe_ingest_document(
            content,
            source=url,
            config=config,
            title=url,
        )
    except Exception as exc:
        return f"[fetch_webpage] failed: {exc}"


@tool
def youtube_transcript(
    url: str,
    config: Annotated[RunnableConfig, InjectedToolArg] = None,
) -> str:
    """Fetch the captions/transcript of a YouTube video as plain text.

    Args:
        url: Full YouTube URL (watch, youtu.be, embed, shorts) or 11-char video ID.

    Returns:
        Transcript text or a Document Receipt if indexed into session storage.
    """
    video_id = extract_youtube_id(url)
    if not video_id:
        return f"[youtube_transcript] could not parse video ID from: {url}"

    try:
        ytt_api = YouTubeTranscriptApi()
        try:
            fetched = ytt_api.fetch(video_id, languages=["en"])
        except NoTranscriptFound:
            transcript_list = ytt_api.list(video_id)
            transcript = next(iter(transcript_list))
            fetched = transcript.fetch()

        text = " ".join(snippet.text for snippet in fetched)
        content = f"YouTube transcript for {url}:\n\n{text}"
        return maybe_ingest_document(
            content,
            source=url,
            config=config,
            title=f"YouTube {video_id}",
        )
    except TranscriptsDisabled:
        return f"[youtube_transcript] transcripts are disabled for {url}"
    except VideoUnavailable:
        return f"[youtube_transcript] video unavailable: {url}"
    except NoTranscriptFound:
        return f"[youtube_transcript] no transcript found for {url}"
    except Exception as exc:
        return f"[youtube_transcript] failed: {exc}"
