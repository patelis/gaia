"""Tests for web search, Wikipedia, arXiv, webpage fetch, and YouTube tools."""
import sys
import types
from datetime import datetime
from unittest.mock import MagicMock

import gaia.tools.web as web_mod
from gaia.session_rag import SessionDocStore


def test_retry_file_download_is_removed():
    assert not hasattr(web_mod, "retry_file_download")


class TestSearchToolsReturnStrings:
    def test_duck_web_search_returns_capped_str(self, monkeypatch):
        class FakeDDGS:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def text(self, query, max_results=5):
                return [
                    {
                        "title": "Python 3.13",
                        "href": "https://example.com/py313",
                        "body": "result " * 2000,
                    }
                ]

        monkeypatch.setattr(web_mod, "DDGS", FakeDDGS)

        out = web_mod.duck_web_search.invoke({"query": "python 3.13"})
        assert isinstance(out, str)
        assert "Python 3.13" in out
        assert "truncated" in out
        assert len(out) <= web_mod._WEB_SEARCH_MAX_CHARS + 100

    def test_tavily_missing_key_returns_clear_message(self, monkeypatch):
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        out = web_mod.tavily_web_search.invoke({"query": "latest news"})
        assert isinstance(out, str)
        assert "TAVILY_API_KEY" in out

    def test_tavily_uses_direct_client_and_returns_str(self, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
        monkeypatch.setattr(web_mod, "_tavily_client", None)
        monkeypatch.setattr(web_mod, "_tavily_client_key", None)

        fake_client = MagicMock()
        fake_client.search.return_value = {
            "results": [
                {
                    "title": "GAIA Benchmark",
                    "url": "https://example.com/gaia",
                    "score": 0.95,
                    "content": "A benchmark for General AI Assistants.",
                }
            ]
        }
        fake_tavily_cls = MagicMock(return_value=fake_client)
        fake_tavily_mod = types.ModuleType("tavily")
        fake_tavily_mod.TavilyClient = fake_tavily_cls
        monkeypatch.setitem(sys.modules, "tavily", fake_tavily_mod)

        out = web_mod.tavily_web_search.invoke({"query": "GAIA benchmark"})
        assert isinstance(out, str)
        assert "GAIA Benchmark" in out
        assert "https://example.com/gaia" in out
        fake_tavily_cls.assert_called_once_with(api_key="tvly-test-key")
        fake_client.search.assert_called_once_with(query="GAIA benchmark", max_results=5)

    def test_wiki_search_deduplicates_and_returns_capped_str(self, monkeypatch):
        pages = {
            "Alpha": types.SimpleNamespace(
                title="Alpha",
                url="https://en.wikipedia.org/wiki/Alpha",
                summary="Summary A " * 200,
            ),
            "Alpha (redirect)": types.SimpleNamespace(
                title="Alpha",
                url="https://en.wikipedia.org/wiki/Alpha",
                summary="Summary A " * 200,
            ),
            "Beta": types.SimpleNamespace(
                title="Beta",
                url="https://en.wikipedia.org/wiki/Beta",
                summary="Summary B " * 200,
            ),
        }
        monkeypatch.setattr(
            web_mod.wikipedia,
            "search",
            lambda query, results=5: ["Alpha", "Alpha (redirect)", "Beta"],
        )
        monkeypatch.setattr(
            web_mod.wikipedia,
            "page",
            lambda title, auto_suggest=False: pages[title],
        )

        out = web_mod.wiki_search.invoke({"query": "Alpha"})
        assert isinstance(out, str)
        assert out.count("Title: Alpha") == 1
        assert "Title: Beta" in out
        assert len(out) <= web_mod._WIKI_SEARCH_MAX_CHARS + 100

    def test_arxiv_search_returns_str_and_ingests_long_docs(self, monkeypatch):
        long_summary = "Section on attention mechanisms. " * 200
        fake_paper = types.SimpleNamespace(
            title="Attention Study",
            authors=[types.SimpleNamespace(name="Jane Doe")],
            published=datetime(2025, 2, 1),
            pdf_url="https://arxiv.org/pdf/2502.00001",
            entry_id="http://arxiv.org/abs/2502.00001",
            summary=long_summary,
        )
        fake_client = MagicMock()
        fake_client.results.return_value = [fake_paper]
        monkeypatch.setattr(web_mod.arxiv, "Client", MagicMock(return_value=fake_client))

        store = SessionDocStore(threshold_chars=1000)
        out = web_mod.arxiv_search.invoke(
            {"query": "attention"},
            config={"configurable": {"session_store": store}},
        )
        assert isinstance(out, str)
        assert "search_session_docs" in out


class TestWikipediaAndFetchTools:
    def test_wikipedia_page_fetch_includes_navbox_and_ingests(self, monkeypatch):
        navbox_items = " ".join(f"Entry{i}" for i in range(60))
        fake_html = f"<html><body><div class='navbox'>{navbox_items}</div></body></html>"
        fake_page = types.SimpleNamespace(
            title="Sample Topic",
            url="https://en.wikipedia.org/wiki/Sample_Topic",
            content="Fallback body",
            html=lambda: fake_html,
        )
        monkeypatch.setattr(web_mod.wikipedia, "page", lambda title, auto_suggest=False: fake_page)
        monkeypatch.setattr(web_mod.trafilatura, "fetch_url", lambda url: "<html>body</html>")
        monkeypatch.setattr(
            web_mod.trafilatura,
            "extract",
            lambda html, include_tables=True, include_links=False: "Detailed paragraph. " * 200,
        )

        raw = web_mod._wikipedia_page_fetch_raw("Sample Topic")
        assert "Wikipedia: Sample Topic" in raw
        assert "--- Related (navbox) ---" in raw
        assert "Entry59" in raw

        store = SessionDocStore(threshold_chars=1000)
        out = web_mod.wikipedia_page_fetch.invoke(
            {"title": "Sample Topic"},
            config={"configurable": {"session_store": store}},
        )
        assert isinstance(out, str)
        assert "search_session_docs" in out
        assert "Entry59" in store.search("Entry59")

    def test_wikipedia_page_as_of_validates_date_and_fetches_revision(self, monkeypatch):
        bad = web_mod.wikipedia_page_as_of.invoke({"title": "Python", "date": "2023/07/31"})
        assert bad.startswith("[wikipedia_page_as_of] invalid date")

        monkeypatch.setattr(
            web_mod,
            "_resolve_revision_at",
            lambda title, iso_ts: (123456, "Sample Page", None),
        )
        fake_resp = MagicMock()
        fake_resp.text = "<html><body><p>Old revision</p></body></html>"
        monkeypatch.setattr(web_mod.requests, "get", lambda *a, **kw: fake_resp)
        monkeypatch.setattr(
            web_mod.trafilatura,
            "extract",
            lambda html, include_tables=True, include_links=False: "Historical body content.",
        )

        raw = web_mod._wikipedia_page_as_of_raw("Sample Page", "2023-07-31")
        assert "as of 2023-07-31, revid 123456" in raw
        assert "oldid=123456" in raw
        assert "Historical body content." in raw

        out = web_mod.wikipedia_page_as_of.invoke(
            {"title": "Sample Page", "date": "2023-07-31"}
        )
        assert isinstance(out, str)
        assert "Historical body content." in out

    def test_fetch_webpage_returns_str_and_pipes_through_session_rag(self, monkeypatch):
        monkeypatch.setattr(web_mod.trafilatura, "fetch_url", lambda url: "<html>page</html>")
        monkeypatch.setattr(
            web_mod.trafilatura,
            "extract",
            lambda html, include_tables=True, include_links=False: "Web content. " * 250,
        )

        store = SessionDocStore(threshold_chars=1000)
        out = web_mod.fetch_webpage.invoke(
            {"url": "https://example.com/article"},
            config={"configurable": {"session_store": store}},
        )
        assert isinstance(out, str)
        assert "search_session_docs" in out

    def test_youtube_transcript_returns_str_and_handles_invalid_url(self, monkeypatch):
        bad = web_mod.youtube_transcript.invoke({"url": "not-a-valid-video"})
        assert bad.startswith("[youtube_transcript] could not parse video ID")

        fake_api = MagicMock()
        fake_api.fetch.return_value = [
            types.SimpleNamespace(text="Hello viewers."),
            types.SimpleNamespace(text="Welcome to the talk."),
        ]
        monkeypatch.setattr(web_mod, "YouTubeTranscriptApi", MagicMock(return_value=fake_api))

        out = web_mod.youtube_transcript.invoke({"url": "https://youtu.be/dQw4w9WgXcQ"})
        assert isinstance(out, str)
        assert "Hello viewers. Welcome to the talk." in out
