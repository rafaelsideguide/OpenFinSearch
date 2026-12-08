"""Request and response contracts of individual adapters, and the publication dates added to hits."""
from harness import adapters, live_collect, search_api
from harness.adapters.parallel import site_filters
from harness.firecrawl_mcp import McpCall


def _reply(status, payload):
    return search_api.VendorCall("ok" if status < 400 else "error", 5, {"url": "x"}, payload,
                                 None if status < 400 else f"HTTP {status}: {payload}",
                                 [{"attempt": 1, "status_code": status, "latency_ms": 5}])


def _scripted(monkeypatch, replies):
    sent = []

    def fake_send(req, **_):
        sent.append(req)
        return replies.pop(0)

    monkeypatch.setattr(search_api, "send", fake_send)
    monkeypatch.setattr(search_api, "assert_public_url", lambda url: None)
    return sent


def test_site_filters_become_include_domains():
    assert site_filters("site:sec.gov/Archives/edgar/data/1 10-Q") == ("10-Q", ["sec.gov/Archives/edgar/data/1"])
    assert site_filters("(site:ecb.europa.eu OR site:federalreserve.gov) EUR USD rate") == (
        "EUR USD rate", ["ecb.europa.eu", "federalreserve.gov"])
    assert site_filters("site:https://www.Investor.ResMed.com/news/ GLP-1") == ("GLP-1", ["investor.resmed.com/news"])
    assert site_filters("site:sec.gov/Archives 10-Q", paths=False) == ("10-Q", ["sec.gov"])
    assert site_filters("Boeing backlog Q2 2026") == ("Boeing backlog Q2 2026", [])


def test_parallel_sends_objective_and_keyword_query(monkeypatch):
    monkeypatch.setenv("PARALLEL_API_KEY", "k")
    sent = _scripted(monkeypatch, [_reply(200, {"results": []}), _reply(200, {"results": []})])
    adapters.search("parallel_advanced", "Trustmark CET1 2Q26 site:investors.trustmark.com/news",
                    objective="Find Trustmark's CET1 ratio at 30 June 2026.")
    assert sent[0].body == {"objective": "Find Trustmark's CET1 ratio at 30 June 2026.",
                            "search_queries": ["Trustmark CET1 2Q26"], "mode": "advanced",
                            "advanced_settings": {"max_results": 10,
                                                  "source_policy": {"include_domains": ["investors.trustmark.com/news"]}}}
    adapters.search("parallel_fast", "Boeing backlog Q2 2026")       # no objective: the query stands in for it
    assert sent[1].body["objective"] == "Boeing backlog Q2 2026" and "source_policy" not in sent[1].body["advanced_settings"]


def test_publication_dates_are_added_to_hits(monkeypatch):
    monkeypatch.setenv("PARALLEL_API_KEY", "k")
    _scripted(monkeypatch, [_reply(200, {"results": [
        {"url": "https://a.example/", "title": "A", "excerpts": ["x"], "publish_date": "2026-07-28"},
        {"url": "https://b.example/", "title": "B", "excerpts": ["y"]}]})])
    hits = adapters.search("parallel_fast", "q").hits
    assert hits[0]["published"] == "2026-07-28" and "published" not in hits[1]
    assert search_api.result_dates({"results": [{"link": "https://c.example/", "timestamp": 1785222000}]}) == {
        "https://c.example/": "2026-07-28"}


def test_keenable_pro_and_realtime(monkeypatch):
    assert {"keenable_pro", "keenable_realtime"} <= set(adapters.BOARD_VENDORS)
    assert adapters.required_env(["keenable_pro"]) == ["KEENABLE_API_KEY"]
    assert live_collect.limit_for("keenable_pro") is live_collect.limit_for("keenable_realtime")
    monkeypatch.setenv("KEENABLE_API_KEY", "k")
    sent = _scripted(monkeypatch, [_reply(200, {"results": [{"url": "https://a.example/", "title": "A", "snippet": "s",
                                                             "published_at": "2026-10-07T00:00:00Z"}],
                                                "usage": {"credits": 2}}),
                                   _reply(200, {"results": []}),
                                   _reply(200, {"url": "https://a.example/", "title": "A", "content": "page"}),
                                   _reply(200, {"url": "https://a.example/", "content": ""})])
    call = adapters.search("keenable_pro", "q", max_results=80)
    assert sent[0].body == {"query": "q", "mode": "pro", "max_results": 50}
    assert call.cost_usd == 0.008 and call.hits[0]["published"] == "2026-10-07"
    assert adapters.search("keenable_realtime", "q").cost_usd == 0.004 and sent[1].body["mode"] == "realtime"
    page = adapters.fetch("keenable_pro", "https://a.example/", objective="o", max_chars=100)
    assert page.page["text"] == "page" and sent[2].params == {"url": "https://a.example/", "max_chars": 100, "live": "false"}
    assert adapters.fetch("keenable_pro", "https://a.example/", objective="o", max_chars=100).status == "error"


class FakeMcpClient:
    """Stands in for harness.firecrawl_mcp.FirecrawlMcp: no network."""
    names = ("firecrawl_search", "firecrawl_scrape", "alexandria_library_search")

    def tool_specs(self, *, allow_fetch=True):
        return [{"type": "function", "name": n, "parameters": {}, "strict": False}
                for n in self.names if allow_fetch or not self.is_fetch(n)]

    def system_instructions(self):
        return "Find a task's data source first."

    def is_free(self, name):
        return name == "alexandria_library_search"

    def is_fetch(self, name):
        return name == "firecrawl_scrape"

    def call(self, name, arguments):
        if arguments.get("fail"):
            return McpCall(name, arguments, "", True, 500, 3, error="boom")
        if self.is_fetch(name):
            return McpCall(name, arguments, "x" * 40_000, False, 200, 7)
        return McpCall(name, arguments, '{"data": {"web": [{"url": "https://a.example/"}]}}', False, 200, 9)


def test_firecrawl_mcp_setup_turns_tool_calls_into_vendor_calls(monkeypatch):
    plain, mcp = adapters.get("firecrawl"), adapters.get("firecrawl_mcp")
    assert not hasattr(plain, "mcp_tools") and (mcp.search_unit_cost_usd, mcp.fetch_unit_cost_usd) == (0.005, 0.0025)
    assert adapters.required_env(["firecrawl_mcp"]) == ["FIRECRAWL_API_KEY"]
    monkeypatch.setattr(mcp, "_client", FakeMcpClient())
    assert [t["name"] for t in mcp.mcp_tools(allow_fetch=False)] == ["firecrawl_search", "alexandria_library_search"]
    assert [mcp.tool_kind(n) for n in FakeMcpClient.names] == ["search", "fetch", "free"]
    assert mcp.mcp_instructions() == "Find a task's data source first."
    search = mcp.call_tool("firecrawl_search", {"query": "q", "objective": "o"})
    assert (search.status, search.hits, search.cost_usd, search.latency_ms) == ("ok", [], 0.005, 9)
    assert search.raw_request == {"tool": "firecrawl_search", "args": {"query": "q", "objective": "o"}}
    assert search.attempts == [{"status_code": 200}] and search.raw_response.startswith('{"data"')
    page = mcp.call_tool("firecrawl_scrape", {"url": "https://a.example/", "objective": "o"})
    assert page.cost_usd == 0.0025 and page.page["truncated"] and len(page.page["text"]) == 30_000
    assert page.page["final_url"] == "https://a.example/"
    failed = mcp.call_tool("firecrawl_search", {"fail": True})
    assert (failed.status, failed.cost_usd, failed.error) == ("error", 0.0, "boom")
    # the REST search still works on the MCP setup: warm-up and live lookup use it
    monkeypatch.setenv("FIRECRAWL_API_KEY", "k")
    sent = _scripted(monkeypatch, [_reply(200, {"data": {"web": [{"url": "https://b.example/", "title": "B", "description": "d"}]}})])
    assert adapters.search("firecrawl_mcp", "q").hits[0]["url"] == "https://b.example/"
    assert sent[0].url == "https://api.firecrawl.dev/v2/search"
