"""Request and response contracts of individual adapters, and the publication dates added to hits."""
import json

from harness import adapters, live_collect, search_api
from harness.adapters.firecrawl import _mcp_credits
from harness.adapters.parallel import site_filters
from harness.firecrawl_mcp import MAX_TOOL_DESCRIPTION, FirecrawlMcp, McpCall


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


def test_firecrawl_sends_enrichment_and_passes_additional_results(monkeypatch):
    """Firecrawl setup agreed on 11 Dec 2026: enrichment on, no scrapeOptions, additionalResults handed to the agent.
    Dry: the HTTP call is scripted, nothing reaches Firecrawl."""
    monkeypatch.setenv("FIRECRAWL_API_KEY", "k")
    web = [{"url": f"https://w{i}.example/", "title": f"W{i}", "description": f"d{i}"} for i in range(3)]
    extra = [{"url": "https://w0.example/", "title": "dup of a web hit", "description": "x"},
             {"url": "https://x.example/", "title": "X", "description": "extra"},
             {"title": "No URL", "content": "CET1 13.07%"},
             {"title": "Only fields", "value": 42},
             "not a dict"]
    sent = _scripted(monkeypatch, [_reply(200, {"success": True, "data": {"web": web, "additionalResults": extra}}),
                                   _reply(200, {"success": True, "data": {"web": web}})])
    call = adapters.search("firecrawl", "First Financial Bank CET1 1Q26", max_results=2)
    assert sent[0].url == "https://api.firecrawl.dev/v2/search"
    assert sent[0].body == {"query": "First Financial Bank CET1 1Q26", "limit": 2, "enrichment": True}
    assert "scrapeOptions" not in sent[0].body
    urls = [h["url"] for h in call.hits]
    # additional results first, none dropped (the one sharing w0's URL stays), then web capped at limit
    assert urls[:4] == ["https://w0.example/", "https://x.example/", "firecrawl://additional-result/2",
                        "firecrawl://additional-result/3"]
    assert urls[4:] == ["https://w0.example/", "https://w1.example/"]
    assert all(h["metadata"] == {"source": "additionalResults"} for h in call.hits[:4])
    assert call.hits[0]["snippet"] == "x" and call.hits[4]["snippet"] == "d0"
    assert call.hits[2]["snippet"] == "CET1 13.07%" and call.hits[3]["snippet"] == '{"value": 42}'
    assert [h["url"] for h in adapters.search("firecrawl", "q", live=True).hits] == [
        "https://w0.example/", "https://w1.example/", "https://w2.example/"]   # live lookup: same request, no extras
    assert sent[1].body["enrichment"] is True


def test_firecrawl_without_enrichment_ignores_additional_results(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "k")
    from harness.adapters.firecrawl import Firecrawl
    plain = Firecrawl()
    assert plain.search_request("q", 5).body == {"query": "q", "limit": 5}
    payload = {"data": {"web": [{"url": "https://a.example/"}], "additionalResults": [{"url": "https://b.example/"}]}}
    assert [h["url"] for h in plain.parse_hits(payload, 5)] == ["https://a.example/"]


class FakeMcpClient:
    """Stands in for harness.firecrawl_mcp.FirecrawlMcp: no network. A call replies with arguments["reply"] when given."""
    names = ("firecrawl_search", "firecrawl_scrape", "alexandria_library_search", "alexandria_library_read")

    def tool_specs(self, *, allow_fetch=True):
        return [{"type": "function", "name": n, "parameters": {}, "strict": False}
                for n in self.names if allow_fetch or not self.is_fetch(n)]

    def system_instructions(self, *, allow_fetch=True):
        return "Find a task's data source first." + ("" if allow_fetch else " No scrape.")

    def is_free(self, name):
        return name == "alexandria_library_search"

    def is_fetch(self, name):
        return name == "firecrawl_scrape"

    def call(self, name, arguments):
        if arguments.get("fail"):
            return McpCall(name, arguments, "", True, 500, 3, error="boom")
        if arguments.get("revoked"):
            return McpCall(name, arguments, "API key is invalid or revoked", True, 200, 15, error="API key is invalid or revoked")
        if arguments.get("http"):
            return McpCall(name, arguments, "", True, arguments["http"], 2, error=f"MCP error (HTTP {arguments['http']}): no")
        if "reply" in arguments:
            return McpCall(name, arguments, arguments["reply"], False, 200, 9, raw={"content": []})
        if self.is_fetch(name):
            return McpCall(name, arguments, "x" * 40_000, False, 200, 7)
        return McpCall(name, arguments, '{"data": {"web": [{"url": "https://a.example/"}]}}', False, 200, 9)


def test_firecrawl_mcp_setup_turns_tool_calls_into_priced_vendor_calls(monkeypatch):
    plain, mcp = adapters.get("firecrawl"), adapters.get("firecrawl_mcp")
    assert not hasattr(plain, "mcp_tools") and mcp.provider == "Firecrawl MCP (Scout + Alexandria)"
    assert mcp._tools == ("firecrawl_search", "firecrawl_scrape", "alexandria_library_search", "alexandria_library_read")
    assert (mcp.usd_per_credit, mcp.search_unit_cost_usd, mcp.fetch_unit_cost_usd) == (0.00083, 0.00166, 0.00083)
    assert adapters.required_env(["firecrawl_mcp"]) == ["FIRECRAWL_API_KEY"]
    monkeypatch.setattr(mcp, "_client", FakeMcpClient())
    assert [t["name"] for t in mcp.mcp_tools(allow_fetch=False)] == ["firecrawl_search", "alexandria_library_search", "alexandria_library_read"]
    assert [t["name"] for t in mcp.mcp_tools(allow_fetch=True)] == list(FakeMcpClient.names)
    assert [mcp.tool_kind(n) for n in FakeMcpClient.names] == ["search", "fetch", "free", "search"]
    assert mcp.mcp_instructions(allow_fetch=False) == "Find a task's data source first. No scrape."
    args = {"query": "q", "reply": json.dumps({"creditsUsed": 7, "data": {"web": [{"url": "https://a.example/"}]}})}
    search = mcp.call_tool("firecrawl_search", args)
    assert (search.status, search.hits, search.cost_usd, search.latency_ms) == ("ok", [], 0.00581, 9)   # 7 credits
    assert search.raw_request == {"tool": "firecrawl_search", "args": args} and search.attempts == [{"status_code": 200}]
    assert search.raw_response == args["reply"]
    assert mcp.call_tool("firecrawl_search", {"query": "q"}).cost_usd == 0.00166   # no credit count: 2 credits
    read = mcp.call_tool("alexandria_library_read", {"reply": json.dumps({"data": {"alexandria": [{"creditsCost": 5}, {"credits": 3}]}})})
    assert read.cost_usd == round(8 * 0.00083, 6)
    assert mcp.call_tool("alexandria_library_read", {"reply": "no credits here"}).cost_usd == 0.0
    assert mcp.call_tool("alexandria_library_search", {"command": "ls", "reply": '{"credits": 4}'}).cost_usd == 0.0   # free, never charged
    page = mcp.call_tool("firecrawl_scrape", {"url": "https://a.example/", "objective": "o"})
    assert page.cost_usd == 0.00083 and page.page["truncated"] and len(page.page["text"]) == 30_000
    assert page.page["final_url"] == "https://a.example/"
    failed = mcp.call_tool("firecrawl_search", {"fail": True})
    assert (failed.status, failed.cost_usd, failed.error) == ("error", 0.0, "boom")
    for args in ({"revoked": True}, {"http": 401}, {"http": 402}):   # key refused or out of credit, on HTTP 200 too
        refused = mcp.call_tool("firecrawl_search", args)
        assert (refused.status, refused.cost_usd) == ("unavailable", 0.0) and refused.error
        assert live_collect.error_class(refused.status, refused.error) == "account"
    # the REST search still works on the MCP setup: warm-up and live lookup use it
    monkeypatch.setenv("FIRECRAWL_API_KEY", "k")
    sent = _scripted(monkeypatch, [_reply(200, {"data": {"web": [{"url": "https://b.example/", "title": "B", "description": "d"}]}})])
    assert adapters.search("firecrawl_mcp", "q").hits[0]["url"] == "https://b.example/"
    assert sent[0].url == "https://api.firecrawl.dev/v2/search"


def test_mcp_credits_read_every_reply_shape():
    assert _mcp_credits(json.dumps({"creditsUsed": 7, "data": {}}), "firecrawl_search") == 7.0
    assert _mcp_credits(json.dumps({"data": {"creditsCost": 2}}), "firecrawl_search") == 2.0
    assert _mcp_credits(json.dumps({"data": {"alexandria": [{"creditsCost": 5}, {"credits": 3}, "x"]}}), "alexandria_library_read") == 8.0
    assert _mcp_credits(json.dumps({"providers": [{"credits": 3}, {"credits": 4}]}), "alexandria_library_read") == 7.0
    assert _mcp_credits("summary text", "alexandria_library_read", raw={"structuredContent": {"credits_used": 6}}) == 6.0
    assert [_mcp_credits("x", n) for n in ("firecrawl_search", "firecrawl_scrape", "alexandria_library_read")] == [2.0, 1.0, 0.0]


def test_long_tool_descriptions_keep_the_1024_cap_and_their_tail_lands_in_the_instructions():
    tail = "Authenticated search combines web results and Alexandria provider matches."
    mcp = FirecrawlMcp(api_key="k", tools=("firecrawl_search", "firecrawl_scrape"))
    mcp.instructions = "Base server instructions."
    mcp._specs = [{"name": "firecrawl_search", "description": "Web search guidance. " * 60 + tail, "inputSchema": {"type": "object", "properties": {}}},
                  {"name": "firecrawl_scrape", "description": "Scrape " * 250 + "FETCH_TAIL", "inputSchema": {"type": "object", "properties": {}}}]
    specs = mcp.tool_specs(allow_fetch=False)
    assert [s["name"] for s in specs] == ["firecrawl_search"] and len(specs[0]["description"]) <= MAX_TOOL_DESCRIPTION
    assert tail not in specs[0]["description"]
    instructions = mcp.system_instructions(allow_fetch=False)
    assert instructions.startswith("Base server instructions.") and "firecrawl_search (continued):" in instructions
    assert tail in instructions and "FETCH_TAIL" not in instructions
    assert "FETCH_TAIL" in mcp.system_instructions(allow_fetch=True)
