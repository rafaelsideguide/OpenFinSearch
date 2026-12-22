"""Firecrawl search and scrape, and the firecrawl_mcp setup that hands the agent Firecrawl's hosted MCP tools.

Search setup (agreed with Firecrawl on 11 Dec 2026, the same on historical, multi-hop and live lookup):
`/v2/search` with `query`, `limit` and `enrichment: true`; no `scrapeOptions`; `highlights` left at Firecrawl's
default (on). Enterprise and ZDR keys default enrichment to off, so the adapter sends it explicitly. The extra
results Firecrawl returns in `data.additionalResults` are handed to the agent ahead of the web results, as tako.py
does with its data cards, and are not deduplicated against them (Firecrawl review, 15 Dec 2026: a structured result
that shares a URL with a web hit carries different content).
"""

from __future__ import annotations

import json
import threading
from typing import Any

from ..config import FETCH_MAX_CHARS
from ..firecrawl_mcp import FirecrawlMcp, McpCall
from ..search_api import Adapter, HttpRequest, VendorCall, dedupe, env, hit, json_headers

ADDITIONAL_URL = "firecrawl://additional-result"   # stands in for an additional result that carries no URL

# An MCP reply that says the key was refused or the account is out of credit: by HTTP status, or by its error text
# when the server answers HTTP 200.
MCP_ACCOUNT_STATUSES = {401, 402, 403}
MCP_ACCOUNT_PHRASES = ("api key is invalid", "invalid api key", "revoked", "insufficient credits", "payment required",
                       "unauthorized")
MCP_FALLBACK_CREDITS = {"firecrawl_search": 2.0, "firecrawl_scrape": 1.0}   # a reply that reports no credits
MCP_CREDIT_KEYS = ("creditsCost", "creditsUsed", "credits_used", "credits")


class Firecrawl(Adapter):
    env_keys = ("FIRECRAWL_API_KEY",)
    native_fetch = True

    def __init__(self, enrichment: bool = False, mcp: bool = False, tools: list[str] | None = None,
                 usd_per_credit: float | None = None):
        """mcp=True is the firecrawl_mcp setup: the instance exposes mcp_tools, mcp_instructions, tool_kind and
        call_tool, which the agent loop uses instead of web_search and web_fetch, and prices each call from the
        credits its reply reports at usd_per_credit. The REST search below still serves warm-up and live lookup."""
        self.enrichment = enrichment
        if mcp:
            self.mcp_tools, self.mcp_instructions = self._mcp_tools, self._mcp_instructions
            self.tool_kind, self.call_tool = self._tool_kind, self._call_tool
            self._tools, self.usd_per_credit = tuple(tools or ()), usd_per_credit
            self._client, self._lock = None, threading.Lock()

    def search_request(self, query, max_results):
        body: dict[str, Any] = {"query": query, "limit": max_results}
        if self.enrichment:
            body["enrichment"] = True
        return HttpRequest("POST", "https://api.firecrawl.dev/v2/search",
                           json_headers(Authorization=f"Bearer {env('FIRECRAWL_API_KEY')}"), body)

    def parse_hits(self, payload, max_results):
        data = payload.get("data") or {}
        rows = (data.get("web") or data.get("results") or []) if isinstance(data, dict) else data
        web = dedupe([hit(i.get("url") or i.get("link"), i.get("title"), i.get("description") or i.get("snippet"))
                      for i in rows or [] if isinstance(i, dict)], max_results)
        if not self.enrichment or not isinstance(data, dict):
            return web
        return additional_hits(data.get("additionalResults")) + web

    def fetch_request(self, url, objective, max_chars):
        return HttpRequest("POST", "https://api.firecrawl.dev/v2/scrape",
                           json_headers(Authorization=f"Bearer {env('FIRECRAWL_API_KEY')}"),
                           {"url": url, "formats": ["markdown"], "onlyMainContent": True})

    def parse_page(self, payload, url):
        item = (payload or {}).get("data") or {}
        meta = item.get("metadata") or {}
        return item.get("markdown") or "", meta.get("sourceURL") or url, meta.get("title") or ""

    # --- MCP setup ---
    def _mcp(self) -> FirecrawlMcp:
        """One connected client per setup, opened on first use (run threads share it)."""
        with self._lock:
            if self._client is None:
                client = FirecrawlMcp.from_env(tools=self._tools)
                client.connect()
                self._client = client
        return self._client

    def _mcp_instructions(self, allow_fetch: bool) -> str:
        return self._mcp().system_instructions(allow_fetch=allow_fetch)

    def _mcp_tools(self, allow_fetch: bool) -> list[dict[str, Any]]:
        return self._mcp().tool_specs(allow_fetch=allow_fetch)

    def _tool_kind(self, name: str) -> str:
        """free (catalogue browsing, uncharged), fetch (charged as a web_fetch) or search (charged as a web_search)."""
        client = self._mcp()
        return "free" if client.is_free(name) else "fetch" if client.is_fetch(name) else "search"

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> VendorCall:
        """One MCP call as a VendorCall: the reply text is raw_response, the cost is the credits the reply reports
        at usd_per_credit, and a scrape also fills page. A refused key or an account out of credit is status
        "unavailable", which stops the agent's tool calls for the question."""
        try:
            reply = self._mcp().call(name, arguments)
        except Exception as exc:  # noqa: BLE001 - recorded; the agent sees an error result
            reply = McpCall(name, arguments, "", True, 0, 0, error=f"{type(exc).__name__}: {exc}")
        status = "ok" if not reply.is_error else "unavailable" if _account_error(reply) else "error"
        # A refusal is recorded as "HTTP 401 ..." so the summary classes it as our account, not the vendor's miss.
        error = reply.error
        if status == "unavailable":
            error = f"HTTP {reply.http_status if reply.http_status in MCP_ACCOUNT_STATUSES else 401}: {reply.error}"
        call = VendorCall(status, reply.elapsed_ms, {"tool": name, "args": arguments}, reply.text, error,
                          [{"status_code": reply.http_status}], 0.0, hits=[])
        if status != "ok":
            return call
        client = self._mcp()
        if client.is_fetch(name):
            call.page = {"final_url": str(arguments.get("url") or ""), "title": "",
                         "text": reply.text[:FETCH_MAX_CHARS], "truncated": len(reply.text) > FETCH_MAX_CHARS}
        credits = 0.0 if client.is_free(name) else _mcp_credits(reply.text, name, raw=reply.raw)
        call.cost_usd = round(credits * self.usd_per_credit, 6)
        return call


def additional_hits(items: Any) -> list[dict[str, Any]]:
    """`data.additionalResults` as hits, ahead of the web results and outside the `limit` cap (Firecrawl returns
    them in addition to it). Kept even when a web hit has the same URL (different content); one without a URL keeps
    its text under a placeholder URL, and one without text is passed as its JSON so nothing it returned is lost."""
    hits = []
    for i, item in enumerate(items if isinstance(items, list) else []):
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or item.get("link") or "").strip()
        text = item.get("description") or item.get("snippet") or item.get("content") or item.get("markdown")
        if not text:
            text = json.dumps({k: v for k, v in item.items() if k not in ("url", "link", "title")}, ensure_ascii=False)
        hits.append(hit(url or f"{ADDITIONAL_URL}/{i}", item.get("title"), text, {"source": "additionalResults"}))
    return hits


def _account_error(reply: McpCall) -> bool:
    error = (reply.error or "").lower()
    return reply.http_status in MCP_ACCOUNT_STATUSES or any(phrase in error for phrase in MCP_ACCOUNT_PHRASES)


def _extract_credits_from_obj(parsed: Any) -> float | None:
    if not isinstance(parsed, dict):
        return None
    for container in (parsed, parsed.get("data") if isinstance(parsed.get("data"), dict) else None):
        if not isinstance(container, dict):
            continue
        for key in MCP_CREDIT_KEYS:
            val = container.get(key)
            if not isinstance(val, bool) and isinstance(val, (int, float)) and val >= 0:
                return float(val)
    data = parsed.get("data")
    if isinstance(data, dict) and isinstance(data.get("alexandria"), list):
        total = 0.0
        found = False
        for item in data["alexandria"]:
            if not isinstance(item, dict):
                continue
            for key in MCP_CREDIT_KEYS:
                val = item.get(key)
                if not isinstance(val, bool) and isinstance(val, (int, float)) and val >= 0:
                    total += float(val)
                    found = True
                    break
        if found:
            return total
    providers = parsed.get("providers")
    if isinstance(providers, list):
        total = 0.0
        found = False
        for item in providers:
            if not isinstance(item, dict):
                continue
            val = item.get("credits")
            if not isinstance(val, bool) and isinstance(val, (int, float)) and val >= 0:
                total += float(val)
                found = True
        if found:
            return total
    return None


def _mcp_credits(text: str, tool_name: str, raw: Any = None) -> float:
    """Read exact Firecrawl credits reported in an MCP tool reply, falling back to list defaults."""
    candidates: list[Any] = []
    try:
        candidates.append(json.loads(text))
    except (TypeError, json.JSONDecodeError):
        pass
    if isinstance(raw, dict) and isinstance(raw.get("structuredContent"), dict):
        candidates.append(raw["structuredContent"])
    for parsed in candidates:
        found = _extract_credits_from_obj(parsed)
        if found is not None:
            return found
    return MCP_FALLBACK_CREDITS.get(tool_name, 0.0)
