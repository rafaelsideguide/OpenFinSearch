"""Firecrawl search and scrape, and the MCP setup that hands the agent Firecrawl's hosted MCP tools."""

from __future__ import annotations

import threading
from typing import Any

from ..config import FETCH_MAX_CHARS
from ..firecrawl_mcp import DEFAULT_TOOLS, FirecrawlMcp, McpCall
from ..search_api import Adapter, HttpRequest, VendorCall, dedupe, env, hit, json_headers


class Firecrawl(Adapter):
    env_keys = ("FIRECRAWL_API_KEY",)
    native_fetch = True

    def __init__(self, mcp: bool = False, tools: list[str] | None = None):
        """mcp=True is the MCP setup: the instance exposes mcp_tools, tool_kind and call_tool, which the agent loop
        uses instead of web_search and web_fetch. The REST search below still serves warm-up and live lookup."""
        if mcp:
            self.mcp_tools, self.tool_kind, self.call_tool = self._mcp_tools, self._tool_kind, self._call_tool
            self.mcp_instructions = self._mcp_instructions
            self._tools, self._client, self._lock = tuple(tools or DEFAULT_TOOLS), None, threading.Lock()

    def search_request(self, query, max_results):
        return HttpRequest("POST", "https://api.firecrawl.dev/v2/search",
                           json_headers(Authorization=f"Bearer {env('FIRECRAWL_API_KEY')}"),
                           {"query": query, "limit": max_results})

    def parse_hits(self, payload, max_results):
        data = payload.get("data") or {}
        rows = (data.get("web") or data.get("results") or []) if isinstance(data, dict) else data
        return dedupe([hit(i.get("url") or i.get("link"), i.get("title"), i.get("description") or i.get("snippet"))
                       for i in rows or []], max_results)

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

    def _mcp_instructions(self) -> str:
        return self._connected().system_instructions()

    def _mcp_tools(self, allow_fetch: bool) -> list[dict[str, Any]]:
        return self._mcp().tool_specs(allow_fetch=allow_fetch)

    def _tool_kind(self, name: str) -> str:
        """free (catalogue browsing, uncharged), fetch (charged as a web_fetch) or search (charged as a web_search)."""
        client = self._mcp()
        return "free" if client.is_free(name) else "fetch" if client.is_fetch(name) else "search"

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> VendorCall:
        """One MCP call as a VendorCall: the reply text is raw_response; a scrape also fills page."""
        try:
            reply = self._mcp().call(name, arguments)
        except Exception as exc:  # noqa: BLE001 - recorded; the agent sees an error result
            reply = McpCall(name, arguments, "", True, 0, 0, error=f"{type(exc).__name__}: {exc}")
        call = VendorCall("error" if reply.is_error else "ok", reply.elapsed_ms, {"tool": name, "args": arguments},
                          reply.text, reply.error, [{"status_code": reply.http_status}], 0.0, hits=[])
        if call.status != "ok":
            return call
        if self._mcp().is_fetch(name):
            call.page = {"final_url": str(arguments.get("url") or ""), "title": "",
                         "text": reply.text[:FETCH_MAX_CHARS], "truncated": len(reply.text) > FETCH_MAX_CHARS}
            call.cost_usd = self.fetch_unit_cost_usd
        else:
            call.cost_usd = self.search_unit_cost_usd
        return call
