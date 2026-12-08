# harness

Runs the benchmark and calls the search APIs. No grading code lives here.

- `cli.py` — Command-line runner behind `finsearch` (`vendors`, `run`, `rejudge`, `summary`, `live-collect`, `live-grade`, `live-filings`).
- `config.py` — Models, search and fetch limits, model prices, and run defaults.
- `questions.py` — Loads questions from Hugging Face, a local folder, or one file.
- `agent.py` — Runs the agent loop: the model searches until it answers or runs out of searches.
- `agent_prompt.txt` — Instructions the agent sees.
- `model_client.py` — Connects to the agent's model.
- `runner.py` — Sends one untimed warm-up search to each tool, then runs every question with every tool, sends each answer to the judge, and saves results under `runs/`.
- `live_collect.py` — Live lookup: asks every tool for each stock's closing price 5 s, 5 min and 1 h after the close, with a different query wording at each delay, sending a failed call again after 1 s and 3 s.
- `live_filings.py` — Live filings: asks every tool each question once with one search, sends each answer to the judge, and records the filing's age.
- `firecrawl_mcp.py`: Client for Firecrawl's hosted MCP server (standard library only): lists its tools as function specs for the agent and sends tool calls. Used by the `firecrawl_mcp` setup.
- `search_api.py` — Shared code for all search adapters: the HTTP call, retries, kept-open connections with setup left out of latency, cost, publication dates on results, and page fetch rules.
- `adapters/` — One `<tool>.py` per search API, plus `__init__.py`, which lists them and reads each tool's setups and prices from `tools/<tool>.yaml`.
- `tests/` — Offline tests for the agent loop, question loading, live collection, live filings, and adapters.
