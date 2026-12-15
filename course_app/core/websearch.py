"""
Web search for the labs.

The notebooks use OpenAI's Responses API `web_search` tool (needs an OpenAI key).
Here the same thing runs through OpenRouter's `openrouter:web_search` server tool,
so one key covers the whole lab. The options map one to one:

  notebook (OpenAI Responses API)                       lab (OpenRouter)
  tools=[{"type": "web_search",                         tools=[{"type": "openrouter:web_search",
          "filters": {"allowed_domains": [...]}}]               "parameters": {"allowed_domains": [...]}}]
  user_location={"type": "approximate", ...}            "parameters": {"user_location": {...}}
"""

from typing import Any

from core import llm

MAX_RESULTS_CAP = 5


def search_tool_spec(allowed_domains: list[str] | None = None, user_location: dict | None = None,
                     max_results: int = 3) -> dict[str, Any]:
    """The `tools=[...]` entry for one web search. This is the dict attendees tune in lab 1."""
    params: dict[str, Any] = {"max_results": max(1, min(int(max_results), MAX_RESULTS_CAP))}
    if allowed_domains:
        params["allowed_domains"] = list(allowed_domains)[:8]
    if user_location:
        params["user_location"] = {"type": "approximate", **user_location}
    return {"type": "openrouter:web_search", "parameters": params}


def run_search(query: str, budget: llm.Budget, tool_spec: dict[str, Any] | None = None,
               instructions: str = "", max_tokens: int = 1200) -> dict[str, Any]:
    """
    One web search. Returns the model's grounded answer plus the cited sources,
    in the same shape as the notebooks' `oai_web_search` tool.

    `budget` is passed in (not looked up) so this can run inside graph nodes on worker threads.
    """
    budget.charge(1)
    messages = []
    if instructions:
        messages.append({"role": "system", "content": instructions})
    messages.append({"role": "user", "content": query})
    response = llm.client().chat.completions.create(
        model=llm.MODEL_SMALL,
        messages=messages,
        tools=[tool_spec or search_tool_spec()],
        max_tokens=max_tokens,
        extra_body={"reasoning": {"effort": "low"}},
    )
    message = response.choices[0].message
    annotations = getattr(message, "annotations", None) or (message.model_extra or {}).get("annotations") or []
    sources, seen = [], set()
    for ann in annotations:
        cite = getattr(ann, "url_citation", None) or (ann.get("url_citation") if isinstance(ann, dict) else None)
        if not cite:
            continue
        url = getattr(cite, "url", None) or (cite.get("url") if isinstance(cite, dict) else None)
        title = getattr(cite, "title", None) or (cite.get("title") if isinstance(cite, dict) else None)
        url = (url or "").replace("?utm_source=openai", "").replace("&utm_source=openai", "")
        if url and url not in seen:
            seen.add(url)
            sources.append({"title": title or url, "url": url})
    return {"query": query, "answer": message.content or "", "sources": sources}
