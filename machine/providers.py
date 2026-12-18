"""AI providers.

The brain speaks one dialect: Anthropic-style messages and tool calls. This module lets other
companies' models plug into that dialect. Right now that means OpenAI (the ChatGPT API), through
its Responses API, which OpenAI recommends for new projects and which supports tool calling on
all of its current models.

Reasoning models spend output tokens thinking before they answer, so requests leave extra room.
Between tool calls the model's own output items (including its reasoning items) are passed back
unchanged, as OpenAI's function-calling guide requires.
"""
from __future__ import annotations

import json
import os
import re

MIN_OPENAI_OUTPUT_TOKENS = 4096
_CHAT_MODEL_PREFIXES = ("gpt", "o1", "o3", "o4", "o5", "chatgpt")
_SKIP_MODEL_WORDS = ("audio", "realtime", "transcribe", "tts", "image", "embedding",
                     "moderation", "whisper", "dall", "sora")
SOURCES_MARKER = "\n\nSources:\n"
MAX_SOURCES = 8


def strip_sources(text: str) -> str:
    """Drop the 'Sources:' list that web search appends (it is shown on screen, never spoken or stored)."""
    return text.split(SOURCES_MARKER)[0]


# ---- small helpers that read both dicts and SDK objects -------------------------------
def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _dump(item) -> dict:
    if isinstance(item, dict):
        return item
    if hasattr(item, "model_dump"):
        return item.model_dump(exclude_none=True)
    return dict(vars(item))


# ---- the dialect the brain expects ------------------------------------------------------
class TextBlock:
    type = "text"

    def __init__(self, text: str):
        self.text = text


class ToolUseBlock:
    type = "tool_use"

    def __init__(self, id: str, name: str, input: dict):
        self.id, self.name, self.input = id, name, input


class BlockList(list):
    """A reply's content blocks, plus the provider's raw output items to hand back next turn."""

    def __init__(self, blocks=(), raw=None):
        super().__init__(blocks)
        self.raw = list(raw or [])


class Reply:
    def __init__(self, stop_reason: str, content: BlockList, usage: dict | None = None):
        self.stop_reason, self.content = stop_reason, content
        self.usage = usage or {}       # {"input": n, "output": n, "searches": n}


# ---- OpenAI Responses API <-> brain dialect ---------------------------------------------
def convert_tool(tool: dict) -> dict:
    """Anthropic-style tool schema -> a flat Responses API function tool."""
    params = dict(tool.get("input_schema") or {"type": "object", "properties": {}})
    if not params.get("required"):
        params.pop("required", None)
    return {"type": "function", "name": tool["name"], "description": tool.get("description", ""),
            "parameters": params, "strict": False}


def to_input(messages: list[dict]) -> list[dict]:
    items: list[dict] = []
    for m in messages:
        role, content = m["role"], m["content"]
        if isinstance(content, str):
            items.append({"role": role, "content": content})
        elif isinstance(content, BlockList):
            items.extend(content.raw)          # the model's own output, reasoning items included
        else:
            for block in content:
                kind = _get(block, "type")
                if kind == "tool_result":
                    items.append({"type": "function_call_output", "call_id": _get(block, "tool_use_id"),
                                  "output": str(_get(block, "content", ""))})
                elif kind == "tool_use":
                    items.append({"type": "function_call", "call_id": _get(block, "id"),
                                  "name": _get(block, "name"),
                                  "arguments": json.dumps(_get(block, "input") or {})})
                elif kind == "image":
                    src = _get(block, "source") or {}
                    url = f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
                    items.append({"role": role, "content": [{"type": "input_image", "image_url": url}]})
                elif kind == "text":
                    items.append({"role": role, "content": _get(block, "text", "")})
    return items


def _citations(raw: list[dict]) -> list[tuple[str, str]]:
    """(url, title) pairs cited by the model's web search answer, without duplicates."""
    found: dict[str, str] = {}
    for item in raw:
        if item.get("type") != "message":
            continue
        for part in item.get("content") or []:
            for note in part.get("annotations") or []:
                url = note.get("url")
                if note.get("type") == "url_citation" and url:
                    found.setdefault(url, note.get("title") or url)
    return list(found.items())[:MAX_SOURCES]


def parse_response(resp) -> Reply:
    raw = [_dump(i) for i in (_get(resp, "output") or [])]
    blocks: list = []
    for item in raw:
        kind = item.get("type")
        if kind == "message":
            for part in item.get("content") or []:
                if part.get("type") == "output_text":
                    blocks.append(TextBlock(part.get("text", "")))
                elif part.get("type") == "refusal":
                    blocks.append(TextBlock(part.get("refusal", "")))
        elif kind == "function_call":
            try:
                args = json.loads(item.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            blocks.append(ToolUseBlock(item.get("call_id"), item.get("name"),
                                       args if isinstance(args, dict) else {}))
    if not blocks and _get(resp, "status") == "incomplete":
        blocks.append(TextBlock(
            "(The model ran out of output tokens before it could answer. Raise MACHINE_MAX_TOKENS "
            "in .env, or set MACHINE_OPENAI_REASONING=low.)"))
    sources = _citations(raw)
    texts = [b for b in blocks if b.type == "text"]
    if sources and texts:
        texts[-1].text += SOURCES_MARKER + "\n".join(f"- {title} - {url}" for url, title in sources)
    has_call = any(b.type == "tool_use" for b in blocks)
    u = _get(resp, "usage")
    usage = {"input": int(_get(u, "input_tokens", 0) or 0), "output": int(_get(u, "output_tokens", 0) or 0),
             "searches": sum(1 for i in raw if i.get("type") == "web_search_call")} if u is not None else {}
    return Reply("tool_use" if has_call else "end_turn", BlockList(blocks, raw), usage)


class _Messages:
    def __init__(self, owner):
        self._owner = owner

    def create(self, **kwargs):
        return self._owner._create(**kwargs)


class OpenAIAdapter:
    """Looks like the Anthropic client (client.messages.create) but talks to OpenAI."""

    def __init__(self, client, reasoning: str | None = None, web_search: bool = False,
                 max_searches: int = 3):
        self.client, self.reasoning = client, reasoning
        self.web_search, self.max_searches = web_search, max_searches
        self.last_image_usage = None
        self.messages = _Messages(self)

    def _create(self, model, max_tokens, system, messages, tools=None, **_ignored):
        kwargs = {"model": model, "instructions": system, "input": to_input(messages),
                  "max_output_tokens": max(int(max_tokens), MIN_OPENAI_OUTPUT_TOKENS)}
        if tools:
            kwargs["tools"] = [convert_tool(t) for t in tools]
            if self.web_search:          # OpenAI's built-in search; the model decides when to use it
                kwargs["tools"].append({"type": "web_search"})
                kwargs["max_tool_calls"] = max(1, int(self.max_searches))
        if self.reasoning:
            kwargs["reasoning"] = {"effort": self.reasoning}
        return parse_response(self.client.responses.create(**kwargs))

    def generate_image(self, model: str, prompt: str, size: str = "auto", quality: str = "auto") -> bytes:
        """Create one image with the Image API and return PNG bytes."""
        import base64
        kwargs = {"model": model, "prompt": prompt, "n": 1}
        if size and size != "auto":
            kwargs["size"] = size
        if quality:
            kwargs["quality"] = quality
        resp = self.client.images.generate(**kwargs)
        u = _get(resp, "usage")
        self.last_image_usage = _dump(u) if u is not None else None
        item = (_get(resp, "data") or [None])[0]
        b64 = _get(item, "b64_json") if item is not None else None
        if b64:
            return base64.b64decode(b64)
        url = _get(item, "url") if item is not None else None
        if url:
            import urllib.request
            with urllib.request.urlopen(url, timeout=60) as fh:     # noqa: S310 (URL comes from OpenAI)
                return fh.read()
        raise RuntimeError("The image service returned no image.")

    def list_models(self) -> list[str]:
        ids = [getattr(m, "id", None) or _get(m, "id") for m in self.client.models.list()]
        keep = [i for i in ids if i and i.startswith(_CHAT_MODEL_PREFIXES)
                and not any(w in i for w in _SKIP_MODEL_WORDS)]
        return sorted(set(keep))


# ---- choosing and building a provider ---------------------------------------------------

# ---- a local model (Ollama, LM Studio) through the Chat Completions API -------------------
_THINK = re.compile(r"<think>.*?</think>", re.S)


def to_chat_messages(system: str, messages: list[dict]) -> list[dict]:
    """Brain dialect -> Chat Completions messages (tool calls and tool results included)."""
    out: list[dict] = [{"role": "system", "content": system}]
    for m in messages:
        role, content = m["role"], m["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        text, calls, parts, results = [], [], [], []
        for block in content:
            kind = _get(block, "type")
            if kind == "text":
                text.append(_get(block, "text", ""))
                parts.append({"type": "text", "text": _get(block, "text", "")})
            elif kind == "tool_use":
                calls.append({"id": _get(block, "id"), "type": "function", "function": {
                    "name": _get(block, "name"), "arguments": json.dumps(_get(block, "input") or {})}})
            elif kind == "tool_result":
                results.append({"role": "tool", "tool_call_id": _get(block, "tool_use_id"),
                                "content": str(_get(block, "content", ""))})
            elif kind == "image":
                src = _get(block, "source") or {}
                parts.append({"type": "image_url", "image_url": {
                    "url": f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"}})
        if results:
            out.extend(results)
        elif role == "assistant":
            msg = {"role": "assistant", "content": "".join(text) or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        elif any(p["type"] == "image_url" for p in parts):
            out.append({"role": role, "content": parts})
        else:
            out.append({"role": role, "content": "".join(text)})
    return out


class LocalAdapter:
    """Looks like the Anthropic client but talks to a local OpenAI-compatible server (Ollama, LM Studio)."""

    def __init__(self, client):
        self.client = client
        self.tools_ok = True            # turned off for the session if the model refuses tools
        self.messages = _Messages(self)

    def _create(self, model, max_tokens, system, messages, tools=None, **_ignored):
        kwargs = {"model": model, "messages": to_chat_messages(system, messages), "max_tokens": int(max_tokens)}
        if tools and self.tools_ok:
            kwargs["tools"] = [{"type": "function", "function": {
                "name": t["name"], "description": t.get("description", ""),
                "parameters": t.get("input_schema") or {"type": "object", "properties": {}}}} for t in tools]
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            if "tools" in kwargs and "tool" in str(exc).lower() and "support" in str(exc).lower():
                self.tools_ok = False   # this model cannot call tools: carry on as plain chat
                kwargs.pop("tools")
                resp = self.client.chat.completions.create(**kwargs)
            else:
                raise
        msg = _get(_get(resp, "choices")[0], "message")
        blocks: list = []
        text = _THINK.sub("", _get(msg, "content") or "").strip()
        if text:
            blocks.append(TextBlock(text))
        calls = _get(msg, "tool_calls") or []
        for call in calls:
            fn = _get(call, "function")
            try:
                args = json.loads(_get(fn, "arguments") or "{}")
            except (TypeError, ValueError):
                args = {}
            blocks.append(ToolUseBlock(_get(call, "id") or f"call_{len(blocks)}", _get(fn, "name"),
                                       args if isinstance(args, dict) else {}))
        u = _get(resp, "usage")
        usage = {"input": int(_get(u, "prompt_tokens", 0) or 0), "output": int(_get(u, "completion_tokens", 0) or 0),
                 "searches": 0} if u is not None else {}
        return Reply("tool_use" if calls else "end_turn", BlockList(blocks), usage)

    def list_models(self) -> list[str]:
        return sorted(_get(m, "id") for m in self.client.models.list())


def resolve_provider(cfg) -> str | None:
    """'anthropic', 'openai', 'local', or None when no usable key exists for the chosen provider."""
    choice = (getattr(cfg, "provider", "auto") or "auto").lower()
    if choice == "local":
        return "local"
    if choice == "anthropic":
        return "anthropic" if cfg.api_key else None
    if choice == "openai":
        return "openai" if getattr(cfg, "openai_api_key", "") else None
    if cfg.api_key:
        return "anthropic"
    if getattr(cfg, "openai_api_key", ""):
        return "openai"
    return None


def make_client(provider: str, cfg):
    """Return (client, model_name). Imports the vendor SDK only when it is actually needed."""
    if provider == "anthropic":
        import anthropic
        # A stray ANTHROPIC_AUTH_TOKEN or ANTHROPIC_BASE_URL on the PC (left by another tool) would
        # otherwise hijack the request and cause 401 errors, so the key and URL are set explicitly.
        os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
        return anthropic.Anthropic(api_key=cfg.api_key, base_url=cfg.base_url), cfg.model
    if provider == "openai":
        import openai
        client = openai.OpenAI(api_key=cfg.openai_api_key, base_url=cfg.openai_base_url)
        adapter = OpenAIAdapter(client, cfg.openai_reasoning or None,
                                web_search=getattr(cfg, "web_search", True),
                                max_searches=getattr(cfg, "max_searches", 3))
        return adapter, cfg.openai_model
    if provider == "local":
        import openai                       # the same package talks to Ollama / LM Studio
        client = openai.OpenAI(api_key="local", base_url=cfg.local_url, timeout=300)
        return LocalAdapter(client), cfg.local_model
    raise ValueError(f"unknown provider {provider!r}; choose anthropic, openai or local")
