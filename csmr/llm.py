"""Cached LLM wrapper (CLAUDE.md rule 5; Spec 1.2). Every LLM call in the repo goes through `call`."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time

import diskcache
from dotenv import load_dotenv

from csmr.config import ROOT, load_config

_stats = {"calls": 0, "hits": 0, "misses": 0, "prior_hits": 0}
_run_keys: set[str] = set()  # keys computed since reset_stats(); a hit on any other key (prior_hits) is an earlier run's
_fallbacks: dict[str, int] = {}  # malformed-LLM-output fallbacks by kind, reported in the trace
log = logging.getLogger(__name__)
_cache: diskcache.Cache | None = None
_client = None  # default endpoint (LLM_BASE_URL)
_ep_clients: dict = {}  # (base_url, key_env) -> client, for models listed in llm.endpoints
_last_request: dict[str, float] = {}  # model -> monotonic time of its last request (llm.endpoints min_interval_s)
usage_log: list[dict] = []  # one entry per API response: model + token counts (callers slice it to attribute usage)
_JSON_NUDGE = "Return valid JSON only."
_SHAPE_NUDGE = "\nReturn exactly the JSON object described above."  # changes the prompt so the disk cache is not hit again


def stats() -> dict:
    return {**_stats, "fallbacks": dict(_fallbacks)}


def reset_stats() -> None:
    for k in _stats:
        _stats[k] = 0
    _run_keys.clear()
    _fallbacks.clear()


def fallback(kind: str, detail: str = "") -> None:
    """Record that a malformed LLM response was replaced by a safe default (counted in Trace.llm_stats)."""
    _fallbacks[kind] = _fallbacks.get(kind, 0) + 1
    log.warning("LLM fallback [%s] %s", kind, detail)


def _get_cache(cfg: dict) -> diskcache.Cache:
    global _cache
    if _cache is None:  # process-wide: cache_dir is read once, on first use
        _cache = diskcache.Cache(str(ROOT / cfg["llm"]["cache_dir"]))
    return _cache


class QuotaExhausted(RuntimeError):
    """The provider's daily token/request quota is gone; retrying now is pointless."""


QUOTA_MSG = "Daily LLM quota exhausted - resume later; cached calls are kept"


def _retry_wait(e: Exception, attempt: int, cfg: dict) -> float:
    """Provider's Retry-After (seconds), capped at max_retry_wait_s; else exponential backoff."""
    try:
        return min(float(e.response.headers["retry-after"]), cfg["max_retry_wait_s"])
    except (AttributeError, KeyError, TypeError, ValueError):  # no/odd header (e.g. an HTTP date)
        return cfg["backoff_base_s"] * 2**attempt


def _get_client(ep: dict | None):
    """Default client from LLM_API_KEY / LLM_BASE_URL, or one per configured endpoint (llm.endpoints[model]); an
    endpoint entry without base_url only adds params / pacing and uses the default client."""
    global _client
    from openai import OpenAI

    load_dotenv(ROOT / ".env")
    if ep is None or "base_url" not in ep:
        if _client is None:
            _client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ.get("LLM_BASE_URL"))
        return _client
    key = (ep["base_url"], ep["key_env"])
    if key not in _ep_clients:
        _ep_clients[key] = OpenAI(api_key=os.environ[ep["key_env"]], base_url=ep["base_url"])
    return _ep_clients[key]


def _pace(model: str, min_interval_s: float) -> None:
    """Keep at least min_interval_s between requests to one model (providers with a low requests-per-minute cap)."""
    wait = _last_request.get(model, -1e9) + min_interval_s - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_request[model] = time.monotonic()


def _complete(model: str, system: str | None, prompt: str, json_mode: bool, max_tokens: int, cfg: dict) -> str:
    """The only function that touches the API (tests stub this)."""
    cfg = cfg["llm"]
    ep = cfg["endpoints"].get(model)
    client = _get_client(ep)
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    kw = {"response_format": {"type": "json_object"}} if json_mode else {}
    kw |= ep.get("params", {}) if ep else {}
    for attempt in range(cfg["max_retries"] + 1):
        try:
            _pace(model, ep.get("min_interval_s", 0) if ep else 0)
            r = client.chat.completions.create(
                model=model, messages=messages, temperature=cfg["temperature"], max_tokens=max_tokens, **kw
            )
            u = getattr(r, "usage", None)
            usage_log.append({"model": model, **{k: getattr(u, k, None) for k in
                                                 ("prompt_tokens", "completion_tokens", "total_tokens")}})
            return r.choices[0].message.content or ""
        except Exception as e:  # back off on rate limits and provider overload (503 -> InternalServerError)
            if type(e).__name__ not in ("RateLimitError", "InternalServerError"):
                raise
            if any(re.search(p, str(e), re.I) for p in cfg["quota_patterns"]):
                raise QuotaExhausted(f"{QUOTA_MSG} [{model}: {str(e)[:700]}]") from e
            if attempt == cfg["max_retries"]:
                raise
            time.sleep(_retry_wait(e, attempt, cfg))


def _json_mode_error(e: Exception) -> bool:
    """Provider-side JSON-mode rejection (e.g. Groq 400 json_validate_failed): same as invalid JSON."""
    return type(e).__name__ == "BadRequestError" and "json" in str(e).lower()


def _complete_json(model: str, system: str | None, prompt: str, max_tokens: int, cfg: dict) -> dict:
    try:
        return json.loads(_complete(model, system, prompt, True, max_tokens, cfg))
    except Exception as e:
        if _json_mode_error(e):
            raise json.JSONDecodeError(str(e), "", 0) from e
        raise


def call(prompt: str, *, system: str | None = None, json_mode: bool = False, model: str | None = None,
         max_tokens: int | None = None, cfg: dict | None = None) -> str | dict:
    cfg = cfg or load_config()
    model = model or cfg["llm"]["model"]
    max_tokens = max_tokens or cfg["llm"]["max_tokens"]
    params = (cfg["llm"]["endpoints"].get(model) or {}).get("params")  # e.g. reasoning_effort: part of the request
    key = hashlib.sha256(json.dumps([model, system, prompt, json_mode] + ([params] if params else []),
                                    sort_keys=True).encode()).hexdigest()
    cache = _get_cache(cfg)
    _stats["calls"] += 1
    if key in cache:
        _stats["hits"] += 1
        _stats["prior_hits"] += key not in _run_keys
        return cache[key]
    _stats["misses"] += 1
    _run_keys.add(key)
    if json_mode:
        try:
            out = _complete_json(model, system, prompt, max_tokens, cfg)
        except json.JSONDecodeError:
            out = _complete_json(model, system, f"{prompt}\n\n{_JSON_NUDGE}", max_tokens, cfg)
    else:
        out = _complete(model, system, prompt, False, max_tokens, cfg)
    cache[key] = out  # only successes are cached
    return out


def try_json(prompt: str, **kw) -> dict | None:
    """`call(json_mode=True)` that returns None instead of raising on undecodable or non-object JSON."""
    try:
        out = call(prompt, json_mode=True, **kw)
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) else None


def try_json_valid(prompt: str, ok, **kw) -> dict | None:
    """`try_json` that also requires ok(out); retries once with a changed prompt, then returns None (caller falls back)."""
    for p in (prompt, prompt + _SHAPE_NUDGE):
        out = try_json(p, **kw)
        if out is not None and ok(out):
            return out
    return None
