import json

import diskcache
import pytest

from csmr import llm


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "_cache", diskcache.Cache(str(tmp_path)))
    llm.reset_stats()
    replies, seen = [], []

    def _complete(model, system, prompt, json_mode, max_tokens, cfg):
        seen.append(prompt)
        return replies.pop(0)

    monkeypatch.setattr(llm, "_complete", _complete)
    return replies, seen


def test_cache_hit_after_miss(fake):
    replies, seen = fake
    replies.append("hello")
    assert llm.call("hi") == llm.call("hi") == "hello"
    assert len(seen) == 1
    assert llm.stats() == {"calls": 2, "hits": 1, "misses": 1, "prior_hits": 0, "fallbacks": {}}
    llm.reset_stats()  # a new run: the same prompt is now served from an earlier run's cache entry
    assert llm.call("hi") == "hello"
    assert llm.stats() == {"calls": 1, "hits": 1, "misses": 0, "prior_hits": 1, "fallbacks": {}}


def test_bad_json_retried_once(fake):
    replies, seen = fake
    replies += ["not json", json.dumps({"a": 1})]
    assert llm.call("q", json_mode=True) == {"a": 1}
    assert seen[1].endswith("Return valid JSON only.")


def test_bad_json_twice_raises_and_is_not_cached(fake):
    replies, _ = fake
    replies += ["x", "y"]
    with pytest.raises(json.JSONDecodeError):
        llm.call("q", json_mode=True)
    assert llm.stats()["misses"] == 1 and len(llm._cache) == 0


class BadRequestError(Exception):  # matched by class name, like RateLimitError in _complete
    pass


def test_provider_json_error_is_invalid_json_and_retried(fake, monkeypatch):
    seen = []

    def boom_then_ok(model, system, prompt, json_mode, max_tokens, cfg):
        seen.append(prompt)
        if len(seen) == 1:
            raise BadRequestError("Error code: 400 - {'code': 'json_validate_failed'}")
        return json.dumps({"a": 1})

    monkeypatch.setattr(llm, "_complete", boom_then_ok)
    assert llm.try_json("q") == {"a": 1} and len(seen) == 2 and seen[1].endswith("Return valid JSON only.")


def test_provider_json_error_twice_gives_none_and_fallback_applies(fake, monkeypatch):
    def boom(*a):
        raise BadRequestError("response_format: json_object failed")

    monkeypatch.setattr(llm, "_complete", boom)
    assert llm.try_json("q") is None
    assert llm.try_json_valid("q2", lambda o: True) is None


def test_unrelated_bad_request_still_raises(fake, monkeypatch):
    def boom(*a):
        raise BadRequestError("context length exceeded")

    monkeypatch.setattr(llm, "_complete", boom)
    with pytest.raises(BadRequestError):
        llm.try_json("q")


def test_defaults_come_from_config(fake, monkeypatch):
    from csmr.config import load_config
    got = []
    monkeypatch.setattr(llm, "_complete", lambda m, s, p, j, mt, cfg: got.append(mt) or "x")
    llm.call("p")
    assert got == [load_config()["llm"]["max_tokens"]]


class RateLimitError(Exception):  # matched by class name, like the real openai one
    def __init__(self, msg, retry_after=None):
        super().__init__(msg)
        self.response = type("R", (), {"headers": {"retry-after": retry_after} if retry_after else {}})()


def _client(errors):
    """Fake OpenAI client that raises `errors` in order, then answers 'ok'."""
    def create(**kw):
        if errors:
            raise errors.pop(0)
        return type("R", (), {"choices": [type("C", (), {"message": type("M", (), {"content": "ok"})()})()]})()
    return type("C", (), {"chat": type("H", (), {"completions": type("P", (), {"create": staticmethod(create)})()})()})()


def test_retry_after_is_honoured_and_capped(monkeypatch):
    from csmr.config import load_config
    cfg = load_config()
    sleeps = []
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    monkeypatch.setattr(llm, "_client", _client([RateLimitError("slow down", "7.5"), RateLimitError("slow down", "99999"),
                                                RateLimitError("slow down")]))
    assert llm._complete("m", None, "p", False, 8, cfg) == "ok"
    assert sleeps == [7.5, cfg["llm"]["max_retry_wait_s"], cfg["llm"]["backoff_base_s"] * 2**2]


def test_daily_quota_raises_clear_error_without_retrying(monkeypatch):
    from csmr.config import load_config
    errs = [RateLimitError("Rate limit reached ... on tokens per day (TPD): Limit 200000, Used 199578", "239")]
    monkeypatch.setattr(llm.time, "sleep", lambda s: pytest.fail("must not wait on a daily quota"))
    monkeypatch.setattr(llm, "_client", _client(errs))
    with pytest.raises(llm.QuotaExhausted, match="Daily LLM quota exhausted - resume later; cached calls are kept"):
        llm._complete("m", None, "p", False, 8, load_config())


def test_endpoint_model_gets_own_client_params_and_pacing(monkeypatch):
    from csmr.config import load_config
    cfg = load_config()
    cfg["llm"]["endpoints"] = {"g": {"base_url": "https://x.test/v1", "key_env": "G_KEY", "min_interval_s": 5,
                                     "params": {"reasoning_effort": "low"}}}
    monkeypatch.setenv("G_KEY", "k")
    made, seen, sleeps = [], [], []

    class FakeOpenAI:
        def __init__(self, api_key, base_url):
            made.append((api_key, base_url))
            self.chat = type("H", (), {"completions": type("P", (), {"create": staticmethod(
                lambda **kw: seen.append(kw) or _client([]).chat.completions.create())})()})()

    import openai
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(llm, "_ep_clients", {})
    monkeypatch.setattr(llm, "_last_request", {})
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    assert llm._complete("g", None, "p", False, 8, cfg) == "ok" and llm._complete("g", None, "q", False, 8, cfg) == "ok"
    assert made == [("k", "https://x.test/v1")]  # one client, reused
    assert seen[0]["reasoning_effort"] == "low" and len(sleeps) == 1 and 4 < sleeps[0] <= 5


def test_endpoint_params_change_the_cache_key(fake, monkeypatch):
    from csmr.config import load_config
    cfg = load_config()
    fake[0].extend(["a", "b"])
    llm.call("p", model="g", cfg=cfg)
    cfg["llm"]["endpoints"] = {"g": {"base_url": "u", "key_env": "K", "params": {"reasoning_effort": "low"}}}
    llm.call("p", model="g", cfg=cfg)
    assert llm.stats()["misses"] == 2


def test_cache_key_covers_destination_and_every_request_param(fake, monkeypatch):
    import copy
    from csmr.config import load_config
    base = load_config()
    base["llm"]["endpoints"] = {}
    monkeypatch.setenv("LLM_BASE_URL", "https://a.test/v1")
    fake[0].extend("abcdefgh")
    llm.call("p", model="g", cfg=base)
    llm.call("p", model="g", cfg=base)                     # identical request: hit
    monkeypatch.setenv("LLM_BASE_URL", "https://b.test/v1")
    llm.call("p", model="g", cfg=base)                     # default provider changed
    llm.call("p", model="g", max_tokens=99, cfg=base)      # max_tokens
    hot = copy.deepcopy(base)
    hot["llm"]["temperature"] = 0.7
    llm.call("p", model="g", cfg=hot)                      # temperature
    routed = copy.deepcopy(base)
    routed["llm"]["endpoints"] = {"g": {"params": {"extra_body": {"provider": {"order": ["groq"]}}}}}
    llm.call("p", model="g", cfg=routed)                   # provider routing
    routed["llm"]["endpoints"]["g"]["params"]["extra_body"]["provider"]["order"] = ["deepinfra"]
    llm.call("p", model="g", cfg=routed)
    own = copy.deepcopy(base)
    own["llm"]["endpoints"] = {"g": {"base_url": "https://c.test/v1", "key_env": "K"}}
    llm.call("p", model="g", cfg=own)                      # endpoint base_url
    assert llm.stats()["hits"] == 1 and llm.stats()["misses"] == 7


def test_overloaded_503_is_retried(monkeypatch):
    from csmr.config import load_config

    class InternalServerError(Exception):
        response = None
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setattr(llm, "_client", _client([InternalServerError("503 high demand")]))
    assert llm._complete("m", None, "p", False, 8, load_config()) == "ok"


def test_overload_retries_then_clean_stop(monkeypatch):
    from csmr.config import load_config

    class InternalServerError(Exception):
        response = None
    cfg = load_config()
    cfg["llm"]["endpoints"] = {"m": {"overload_retries": 2}}
    sleeps = []
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    monkeypatch.setattr(llm, "_client", _client([InternalServerError("503")] * 3))
    with pytest.raises(llm.ProviderOverloaded, match="after 2 retries"):
        llm._complete("m", None, "p", False, 8, cfg)
    assert len(sleeps) == 2


def test_endpoint_without_base_url_uses_default_client_and_logs_usage(monkeypatch):
    from csmr.config import load_config
    cfg = load_config()
    cfg["llm"]["endpoints"] = {"v": {"params": {"reasoning_effort": "low"}}}
    seen = []
    usage = type("U", (), {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                           "completion_tokens_details": type("D", (), {"reasoning_tokens": 3})()})()

    def create(**kw):
        seen.append(kw)
        r = _client([]).chat.completions.create()
        r.usage = usage
        return r
    monkeypatch.setattr(llm, "_client", type("C", (), {"chat": type("H", (), {"completions": type(
        "P", (), {"create": staticmethod(create)})()})()})())
    monkeypatch.setattr(llm, "usage_log", [])
    assert llm._complete("v", None, "p", False, 8, cfg) == "ok"
    assert seen[0]["reasoning_effort"] == "low"
    assert llm.usage_log == [{"model": "v", "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                              "cost": None, "reasoning_tokens": 3,
                              "provider": None}]


def test_budget_guard_refuses_once_key_spend_reaches_budget(monkeypatch):
    from csmr.config import load_config
    cfg = load_config()
    ep = {"base_url": "https://or.test/api/v1", "key_env": "K", "budget_usd": 1.0}
    cfg["llm"]["endpoints"] = {"m": ep}
    reads = []

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"data": {"usage": 0.9}}'
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout: reads.append(req.full_url) or Resp())
    monkeypatch.setattr(llm, "_spend", {})
    usage = type("U", (), {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "cost": 0.15})()

    def create(**kw):
        r = _client([]).chat.completions.create()
        r.usage = usage
        return r
    client = type("C", (), {"api_key": "k", "chat": type("H", (), {"completions": type(
        "P", (), {"create": staticmethod(create)})()})()})()
    monkeypatch.setattr(llm, "_get_client", lambda ep: client)
    assert llm._complete("m", None, "p", False, 8, cfg) == "ok"  # 0.90 spent < 1.0
    with pytest.raises(llm.BudgetExhausted):                       # 0.90 + 0.15 local >= 1.0, no new /key read
        llm._complete("m", None, "q", False, 8, cfg)
    assert reads == ["https://or.test/api/v1/key"]


def test_budget_guard_keeps_local_spend_when_key_read_lags(monkeypatch):
    """/key reported 0.0068 while 0.0091 had been spent (lag seen on OpenRouter): the re-read must not drop it."""
    from csmr.config import load_config
    cfg = load_config()
    cfg["llm"]["budget_check_s"] = 0  # re-read /key before every request
    ep = {"base_url": "https://or.test/api/v1", "key_env": "K", "budget_usd": 1.0}
    reported = iter([b'{"data": {"usage": 0.5}}'] * 3)  # /key never catches up in this test

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return next(reported)
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout: Resp())
    monkeypatch.setattr(llm, "_spend", {})
    client = type("C", (), {"api_key": "k"})()
    llm._check_budget(ep, client, cfg["llm"])                      # read 0.5
    llm._spend[ep["base_url"]]["local"] += 0.3                     # a response costing 0.3; /key still says 0.5
    llm._check_budget(ep, client, cfg["llm"])                      # lagging read: estimate stays 0.8, not 0.5
    assert llm._spend[ep["base_url"]]["key_usage"] == pytest.approx(0.8)
    llm._spend[ep["base_url"]]["local"] += 0.25
    with pytest.raises(llm.BudgetExhausted):                       # 1.05 spent, /key still says 0.5
        llm._check_budget(ep, client, cfg["llm"])
