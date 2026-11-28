"""eval/run_all.py + eval/aggregate.py, fully stubbed: fake methods, fake metrics, results in tmp_path."""
import json

import pytest

from csmr import llm
from csmr.config import load_config
from csmr.pipeline import dependency, evidence
from csmr.types import Trace
from eval import aggregate, run_all

CFG = load_config()
DEV = run_all.scenario_paths("dev")


@pytest.fixture
def env(monkeypatch, tmp_path):
    calls = []

    def fake(obs, store, cfg):
        calls.append(obs.text)
        return Trace(observation={}, final_actions={m.id: "KEEP" for m in store.all()}, llm_stats={"calls": 1})

    monkeypatch.setattr(run_all, "RESULTS", tmp_path)
    monkeypatch.setattr(aggregate, "RESULTS", tmp_path)
    monkeypatch.setattr(run_all, "METHODS", {"a": fake, "b": fake})
    monkeypatch.setattr(run_all, "scenario_metrics", lambda rec, cfg: {"action_accuracy": (1, 2), "llm_calls": (1, 1)})
    return calls, tmp_path


def _go(shard="1/1"):
    return run_all.run("dev", ["a", "b"], "t", shard, CFG, [])


def test_shards_partition_scenarios_exactly():
    for n in (1, 2, 3, len(DEV) + 2):
        parts = [run_all.shard(DEV, f"{i}/{n}") for i in range(1, n + 1)]
        flat = [p for part in parts for p in part]
        assert sorted(flat) == DEV and len(flat) == len(DEV)
    with pytest.raises(ValueError):
        run_all.shard(DEV, "0/2")


def test_resume_skips_done_files(env):
    calls, tmp = env
    assert _go() == 2 * len(DEV)
    rec = json.loads(next((tmp / "raw/t/dev/a").glob("*.json")).read_text())
    assert {"final_actions", "trace", "metrics", "config_hash", "git_commit", "llm_stats", "tokens"} <= rec.keys()
    calls.clear()
    assert _go() == 0 and calls == []


def test_errors_logged_and_run_continues(env, monkeypatch):
    calls, tmp = env
    n = []

    def flaky(obs, store, cfg):  # fails on its first call only
        n.append(1)
        if len(n) == 1:
            raise RuntimeError("boom")
        return Trace(observation={})

    monkeypatch.setitem(run_all.METHODS, "a", flaky)
    assert _go() == 2 * len(DEV) - 1
    errs = [json.loads(l) for l in (tmp / "raw/t/errors.jsonl").read_text().splitlines()]
    assert len(errs) == 1 and errs[0]["method"] == "a" and "boom" in errs[0]["error"]


def test_quota_stops_shard_cleanly(env, monkeypatch):
    calls, tmp = env

    def quota(obs, store, cfg):
        raise llm.QuotaExhausted(llm.QUOTA_MSG)

    monkeypatch.setitem(run_all.METHODS, "b", quota)
    with pytest.raises(SystemExit, match="rerun the same command"):
        _go()
    assert len(list((tmp / "raw/t/dev/a").glob("*.json"))) == 1  # first scenario's "a" finished, then stopped
    assert not (tmp / "raw/t/errors.jsonl").exists()


def test_provider_is_in_config_hash(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://a.test/v1")
    h = run_all.config_hash(CFG)
    monkeypatch.setenv("LLM_BASE_URL", "https://b.test/v1")
    assert run_all.config_hash(CFG) != h  # same model on another provider = another run


def test_overlay_is_hashed_recorded_and_not_merged(env, tmp_path):
    calls, tmp = env
    ov = tmp_path / "tuned.yaml"
    ov.write_text(f"tau_d: {CFG['tau_d']}\n")  # same value as config.yaml: still a different run
    ov2 = tmp_path / "tuned2.yaml"
    ov2.write_text(f"# only a comment differs\ntau_d: {CFG['tau_d']}\n")
    h0 = run_all.config_hash(CFG)
    assert run_all.config_hash(CFG, str(ov)) != h0
    assert run_all.config_hash(CFG, str(ov2)) == run_all.config_hash(CFG, str(ov))  # parsed content, not bytes
    run_all.run("dev", ["a"], "t", "1/1", CFG, [])
    run_all.run("dev", ["b"], "t", "1/1", load_config(overlay=str(ov)), [], str(ov))
    rec = json.loads(next((tmp / "raw/t/dev/b").glob("*.json")).read_text())
    assert rec["config_overlay"] == str(ov) and rec["config_hash"] == run_all.config_hash(CFG, str(ov))
    with pytest.raises(SystemExit, match="config_hash"):
        aggregate.main(["--tag", "t", "--split", "dev"])


def test_main_passes_overlay(env, tmp_path, monkeypatch):
    ov = tmp_path / "tuned.yaml"
    ov.write_text("lambda_c: 0.25\n")
    got = []
    monkeypatch.setattr(run_all, "run", lambda *a: got.append(a) or 0)
    run_all.main(["--split", "dev", "--methods", "a", "--config-overlay", str(ov), "--set", "tau_e=0.7"])
    split, methods, tag, shard, cfg, overrides, overlay = got[0]
    assert cfg["lambda_c"] == 0.25 and cfg["tau_e"] == 0.7 and overlay == str(ov) and overrides == ["tau_e=0.7"]


def test_fitted_models_are_hashed_recorded_and_not_merged(env, tmp_path, monkeypatch):
    calls, tmp = env
    dep, ev = tmp_path / "m/dependency.json", tmp_path / "m/evidence.json"
    monkeypatch.setattr(dependency, "_MODEL_FILE", dep)
    monkeypatch.setattr(evidence, "_MODEL_FILE", ev)
    handset = run_all.config_hash(CFG)
    assert run_all.model_digests() == {"dependency": None, "evidence": None}
    dep.parent.mkdir()
    (tmp_path / "m/stray.json").write_text("{}")  # not a loaded model: no effect
    assert run_all.config_hash(CFG) == handset
    dep.write_text('{"intercept": -1.0}')
    ev.write_text('{"intercept": -2.0}')
    fit1 = run_all.config_hash(CFG)
    run_all.run("dev", ["a"], "t", "1/1", CFG, [])
    dep.write_text('{"intercept": -1.5}')  # refit
    assert run_all.config_hash(CFG) not in (handset, fit1)
    run_all.run("dev", ["b"], "t", "1/1", CFG, [])
    a, b = (json.loads(next((tmp / f"raw/t/dev/{m}").glob("*.json")).read_text()) for m in "ab")
    assert a["models"]["evidence"] == b["models"]["evidence"] and a["models"]["dependency"] != b["models"]["dependency"]
    with pytest.raises(SystemExit, match="config_hash"):
        aggregate.main(["--tag", "t", "--split", "dev"])


def test_aggregate_writes_tables_and_refuses_hash_mismatch(env):
    calls, tmp = env
    _go()
    aggregate.main(["--tag", "t", "--split", "dev"])
    main = (tmp / "t/dev/main.csv").read_text().splitlines()
    assert main[0].startswith("method,n_scenarios,action_accuracy") and len(main) == 3
    assert {"per_category.csv", "persistence.csv", "cost.csv", "summary.md"} <= {p.name for p in (tmp / "t/dev").iterdir()}

    f = next((tmp / "raw/t/dev/b").glob("*.json"))
    f.write_text(json.dumps({**json.loads(f.read_text()), "config_hash": "other"}))
    with pytest.raises(SystemExit, match="config_hash"):
        aggregate.main(["--tag", "t", "--split", "dev"])
    aggregate.main(["--tag", "t", "--split", "dev", "--force"])
