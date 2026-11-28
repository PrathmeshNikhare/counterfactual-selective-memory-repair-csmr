"""eval/measure_cost.py report: per-method means from saved raw files (no LLM)."""
import json

from eval import measure_cost, run_all


def test_report_means_per_method(monkeypatch, tmp_path):
    monkeypatch.setattr(run_all, "RESULTS", tmp_path)
    base = tmp_path / "raw" / "t"
    tok = {"m": {"requests": 2, "prompt_tokens": 100, "completion_tokens": 10}}
    (base / "s").mkdir(parents=True)
    (base / "phase_ac.json").write_text(json.dumps({"x": {"calls": 3, "tokens": tok}, "y": {"calls": 1, "tokens": {}}}))
    for sid, n in (("x", 1), ("y", 3)):
        (base / "s" / "csmr").mkdir(exist_ok=True)
        (base / "s" / "csmr" / f"{sid}.json").write_text(json.dumps({
            "method": "csmr", "scenario": sid, "llm_stats": {"calls": n}, "eval_llm_stats": {"calls": 4},
            "tokens": {"method": {"m": {"requests": n, "prompt_tokens": 10 * n, "completion_tokens": n}},
                       "eval": {}}}))
    df = measure_cost.report("t", "s")
    assert list(df.index) == ["phase_a_c", "csmr"]
    assert df.loc["phase_a_c", "requests"] == 1 and df.loc["phase_a_c", "prompt_tokens"] == 50  # {} counts as 0
    assert df.loc["csmr", "requests"] == 2 and df.loc["csmr", "prompt_tokens"] == 20
    assert df.loc["csmr", "eval_requests"] == 0 and df.loc["csmr", "scenarios"] == 2
