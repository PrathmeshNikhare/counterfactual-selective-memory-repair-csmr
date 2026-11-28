"""LLM cost per method (paper cost table): API requests and tokens per scenario, from cache misses only.

  python eval/measure_cost.py --split pilot --shard 1/3 --tag pilot      # measure, then print the table
  python eval/measure_cost.py --split pilot --tag pilot --report          # table only, from saved files

Order matters, as in a real run: Phases A-C (= fit train's per-scenario work) run first on every scenario, all cache
misses -> results/raw/<tag>/phase_ac.json; then eval/run_all.py runs every method (scenario-outer), so A-C is a cache
hit for CSMR and the baselines and each method's numbers are what it adds on top. The "eval" columns are the QA
judge's calls (eval/metrics.py). A scenario's full cost = A-C + every method + eval. Gold is read only by fit's
extract_rows (labels) and the metrics, after the methods have run."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from csmr import llm
from csmr.config import load_config
from csmr.scenario import load_scenario
from eval import fit, run_all

COLS = ("requests", "prompt_tokens", "completion_tokens")


def measure_phase_ac(paths: list[Path], out: Path, cfg: dict) -> None:
    """Phases A-C on each scenario not yet in `out`; records calls and tokens (per model) per scenario."""
    ac = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for p in paths:
        sc = load_scenario(p)
        if sc.id in ac:
            continue
        n0 = len(llm.usage_log)
        llm.reset_stats()
        try:
            fit.extract_rows(sc, cfg)
        except llm.QuotaExhausted as e:
            raise SystemExit(f"{e}. Stopped at A-C/{sc.id}; rerun the same command to resume.")
        ac[sc.id] = {"calls": llm.stats()["calls"], "tokens": run_all._tokens(llm.usage_log[n0:])}
        out.parent.mkdir(parents=True, exist_ok=True)
        run_all._write(out, ac)
        print(f"A-C {sc.id}: {ac[sc.id]}", flush=True)


def _flat(tokens: dict) -> dict:
    """Sum a run_all `_tokens` dict over models."""
    return {c: sum(t[c] for t in tokens.values()) for c in COLS}


def report(tag: str, split: str) -> pd.DataFrame:
    """Mean per scenario, per method: calls, then method and eval requests / tokens. First row: Phases A-C."""
    base = run_all.RESULTS / "raw" / tag
    ac = json.loads((base / "phase_ac.json").read_text(encoding="utf-8"))
    rows = [{"method": "phase_a_c", "scenario": s, "calls": v["calls"], **_flat(v["tokens"])} for s, v in ac.items()]
    for f in sorted((base / split).glob("*/*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        m, e = _flat(r["tokens"]["method"]), _flat(r["tokens"]["eval"])
        rows.append({"method": r["method"], "scenario": r["scenario"], "calls": r["llm_stats"].get("calls", 0), **m,
                     **{f"eval_{c}": e[c] for c in COLS}, "eval_calls": r["eval_llm_stats"]["calls"]})
    df = pd.DataFrame(rows).fillna(0)
    order = {m: i for i, m in enumerate(["phase_a_c", *run_all.METHODS])}
    out = df.drop(columns="scenario").groupby("method").mean().round(1)
    out.insert(0, "scenarios", df.groupby("method").size())
    return out.sort_index(key=lambda ix: ix.map(order))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=list(run_all.SPLITS))
    ap.add_argument("--shard", default="1/1", help="i/n, 1-based")
    ap.add_argument("--tag", required=True, help="results/raw/<tag>; use a tag of its own (the run must be uncached)")
    ap.add_argument("--set", action="append", default=[], dest="overrides", metavar="KEY=VALUE")
    ap.add_argument("--report", action="store_true", help="only print the table from saved files")
    args = ap.parse_args(argv)
    if not args.report:
        cfg = load_config(overrides=args.overrides)
        paths = run_all.shard(run_all.scenario_paths(args.split), args.shard)
        measure_phase_ac(paths, run_all.RESULTS / "raw" / args.tag / "phase_ac.json", cfg)
        run_all.run(args.split, list(run_all.METHODS), args.tag, args.shard, cfg, args.overrides)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(report(args.tag, args.split))


if __name__ == "__main__":
    main()
