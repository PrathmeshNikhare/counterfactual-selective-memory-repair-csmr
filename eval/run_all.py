"""Run CSMR and the baselines on one split and save one raw JSON per (method, scenario) (Spec 14; TASKS E4).

Output: results/raw/<tag>/<split>/<method>/<scenario id>.json. Existing files are skipped, so a rerun resumes.
Gold is read only here (via eval.metrics), after the method has run; methods get the observation and a store only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

from baselines import BASELINES
from csmr import llm
from csmr.adapters.memory import InMemoryAdapter
from csmr.config import ROOT, load_config, load_overlay
from csmr.pipeline import dependency, evidence
from csmr.pipeline.run import run_pipeline
from csmr.scenario import load_scenario
from eval.metrics import Record, scenario_metrics

SPLITS = {"train": "data/generated/train", "val": "data/generated/val", "test": "data/generated/test",
          "dev": "data/dev", "showcase": "data/showcase", "pilot": "data/pilot/test"}
METHODS = {"csmr": run_pipeline, **BASELINES}
RESULTS = ROOT / "results"


def scenario_paths(split: str) -> list[Path]:
    paths = sorted((ROOT / SPLITS[split]).glob("*.json"))
    if not paths:
        raise SystemExit(f"no scenarios in {SPLITS[split]}")
    return paths


def shard(paths: list[Path], spec: str) -> list[Path]:
    """--shard i/n (1-based): every n-th scenario starting at the i-th, so shards 1..n partition the split."""
    i, n = map(int, spec.split("/"))
    if not 1 <= i <= n:
        raise ValueError(f"--shard must be i/n with 1 <= i <= n, got {spec!r}")
    return paths[i - 1::n]


def model_digests() -> dict[str, str | None]:
    """sha256 (16 hex) of each fitted-weights file the pipeline loads (dependency / evidence `_MODEL_FILE`),
    None when absent (= hand-set config weights). models/*.json are gitignored, so the commit does not cover them."""
    return {name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None
            for name, p in (("dependency", dependency._MODEL_FILE), ("evidence", evidence._MODEL_FILE))}


def config_hash(cfg: dict, overlay: str | None = None) -> str:
    """Effective config plus the fitted weights the pipeline loads (model_digests: fitted vs hand-set and which fit)
    plus the --config-overlay's content, so runs with different overlays never merge (even when the overlay only
    repeats config.yaml values). The `fit` block (tuning grids) and the `dataset` block (validator limits) are left
    out: they change no run, and editing them must not invalidate val traces. The default provider (LLM_BASE_URL,
    from the env, not config.yaml) is included: the same model name on another provider is another run."""
    cfg = {k: v for k, v in cfg.items() if k not in ("fit", "dataset")}
    load_dotenv(ROOT / ".env")  # does not override an --env-file loaded earlier
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode())
    h.update(b"provider:" + os.environ.get("LLM_BASE_URL", "").encode())
    if overlay:  # parsed content, so editing the overlay's comments does not change the hash
        h.update(b"overlay:" + json.dumps(load_overlay(overlay), sort_keys=True, default=str).encode())
    h.update(b"models:" + json.dumps(model_digests(), sort_keys=True).encode())
    return h.hexdigest()[:16]


def git_commit() -> str:
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_one(method: str, path: Path, cfg: dict) -> dict:
    """Run one method on a fresh store, then score it. Only observation + store reach the method."""
    sc = load_scenario(path)
    store = InMemoryAdapter(sc.memories)
    n0 = len(llm.usage_log)
    trace = METHODS[method](sc.observation, store, cfg)
    n1 = len(llm.usage_log)
    llm.reset_stats()  # from here on: the eval judge's calls, kept apart from the method's
    counts = scenario_metrics(Record(sc, trace.final_actions, trace, store), cfg)
    return {"method": method, "scenario": sc.id, "category": sc.meta.get("category"),
            "final_actions": trace.final_actions, "trace": trace.to_dict(), "metrics": counts,
            "llm_stats": trace.llm_stats, "eval_llm_stats": llm.stats(),
            "tokens": {"method": _tokens(llm.usage_log[n0:n1]), "eval": _tokens(llm.usage_log[n1:])}}


def _tokens(us: list[dict]) -> dict:
    """API requests (cache misses) and their summed token counts, per model (llm.usage_log entries)."""
    out: dict = {}
    for u in us:
        t = out.setdefault(u["model"], {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0})
        t["requests"] += 1
        t["prompt_tokens"] += u.get("prompt_tokens") or 0
        t["completion_tokens"] += u.get("completion_tokens") or 0
    return out


def _write(path: Path, obj: dict) -> None:
    """Atomic, so an interrupted run never leaves a partial file that resume would skip."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def run(split: str, methods: list[str], tag: str, shard_spec: str, cfg: dict, overrides: list[str],
        overlay: str | None = None) -> int:
    """Returns the number of new result files. Raises SystemExit (with a message) on QuotaExhausted.
    cfg must already include `overlay` (load_config(overlay=...)); it is passed here for the hash and the record."""
    out_dir, errors = RESULTS / "raw" / tag / split, RESULTS / "raw" / tag / "errors.jsonl"
    meta = {"split": split, "tag": tag, "config_hash": config_hash(cfg, overlay), "git_commit": git_commit(),
            "overrides": overrides, "config_overlay": overlay, "models": model_digests()}
    done = 0
    for path in shard(scenario_paths(split), shard_spec):  # scenario-outer: a stopped shard has all methods per scenario
        sid = load_scenario(path).id
        for method in methods:
            out = out_dir / method / f"{sid}.json"
            if out.exists():
                continue
            try:
                rec = run_one(method, path, cfg)
            except llm.QuotaExhausted as e:
                raise SystemExit(f"{e}. Shard {shard_spec} stopped at {method}/{sid} after {done} new results; "
                                 "rerun the same command to resume.")
            except Exception as e:  # one bad scenario must not stop the run
                errors.parent.mkdir(parents=True, exist_ok=True)
                with errors.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({**meta, "method": method, "scenario": sid, "error": repr(e),
                                        "traceback": traceback.format_exc()}) + "\n")
                print(f"ERROR {method}/{sid}: {e!r} (logged to {errors})", file=sys.stderr)
                continue
            _write(out, {**meta, **rec})
            done += 1
            print(f"{method}/{sid}: {rec['final_actions']}")
    return done


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", required=True, choices=list(SPLITS))
    ap.add_argument("--methods", default="all", help=f'comma list or "all" = {",".join(METHODS)}')
    ap.add_argument("--shard", default="1/1", help="i/n, 1-based")
    ap.add_argument("--env-file", help="dotenv file with LLM_API_KEY / LLM_BASE_URL (overrides .env)")
    ap.add_argument("--set", action="append", default=[], dest="overrides", metavar="KEY=VALUE")
    ap.add_argument("--config-overlay", metavar="PATH",
                    help="yaml loaded on top of config.yaml (e.g. config/tuned.yaml); --set still wins")
    ap.add_argument("--tag", default="main", help='label for the output folder, e.g. "main", "abl_nodep"')
    args = ap.parse_args(argv)
    methods = list(METHODS) if args.methods == "all" else args.methods.split(",")
    if bad := [m for m in methods if m not in METHODS]:
        ap.error(f"unknown methods {bad}; choose from {list(METHODS)}")
    if args.env_file:
        if not Path(args.env_file).is_file():
            ap.error(f"--env-file not found: {args.env_file}")
        load_dotenv(args.env_file, override=True)  # llm.py's later load_dotenv(.env) does not override
    cfg = load_config(overrides=args.overrides, overlay=args.config_overlay)
    n = run(args.split, methods, args.tag, args.shard, cfg, args.overrides, args.config_overlay)
    print(f"done: {n} new results")


if __name__ == "__main__":
    main()
