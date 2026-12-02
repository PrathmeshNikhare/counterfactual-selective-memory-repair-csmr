"""Screen a candidate generator model before choosing the dataset's ONE generator (docs/DATASET_NOTE.md).

  python eval/screen_generators.py --model z-ai/glm-5.3-flash --out data/pilot4/glm-5.3-flash \\
      --families two_hop__health_habit,temporary_change__pet,conflicting_source__job
  python eval/screen_generators.py --model deepseek/deepseek-v4-flash --reasoning '{"enabled": true}' \\
      --out data/pilot4/deepseek-v4-flash-reasoning --families ...
  python eval/screen_generators.py --out data/pilot4/glm-5.3-flash --review-only

Runs eval/generate_dataset.run unchanged (code checks + validator, same prompts, same config) with
dataset.generator_model = --model, on --per-family scenarios of each family, into its own --out folder (never
data/generated). The model needs an llm.endpoints entry; --reasoning replaces that entry's
params.extra_body.reasoning for this run only (the cache key covers it). Then writes <out>/review.md: acceptance,
rejection reasons, drops, cost, projected cost of the full dataset, every accepted scenario in full and every failed
scenario's reasons. Resumable like the generator (finished scenarios are skipped, LLM calls are cached)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csmr import llm
from csmr.config import ROOT, load_config
from eval import generate_dataset as gd

ORDER = {"root": 0, "dependent": 1, "hard_negative": 2, "generated_hard_negative": 3, "filler": 4}


def screen_config(model: str, reasoning: dict | None, overrides: list[str]) -> dict:
    cfg = load_config(overrides=overrides)
    if model not in cfg["llm"]["endpoints"]:
        raise SystemExit(f"{model!r} has no llm.endpoints entry in config.yaml")
    cfg["dataset"]["generator_model"] = model
    if reasoning is not None:
        params = cfg["llm"]["endpoints"][model].setdefault("params", {})
        params.setdefault("extra_body", {})["reasoning"] = reasoning
    return cfg


def _logs(out: Path) -> dict[str, list[dict]]:
    return {p.stem: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x]
            for p in sorted((out / "log").glob("*.jsonl")) if p.name != "requests.jsonl"}


def projection(summ: dict, total: int) -> dict:
    """Projected $ for `total` scenarios: per accepted scenario (failed jobs' spend included) and per job."""
    cost = summ["requests"]["generate"]["cost_usd"] + summ["requests"]["validate"]["cost_usd"]
    return {"cost_usd": round(cost, 4),
            "per_accepted": round(cost / summ["accepted"], 4) if summ["accepted"] else None,
            "full_dataset_per_accepted": round(cost / summ["accepted"] * total, 2) if summ["accepted"] else None,
            "full_dataset_per_job": round(cost / summ["scenarios"] * total, 2) if summ["scenarios"] else None}


def render_review(out: Path, cfg: dict) -> str:
    _, fams, _ = gd.load_seeds(ROOT / "data/seeds")
    summ, logs = gd.summarize(out), _logs(out)
    total = sum(cfg["dataset"]["scenarios_per_family"][s] * n for s, n in _split_sizes(ROOT / "data/seeds").items())
    proj = projection(summ, total)
    scens = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("*/*.json"))]
    gen = scens[0]["generation"] if scens else {}
    req = summ["requests"]
    providers = sorted({r.get("provider") or "?" for r in _requests(out) if r["kind"] == "generate"})
    lines = [f"# Generator screen: {out.name}", "",
             f"Generator {gen.get('generator_model', '?')}, validator {gen.get('validator_model', '?')}; families "
             f"{sorted({lg[0]['family'] for lg in logs.values()})}. Code checks + validator exactly as in "
             "eval/generate_dataset.py. Screening only: not part of any dataset split.", "",
             f"- accepted: **{summ['accepted']} / {summ['scenarios']}** (first try {summ['first_try_accepted']}); "
             f"attempts {summ['attempts']}, rejected attempts {summ['rejected_attempts']}",
             f"- rejected by stage: {summ['rejected_by_stage']}; validator checks failed: "
             f"{summ['validator_checks_failed']}",
             f"- dropped (logged, not rejected): {summ['dropped']}",
             f"- cost: ${proj['cost_usd']} (generate ${req['generate']['cost_usd']} over {req['generate']['n']} "
             f"requests, validate ${req['validate']['cost_usd']} over {req['validate']['n']}); generate reasoning "
             f"tokens/request {req['generate'].get('reasoning_tokens')}; providers {providers}",
             f"- projected for the full {total}: ${proj['full_dataset_per_accepted']} (per accepted scenario "
             f"${proj['per_accepted']}, failed jobs' spend included); ${proj['full_dataset_per_job']} at this "
             "screen's cost per job", ""]
    for s in scens:
        lines += _scenario(s, fams[s["family"]], logs[s["id"]])
    failed = [sid for sid, lg in logs.items() if not lg[-1]["accepted"]]
    if failed:
        lines += ["## Failed scenarios (all attempts)", ""]
        for sid in failed:
            lines.append(f"- **{sid}**")
            lines += [f"  - attempt {a['attempt'] + 1} ({a['stage']}): {r}" for a in logs[sid] for r in a["reasons"]]
        lines.append("")
    return "\n".join(lines)


def _split_sizes(seed_dir: Path) -> dict[str, int]:
    return {s: len(fs) for s, fs in json.loads((seed_dir / "splits.json").read_text(encoding="utf-8")).items()}


def _requests(out: Path) -> list[dict]:
    p = out / "log" / "requests.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x] if p.exists() else []


def _scenario(s: dict, fam: dict, log: list[dict]) -> list[str]:
    g = s["gold"]
    lines = [f"## {s['id']}  ({s['category']} / {s['domain']}, {len(s['memories'])} memories, attempts {len(log)})",
             "", f"**Observation** ({s['observation']['source']}, {s['observation']['time']}): "
                 f"{s['observation']['text']}", "",
             f"**Seed observation:** {fam['observation']['text']}", "",
             f"**Specifics:** {s['generation']['specifics']}", "", f"**Dependencies:** {g['dependencies']}", "",
             "| id | gold | role | source | time | text |", "|---|---|---|---|---|---|"]
    for m in sorted(s["memories"], key=lambda m: (ORDER.get(g["roles"][m["id"]], 1), int(m["id"][1:]))):
        lines.append(f"| {m['id']} | {g['actions'][m['id']]} | {g['roles'][m['id']]} | {m['source']} | "
                     f"{m['time'][:10]} | {m['text']} |")
    lines += ["", "**Eval questions**", ""]
    lines += [f"- {q['q']} -> *{q['gold_answer']}* (depends_on {q['depends_on']})"
              + (" [pending]" if q.get("pending") else "") for q in g["eval_questions"]]
    lines += ["", "**Persistence memories**", ""]
    lines += [f"- {p['id']} ({p['time'][:10]}): {p['text']}" for p in g["persistence_memories"]]
    drops = [x for a in log for x in a.get("dropped", [])]
    rej = [(a["attempt"] + 1, a["stage"], r) for a in log if not a["accepted"] for r in a["reasons"]]
    if drops:
        lines += ["", "**Dropped during generation**", ""] + [f"- {x}" for x in drops]
    if rej:
        lines += ["", "**Earlier rejected attempts**", ""] + [f"- attempt {n} ({st}): {r}" for n, st, r in rej]
    return lines + [""]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="candidate generator (an llm.endpoints entry); required unless --review-only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", help="comma list of family ids")
    ap.add_argument("--per-family", type=int, default=3)
    ap.add_argument("--reasoning", type=json.loads, help="JSON for the endpoint's extra_body.reasoning")
    ap.add_argument("--set", action="append", default=[], dest="overrides", metavar="KEY=VALUE")
    ap.add_argument("--review-only", action="store_true", help="only rewrite <out>/review.md")
    args = ap.parse_args(argv)
    out = ROOT / args.out
    cfg = load_config(overrides=args.overrides)
    if not args.review_only:
        if not (args.model and args.families):
            ap.error("--model and --families are required unless --review-only")
        cfg = screen_config(args.model, args.reasoning, args.overrides)
        version, fams, split_of = gd.load_seeds(ROOT / "data/seeds")
        only = args.families.split(",")
        if bad := sorted(set(only) - set(fams)):
            ap.error(f"unknown families {bad}")
        jobs = gd.plan_jobs(fams, split_of, sorted(set(split_of.values())), only, args.per_family, cfg, "1/1")
        try:
            print(f"done: {gd.run(out, jobs, fams, split_of, version, cfg)} new scenarios", flush=True)
        finally:
            print(f"spend estimate {llm._spend}", flush=True)
    (out / "review.md").write_text(render_review(out, cfg), encoding="utf-8")
    print(f"wrote {out / 'review.md'}")
    print(json.dumps({**gd.summarize(out), "requests": None}, indent=1))


if __name__ == "__main__":
    main()
