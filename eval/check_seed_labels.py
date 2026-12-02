"""Validator check (e) on the seed families AS WRITTEN (docs/DATASET_NOTE.md). Eval-only code: it reads gold labels.

  python eval/check_seed_labels.py                       # all 60 families
  python eval/check_seed_labels.py --families two_hop__health_habit,one_hop__pet

Each seed is turned into a scenario of only its core memories, observation, dependencies and eval questions, and judged
with the generator's validator prompt (eval/generate_dataset.val_prompt, model dataset.validator_model). Reported:
check (e) findings, i.e. a REVISE/REVOKE/VERIFY/CONDITIONAL memory the observation does not affect as labeled, or a
dependency "A -> B" whose texts do not show that B relies on A. A seed must pass before generation: the generator copies
the seed's structure, so a dependency that is not stated in the seed's text fails check (e) in every generated
scenario. Other checks' findings are printed for information only. Exits 1 if any (e) finding remains."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csmr import llm
from csmr.config import ROOT, load_config
from eval import generate_dataset as gd


def seed_scenario(fam: dict) -> dict:
    """The seed as a scenario: core memories with their seed ids and labels, no fillers or later memories."""
    mems = fam["core_memories"]
    acts = {m["id"]: m["gold_action"] for m in mems}
    qs = [{**q, **({"pending": True} if any(acts[i] == "VERIFY" for i in q["depends_on"]) else {})}
          for q in fam["eval_questions"]]
    return {"id": fam["family_id"], "category": fam["category"], "domain": fam["domain"], "family": fam["family_id"],
            "memories": [{k: m[k] for k in ("id", "text", "entity", "attribute", "source")} for m in mems],
            "observation": {**fam["observation"], "time": "(seed)"},
            "gold": {"actions": acts, "dependencies": fam["dependencies"], "eval_questions": qs,
                     "persistence_memories": [], "roles": {m["id"]: m["role"] for m in mems}},
            "generation": {"n_seed_questions": len(qs)}}


def check(fam: dict, cfg: dict) -> tuple[list[str], list[str]]:
    """(check (e) findings, other findings) for one seed family."""
    ds = cfg["dataset"]
    scen = seed_scenario(fam)
    v = llm.try_json_valid(gd.val_prompt(scen, fam), gd._verdict_ok, system=gd.VAL_SYSTEM, model=ds["validator_model"],
                           max_tokens=ds["validator_max_tokens"], cfg=cfg)
    if not v:
        return ["(validator gave no usable verdict)"], []
    kept, _ = gd.validator_reasons(v, scen, {})
    return [r for r in kept if r.startswith("(e)")], [r for r in kept if not r.startswith("(e)")]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="data/seeds")
    ap.add_argument("--families", help="comma list of family ids (default: all)")
    args = ap.parse_args(argv)
    cfg = load_config()
    _, fams, split_of = gd.load_seeds(ROOT / args.seeds)
    ids = args.families.split(",") if args.families else list(fams)
    failed = 0
    for fid in ids:
        e, other = check(fams[fid], cfg)
        failed += bool(e)
        print(f"{'FAIL' if e else 'ok  '} {fid} [{split_of[fid]}]")
        for r in e:
            print(f"    {r}")
        for r in other:
            print(f"    (info) {r}")
    print(json.dumps({"families": len(ids), "failing_check_e": failed}))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
