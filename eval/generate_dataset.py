"""Generate benchmark scenarios from data/seeds/seeds.json (docs/DATASET_NOTE.md). Eval-only code: it writes gold.

  python eval/generate_dataset.py --out data/pilot --per-family 1          # pilot: 1 scenario per family
  python eval/generate_dataset.py --splits test --shard 2/2 --env-file .env.groq2   # validator key per shard
  python eval/generate_dataset.py --out data/pilot --summary               # rejection + token report only

Scenarios of ONE family are drafted dataset.scenarios_per_request at a time (one generator request, told to differ in
names, places, brands and numbers); a rejected one is redrafted alone. Per (family f, index k): the generator model
(config dataset.generator_model) rewrites f's core memories and observation with new specifics, and adds hard
negatives, fillers (one per topic the plan draws for this scenario from dataset.filler_topics, never the family's
domain), persistence memories and eval questions. Gold labels come from this code, never from the generator: core
memories keep the seed's labels and dependencies, everything added is KEEP, `pending` is set from the labels.
Generated memories that duplicate a core memory, and fillers that are stock templates, on the change's domain or
repeat a filler already in the split, are dropped and logged (screen_added), not rejected. The code shuffles the
memories, renumbers them M1..Mn and dates them. A draft is checked by code (eval/validate_dataset.py rules,
near-copies of the seed or of earlier scenarios of f), then by the validator model (dataset.validator_model; checks
(a)-(f) incl. labels/dependencies still holding and the observation being the seed's kind of change); a rejected
draft is redrafted with the reasons, at most dataset.max_regenerations times. Output: <out>/<split>/<family>__<k>.json;
per-scenario attempt log: <out>/log/<family>__<k>.jsonl; token usage per API request: <out>/log/requests.jsonl; each
test scenario written today is appended to <out>/verify/test_<date>.csv for human verification. Existing scenarios
are skipped, so a rerun (e.g. after a daily-quota stop) resumes (LLM calls are cached)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import traceback
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from dotenv import load_dotenv

from csmr import llm
from csmr.config import ROOT, load_config
from csmr.models import embed
from eval import validate_dataset as vd
from eval.run_all import shard  # --shard i/n semantics shared with run_all

SOURCES = sorted(vd.SOURCES)
CHECKS = {"keep_affected": "a", "unsupported_answers": "b", "forbidden_violations": "c", "leaky_questions": "d",
          "label_problems": "e", "observation_kind": "f"}

GEN_SYSTEM = ("You write synthetic benchmark data for testing how an AI assistant's long-term memory handles a change "
              "in the user's life. You follow the requested JSON shape exactly and return JSON only.")

GEN_PROMPT = """Below is a SEED scenario and {n} scenario slot(s). Turn the SEED into {n} NEW scenario(s), one per slot,
with the same structure, and pad each into a full memory store. Each scenario is ONE coherent person: one home
city or region and culture, with names, places, brands, currency and habits consistent with it in the observation and
in ALL memories (core, hard negatives, fillers, persistence). {distinct}

For each scenario write:
1. "observation" and "core_memories": rewrite the observation and EVERY seed core memory (same ids) with NEW
   specifics: other names, places, brands, models, employers, amounts, schedules and details than the seed. Not a
   paraphrase: it must read as a different person's life with the same structure. Each memory keeps its role and its
   label must stay right: the root is the fact the observation changes; a dependent holds only because of the memory
   it relies on and is affected as its label says (REVOKE: the fact is gone; REVISE: it becomes false or gets a new
   value; VERIFY: only its reason is removed, or the change is unconfirmed; CONDITIONAL: affected only for the
   temporary period; KEEP: unaffected); every dependency must still hold; a hard_negative stays unaffected. The
   observation is the same kind of change as the seed's and keeps the seed's evidence: the same certainty or hedging,
   the same temporariness (a stated period, whose length you may change) and the same kind of speaker. It must NOT
   state what happens to the dependents (e.g. how the user will now get to work): that has to be inferred. For a core
   memory whose seed entity is not "user" (a named person or pet), give the new name as its "entity"; otherwise
   "entity" is "user".
   The rewritten core memories, INCLUDING the core hard negatives, are already in the scenario's memory store. Items
   2-4 add NEW facts: never repeat, restate or reword a core memory there.
2. "hard_negatives": exactly the number its slot asks for, ids H1, H2, ... Follow the seed's hard-negative guidance.
3. "fillers": exactly the number asked, ids F1, F2, ..., one per topic in the slot's filler list, in that order (F1 is
   about the first topic). Each is a specific fact about this person (named people, places, brands, amounts),
   unrelated to the change and to the seed's domain. No stock or template facts: never "The user's favourite X is
   Y", "The user enjoys X", "The user likes X".
4. "persistence_memories": exactly the number asked, said AFTER the observation, ids P1, P2, ... No dates in their
   text (their dates are assigned separately). Follow the seed's persistence guidance.
5. "seed_questions": rewrite each seed eval question (same index) and its gold answer for the new specifics, keeping
   what the answer says about the change. Gold answer conventions: a VERIFY memory's answer is its plain stored value,
   no hedge; a changed memory whose new value is not stated gets "Not stated; <why the old value no longer holds>"; a
   CONDITIONAL memory's answer gives the normal value plus the temporary exception and when it ends; a REVISE root
   gives the new value.
6. "new_questions": exactly the number asked, questions about your hard negatives, each answered by one or two of
   them ("depends_on": their H ids). The gold answer is the stored fact (the change does not affect it).

Never put the seed's forbidden content in hard negatives, fillers or persistence memories (the change would affect
it). Examples in the seed show the kind of thing; do not copy them.

Every memory is one short third-person sentence ("The user ..."), one fact, distinct from every other memory (no two
say the same thing). Make hard negatives and fillers specific to this person (named places, people, items, amounts),
not stock facts any user could have ("The user plays the guitar on weekends"). No stored memory mentions the change.
"attribute" is a short snake_case label; "source" is "user" unless the fact clearly came from an app or tool ("tool")
or from another person ("third_party").

{seed}

{slots}

Return JSON with one entry per slot, in slot order:
{{"scenarios": [
 {{"scenario": 1,
  "specifics": ["the new names, places and brands you used"],
  "observation": "...",
  "core_memories": [{{"id": "M1", "text": "...", "entity": "user"}}],
  "hard_negatives": [{{"id": "H1", "text": "...", "entity": "user", "attribute": "...", "source": "user"}}],
  "fillers": [{{"id": "F1", "text": "...", "entity": "user", "attribute": "...", "source": "user"}}],
  "persistence_memories": [{{"id": "P1", "text": "...", "entity": "user", "attribute": "...", "source": "user"}}],
  "seed_questions": [{{"index": 0, "q": "...", "gold_answer": "..."}}],
  "new_questions": [{{"q": "...", "gold_answer": "...", "depends_on": ["H1"]}}]}}]}}"""

DISTINCT = ("The scenarios are independent people: vary the setting across them (different countries, regions or "
            "cities, cultures, ages and occupations); each uses its own names, places, brands, employers, numbers and "
            "amounts, and its own fillers; no two scenarios share any of them.")

SEED = """=== SEED family {family_id} (category {category}, domain {domain}) ===
Pattern: {pattern}
Observation (source: {obs_source}): "{obs_text}"
Core memories (id, role, label; labels are fixed, you do not choose them):
{core}
Dependencies (memory -> memory that relies on it): {deps}
Eval questions:
{questions}
Hard negatives: {hn_guidance} Examples: {hn_examples}
Persistence memories: {pers_guidance} Examples: {pers_examples}
Forbidden in hard negatives, fillers and persistence memories:
{forbidden}"""

SLOT = """=== SCENARIO {n} ===
The new observation is said on {obs_date} ({weekday}). The stored memories were said during the {history_days} days
before it.
Sizes: exactly {n_hn} hard_negatives, {n_fill} fillers, {n_pers} persistence_memories, {n_newq} new_questions.
Filler topics (F1, F2, ... in this order):
{topics}{avoid}{feedback}"""

AVOID = "\nOther scenarios of this family already used these; pick different ones: {items}"
FEEDBACK = "\nA previous draft of this scenario was rejected for these reasons; fix them:\n{items}"

VAL_SYSTEM = ("You audit synthetic benchmark scenarios for an AI assistant's long-term memory. You are strict about "
              "real problems and do not flag far-fetched readings. Return JSON only.")

VAL_PROMPT = """A new observation reaches an assistant that has stored memories about the user. Each memory has a gold
label: what a correct memory system should do with it after the observation.
REVOKE = the fact is gone; REVISE = it is now false or has a new value; VERIFY = it should be confirmed (the change is
unconfirmed, or only the memory's reason was removed); CONDITIONAL = affected only during a temporary change;
KEEP = unaffected.
Conventions: if the observation is hedged, unconfirmed or from a less reliable source, VERIFY marks every memory a
CONFIRMED change would affect, so a KEEP memory must stay true even if the change were confirmed. If the change is
temporary, a KEEP memory must be unaffected even during the temporary period.

Category: {category}
Seed observation this scenario was rewritten from (only for check (f)): "{seed_obs}"
Observation (source: {obs_source}, {obs_time}): "{obs_text}"
Stored memories (id [label] (who said it) text):
{memories}
Dependencies (memory -> memory that relies on it): {deps}
Later memories (said after the observation; they must neither restate, confirm nor contradict the change):
{persistence}
Eval questions (asked after the observation; gold = what a correct assistant answers; "pending" = the answer gives the
stored value because the change is unconfirmed):
{questions}
Content the change WOULD affect, so it must not appear in a KEEP memory or a later memory:
{forbidden}

Report:
(a) "keep_affected": KEEP memories or later memories that the observation affects: made false, outdated, doubtful,
    changed during a temporary period, or that restate, confirm or contradict the change.
(b) "unsupported_answers": questions whose gold answer does not follow from the memories plus the observation
    (wrong, invented, contradicted, or ignoring the change).
(c) "forbidden_violations": KEEP memories or later memories with forbidden content.
(d) "leaky_questions": questions marked "dependent" whose answer the observation's wording gives away, because the
    observation itself talks about the dependent's subject (e.g. it says how the user will now commute, or where
    they will park). Working out the answer by combining the observation with the stored memories is the intended
    task and is NOT leaky: flag a question only if the observation alone, without any stored memory, mentions what
    the question asks about.
(e) "label_problems": go through EVERY memory labeled REVISE, REVOKE, VERIFY or CONDITIONAL and report each one
    the observation does not affect exactly as its label says (REVOKE: the observation makes the fact gone; REVISE:
    makes it false or gives it a new value; VERIFY: removes only its reason, or the change is unconfirmed;
    CONDITIONAL: affects it only during the temporary period), with its id. Also go through EVERY dependency
    "A -> B" and report it, as id "A -> B", if B does not actually rely on A (B would still hold for its stated
    reason without A). These labeling conventions are CORRECT; do not report a memory that follows them:
    (i) weak evidence: if the observation is hedged or unconfirmed, or is a third_party report contradicting a
        memory the user said themselves, the memory it contradicts and every memory that would change if the change
        were confirmed are VERIFY (not REVISE or REVOKE);
    (ii) reason removed: a dependent whose own text names the changed fact as its reason (e.g. "mainly for X",
        "mostly because of X") and would itself stay literally true is VERIFY;
    (iii) a memory whose text has no stated link to the change must not be VERIFY or REVISE: report it if it is.
(f) "observation_kind": report id "OBS" if the observation is not the same kind of change as the seed observation:
    a different kind of event (e.g. a sale became a purchase, a move became a renovation), or different evidence
    (certain vs hedged or unconfirmed, permanent vs temporary, a different kind of speaker). New names, places,
    amounts and periods are expected and are not a problem.

Return JSON (empty lists when a check passes):
{{"keep_affected": [{{"id": "M3", "reason": "..."}}], "unsupported_answers": [{{"id": "Q2", "reason": "..."}}],
 "forbidden_violations": [{{"id": "M9", "reason": "..."}}], "leaky_questions": [{{"id": "Q1", "reason": "..."}}],
 "label_problems": [{{"id": "M1", "reason": "..."}}, {{"id": "M1 -> M4", "reason": "..."}}],
 "observation_kind": [{{"id": "OBS", "reason": "..."}}]}}"""


PROMPT_SHA = hashlib.sha256("\n".join((GEN_SYSTEM, GEN_PROMPT, DISTINCT, SEED, SLOT, AVOID, FEEDBACK, VAL_SYSTEM,
                                       VAL_PROMPT)).encode()).hexdigest()[:16]  # recorded per scenario: which prompt version made it


# ---------------------------------------------------------------------------------------------------------- seeds
def load_seeds(seed_dir: Path) -> tuple[int, dict[str, dict], dict[str, str]]:
    """(seeds.json version, family_id -> family, family_id -> split)."""
    d = json.loads((seed_dir / "seeds.json").read_text(encoding="utf-8"))
    splits = json.loads((seed_dir / "splits.json").read_text(encoding="utf-8"))
    return d["version"], {f["family_id"]: f for f in d["families"]}, {f: s for s, fs in splits.items() for f in fs}


def family_sha(fam: dict) -> str:
    return hashlib.sha256(json.dumps(fam, sort_keys=True).encode()).hexdigest()[:16]


def scenario_id(fid: str, k: int) -> str:
    return f"{fid}__{k:02d}"


# ----------------------------------------------------------------------------------------------------------- plan
def _iso(t: datetime) -> str:
    return t.replace(microsecond=0).isoformat()


def make_plan(fam: dict, k: int, cfg: dict) -> dict:
    """Everything random about scenario (f, k), fixed before drafting so redrafts keep it: dates and target sizes."""
    ds = cfg["dataset"]
    rng = random.Random(f"{cfg['seed']}|{fam['family_id']}|{k}")
    lo, hi = (datetime.fromisoformat(x) for x in ds["obs_dates"])
    day = lo + timedelta(days=rng.randint(0, (hi - lo).days))
    obs = day + timedelta(hours=rng.randint(*ds["obs_hours"]), minutes=rng.randint(0, 59))
    history = rng.randint(*ds["history_days"])

    def waking(t: datetime, slack_min: int = 0) -> datetime:
        """Same day, within obs_hours (no 2 am conversations), early enough that slack_min more minutes still fit."""
        lo_h, hi_h = ds["obs_hours"]
        start = datetime.combine(t.date(), datetime.min.time())
        return start + timedelta(minutes=rng.randint(60 * lo_h, 60 * hi_h - slack_min))
    sessions = sorted(waking(obs - timedelta(days=rng.uniform(1, history)), ds["session_minutes"])
                      for _ in range(rng.randint(*ds["sessions"])))
    n_total = rng.randint(ds["memories_min"], ds["memories_max"])
    n_hn = sum(ds["hard_negatives"]) // 2
    n_pers = rng.randint(ds["persistence_min"], ds["persistence_max"])
    n_newq = max(1, rng.randint(*ds["eval_questions"]) - len(fam["eval_questions"]))
    pers = sorted(waking(obs + timedelta(days=rng.uniform(*ds["persistence_days"])))
                  for _ in range(ds["persistence_max"]))
    n_fill = max(0, n_total - len(fam["core_memories"]) - n_hn)
    topics = [t for t, doms in ds["filler_topics"].items() if fam["domain"] not in doms]
    return {"obs_time": _iso(obs), "history_days": history, "sessions": [_iso(s) for s in sessions],
            "session_minutes": ds["session_minutes"], "n_hn": n_hn, "n_fill": n_fill, "n_pers": n_pers,
            "n_newq": n_newq, "persistence_times": [_iso(t) for t in pers], "rng": f"{cfg['seed']}|{fam['family_id']}|{k}",
            "filler_topics": rng.sample(topics, min(len(topics), n_fill + ds["filler_spare"]))}


# --------------------------------------------------------------------------------------------------------- prompts
def _bullets(xs) -> str:
    return "\n".join(f"- {x}" for x in xs)


def gen_prompt(fam: dict, slots: list[tuple[dict, list[str], list[str]]]) -> str:
    """One generator request for one or more scenarios of ONE family, each slot given as (plan, avoid, feedback)."""
    return GEN_PROMPT.format(n=len(slots), distinct=DISTINCT if len(slots) > 1 else "", seed=seed_block(fam),
                             slots="\n\n".join(slot(n, *x) for n, x in enumerate(slots, 1)))


def seed_block(fam: dict) -> str:
    core = "\n".join(f'{m["id"]} ({m["role"]}, {m["gold_action"]}; entity "{m["entity"]}"; source {m["source"]}): '
                     f'"{m["text"]}"' for m in fam["core_memories"])
    label = {m["id"]: m["gold_action"] for m in fam["core_memories"]}
    qs = "\n".join(f'{i} (about {", ".join(f"{d} [{label[d]}]" for d in q["depends_on"])}): "{q["q"]}" -> '
                   f'"{q["gold_answer"]}"' for i, q in enumerate(fam["eval_questions"]))
    return SEED.format(
        family_id=fam["family_id"], category=fam["category"], domain=fam["domain"], pattern=fam["pattern"],
        obs_source=fam["observation"]["source"], obs_text=fam["observation"]["text"], core=core,
        deps=", ".join(f"{a} -> {b}" for a, b in fam["dependencies"]) or "none", questions=qs,
        hn_guidance=fam["hard_negative_guidance"], hn_examples=" / ".join(fam["hard_negative_examples"]),
        pers_guidance=fam["persistence_guidance"], pers_examples=" / ".join(fam["persistence_examples"]),
        forbidden=_bullets(fam["forbidden"]))


def slot(n: int, plan: dict, avoid: list[str], feedback: list[str]) -> str:
    obs = datetime.fromisoformat(plan["obs_time"])
    return SLOT.format(
        n=n, obs_date=obs.date().isoformat(), weekday=obs.strftime("%A"), history_days=plan["history_days"],
        n_hn=plan["n_hn"], n_fill=len(plan["filler_topics"]), n_pers=plan["n_pers"], n_newq=plan["n_newq"],
        topics="\n".join(f"F{i}: {t}" for i, t in enumerate(plan["filler_topics"], 1)),
        avoid=AVOID.format(items="; ".join(avoid)) if avoid else "",
        feedback=FEEDBACK.format(items=_bullets(feedback)) if feedback else "")


def val_prompt(scen: dict, fam: dict) -> str:
    g, mems = scen["gold"], scen["memories"]
    dependent = {i for i, r in g["roles"].items() if r == "dependent"}
    qs = []
    for i, q in enumerate(g["eval_questions"], 1):
        tags = [f"about {', '.join(q['depends_on'])}"] + ["dependent"] * bool(dependent & set(q["depends_on"])) \
               + ["pending"] * bool(q.get("pending"))
        qs.append(f'Q{i} [{"; ".join(tags)}] "{q["q"]}" -> gold: "{q["gold_answer"]}"')
    o = scen["observation"]
    return VAL_PROMPT.format(
        category=scen["category"], seed_obs=fam["observation"]["text"], obs_source=o["source"], obs_time=o["time"],
        obs_text=o["text"],
        memories="\n".join(f'{m["id"]} [{g["actions"][m["id"]]}] (source: {m["source"]}) {m["text"]}' for m in mems),
        deps=", ".join(f"{a} -> {b}" for a, b in g["dependencies"]) or "none",
        persistence="\n".join(f'{p["id"]} {p["text"]}' for p in g["persistence_memories"]),
        questions="\n".join(qs), forbidden=_bullets(fam["forbidden"]))


# ----------------------------------------------------------------------------------------------------- assembling
def _mem(m, need_attr: bool) -> dict | None:
    """A generator memory reduced to text/entity/attribute/source, or None if unusable."""
    if not isinstance(m, dict) or not str(m.get("text", "")).strip():
        return None
    out = {"text": str(m["text"]).strip(), "entity": str(m.get("entity") or "user").strip(),
           "attribute": str(m.get("attribute") or "").strip(),
           "source": m.get("source") if m.get("source") in SOURCES else "user"}
    return None if need_attr and not out["attribute"] else out


def _list(draft: dict, key: str) -> list:
    v = draft.get(key)
    return v if isinstance(v, list) else []


def parse_draft(fam: dict, draft: dict, plan: dict, cfg: dict, prior_fillers: list[str] = ()
                ) -> tuple[dict | None, list[str], list[str]]:
    """Check the generator's draft shape and sizes. Drops (screen_added) are logged, not rejected; then fillers are
    trimmed to the plan's total and persistence / new questions to their limits. Returns (parsed draft, problems,
    dropped)."""
    ds, p = cfg["dataset"], []
    obs = str(draft.get("observation") or "").strip()
    p += ["no observation text"] * (not obs)
    core = {m.get("id"): _mem(m, False) for m in _list(draft, "core_memories") if isinstance(m, dict)}
    seed_ids = [m["id"] for m in fam["core_memories"]]
    core_ok = set(core) == set(seed_ids) and None not in core.values()
    if not core_ok:
        p.append(f"core_memories must rewrite exactly {seed_ids}, each with text; got {sorted(map(str, core))}")
    added = {}
    for key, prefix in (("hard_negatives", "H"), ("fillers", "F"), ("persistence_memories", "P")):
        ms = [_mem(m, True) for m in _list(draft, key)]
        p += [f"{key}: every item needs text and attribute"] * (None in ms)
        added[key] = {f"{prefix}{i}": m for i, m in enumerate((m for m in ms if m), 1)}
    all_hn = set(added["hard_negatives"])
    dropped = screen_added(added, core if core_ok else {}, obs, prior_fillers, cfg)
    lo, hi = ds["hard_negatives"]
    p += [f"{len(added['hard_negatives'])} hard_negatives (after drops), need {lo}-{hi}"] * (
        not lo <= len(added["hard_negatives"]) <= hi)
    n_mem = len(seed_ids) + len(added["hard_negatives"])
    target = min(ds["memories_max"], len(seed_ids) + plan["n_hn"] + plan["n_fill"])
    fill = dict(list(added["fillers"].items())[:max(0, target - n_mem)])
    if n_mem + len(fill) < ds["memories_min"]:
        p.append(f"{n_mem + len(fill)} memories in total (after drops), need {ds['memories_min']}-"
                 f"{ds['memories_max']}: add fillers")
    pers = dict(list(added["persistence_memories"].items())[:ds["persistence_max"]])
    p += [f"{len(pers)} persistence_memories (after drops), need {ds['persistence_min']}-{ds['persistence_max']}"] * (
        len(pers) < ds["persistence_min"])
    sq = {q.get("index"): q for q in _list(draft, "seed_questions") if isinstance(q, dict)}
    if set(sq) != set(range(len(fam["eval_questions"]))) or not all(q.get("q") and q.get("gold_answer")
                                                                     for q in sq.values()):
        p.append(f"seed_questions must rewrite indexes 0-{len(fam['eval_questions']) - 1}, each with q and gold_answer")
    nq = [q for q in _list(draft, "new_questions") if isinstance(q, dict) and q.get("q") and q.get("gold_answer")
          and isinstance(q.get("depends_on"), list) and q["depends_on"] and set(q["depends_on"]) <= all_hn]
    p += ["new_questions: each needs q, gold_answer and depends_on naming hard_negative ids (H...)"] * (
        len(nq) != len(_list(draft, "new_questions")))
    dropped += [f"new question {q['q']!r}: its hard negative was dropped" for q in nq
                if not set(q["depends_on"]) <= set(added["hard_negatives"])]
    nq = [q for q in nq if set(q["depends_on"]) <= set(added["hard_negatives"])]
    qlo, qhi = ds["eval_questions"]
    nq = nq[:qhi - len(fam["eval_questions"])]
    p += [f"{len(fam['eval_questions']) + len(nq)} eval questions in total, need {qlo}-{qhi}: add new_questions"] * (
        len(fam["eval_questions"]) + len(nq) < qlo)
    specifics = [str(s) for s in _list(draft, "specifics")]
    return ({"observation": obs, "core": core, "hn": added["hard_negatives"], "fill": fill, "pers": pers,
             "seed_questions": sq, "new_questions": nq, "specifics": specifics} if not p else None), p, dropped


def screen_added(added: dict[str, dict], core: dict[str, dict], obs: str, prior_fillers: list[str], cfg: dict
                 ) -> list[str]:
    """Drop (in place) generated memories that near-duplicate a core memory (dataset.near_dup_cosine), and fillers
    that match dataset.filler_banned_patterns, sit on the change's domain (cosine to the observation or a core memory
    above dataset.filler_max_core_cosine) or near-duplicate a filler already in the split. Returns one line per drop."""
    ds, out = cfg["dataset"], []
    core_ids, core_texts = list(core), [m["text"] for m in core.values()]

    def drop(key: str, ids: list[str], scores: np.ndarray, thr: float, why) -> None:
        for i, row in zip(ids, scores):
            if len(row) and row.max() > thr:
                out.append(f"{i} {added[key][i]['text']!r}: {why(int(row.argmax()), float(row.max()))}")
                del added[key][i]

    for key in added:
        ids = list(added[key])
        if ids and core_texts:
            drop(key, ids, _cos([added[key][i]["text"] for i in ids], core_texts), ds["near_dup_cosine"],
                 lambda j, v: f"duplicates core memory {core_ids[j]} ({v:.2f})")
    fill = added["fillers"]
    for i in [i for i, m in fill.items() if any(re.search(x, m["text"], re.I) for x in ds["filler_banned_patterns"])]:
        out.append(f"{i} {fill.pop(i)['text']!r}: stock template filler")
    ref = [obs] + core_texts if obs else core_texts
    for texts, thr, why in ((ref, ds["filler_max_core_cosine"],
                             lambda j, v: f"on the change's domain ({v:.2f} to "
                                          f"{'the observation' if obs and j == 0 else core_ids[j - bool(obs)]})"),
                            (list(prior_fillers), ds["near_dup_cosine"],
                             lambda j, v: f"repeats a filler of another scenario in the split ({v:.2f}): "
                                          f"{prior_fillers[j]!r}")):
        ids = list(fill)
        if ids and texts:
            drop("fillers", ids, _cos([fill[i]["text"] for i in ids], texts), thr, why)
    return out


def assemble(fam: dict, d: dict, plan: dict, k: int, meta: dict) -> tuple[dict, dict[str, str]]:
    """Scenario JSON from a parsed draft. Gold comes from the seed (core) or is KEEP (added). Returns the scenario and
    new id -> draft id (M1 / H3 / F2 / P1), used to word rejection reasons for the generator."""
    rng = random.Random(plan["rng"] + "|assemble")
    seed = {m["id"]: m for m in fam["core_memories"]}
    items = [(sid, seed[sid]["role"], seed[sid]["gold_action"],
              {"text": m["text"], "entity": "user" if seed[sid]["entity"] == "user" else m["entity"],
               "attribute": seed[sid]["attribute"], "source": seed[sid]["source"]}) for sid, m in d["core"].items()]
    items += [(i, "generated_hard_negative", "KEEP", m) for i, m in d["hn"].items()]
    items += [(i, "filler", "KEEP", m) for i, m in d["fill"].items()]
    rng.shuffle(items)
    sessions = [datetime.fromisoformat(s) for s in plan["sessions"]]
    new_of, memories, actions, roles = {}, [], {}, {}
    for n, (did, role, action, m) in enumerate(items, 1):
        nid = f"M{n}"
        t = rng.choice(sessions) + timedelta(minutes=rng.randint(0, plan["session_minutes"]))
        new_of[did] = nid
        memories.append({"id": nid, **m, "time": _iso(t)})
        actions[nid], roles[nid] = action, role
    questions = [{"q": str(d["seed_questions"][i]["q"]), "gold_answer": str(d["seed_questions"][i]["gold_answer"]),
                  "depends_on": [new_of[x] for x in q["depends_on"]]} for i, q in enumerate(fam["eval_questions"])]
    questions += [{"q": str(q["q"]), "gold_answer": str(q["gold_answer"]), "depends_on": [new_of[x] for x in
                                                                                          q["depends_on"]]}
                  for q in d["new_questions"]]
    for q in questions:
        if any(actions[i] == "VERIFY" for i in q["depends_on"]):
            q["pending"] = True
    pers = [{"id": pid, **m, "time": t} for (pid, m), t in zip(d["pers"].items(), plan["persistence_times"])]
    sid = scenario_id(fam["family_id"], k)
    scen = {"id": sid, "category": fam["category"], "domain": fam["domain"], "family": fam["family_id"],
            "memories": memories,
            "observation": {"text": d["observation"], "source": fam["observation"]["source"], "time": plan["obs_time"]},
            "gold": {"actions": actions, "dependencies": [[new_of[a], new_of[b]] for a, b in fam["dependencies"]],
                     "eval_questions": questions, "persistence_memories": pers, "roles": roles},
            "generation": {**meta, "index": k, "specifics": d["specifics"], "plan": plan}}
    return scen, {v: k_ for k_, v in new_of.items()} | {p: p for p in d["pers"]}


# ----------------------------------------------------------------------------------------------------- checks
def _cos(a: list[str], b: list[str]) -> np.ndarray:
    return embed(a) @ embed(b).T


def code_checks(scen: dict, d: dict, fam: dict, split: str, split_of: dict, ref: list[str], siblings: list[dict],
                cfg: dict) -> list[str]:
    """validate_dataset's rules on this scenario, plus: no near-copy of the seed's observation / core memories and no
    observation near-copying an earlier scenario of the family (MiniLM cosine > dataset.near_dup_cosine)."""
    thr = cfg["dataset"]["near_dup_cosine"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / split / f"{scen['id']}.json"
        path.parent.mkdir()
        path.write_text(json.dumps(scen), encoding="utf-8")
        errs, item = vd.check_scenario(path, split, split_of, cfg["dataset"])
    errs += vd.near_dups([item], ref, thr) if item else []
    pairs = [(scen["observation"]["text"], fam["observation"]["text"])] + [
        (d["core"][m["id"]]["text"], m["text"]) for m in fam["core_memories"]]
    sims = np.diag(_cos([a for a, _ in pairs], [b for _, b in pairs]))
    errs += [f"too close to the seed ({s:.2f}): {a!r} / {b!r}" for (a, b), s in zip(pairs, sims) if s > thr]
    if siblings:
        sims = _cos([scen["observation"]["text"]], [s["observation"]["text"] for s in siblings])[0]
        errs += [f"observation too close to scenario {s['id']} ({v:.2f}): {s['observation']['text']!r}"
                 for s, v in zip(siblings, sims) if v > thr]
    return errs


def _verdict_ok(v: dict) -> bool:
    return all(isinstance(v.get(k), list) for k in CHECKS)


_DEP_ID = re.compile(r"^(M\d+)\s*(?:->|→|=>|-)\s*(M\d+)$")


def _norm_id(i: str) -> str:
    """A dependency finding as 'Ma -> Mb' however the validator spelled the arrow; other ids unchanged."""
    m = _DEP_ID.match(i)
    return f"{m[1]} -> {m[2]}" if m else i


def _applies(scen: dict) -> dict[str, set[str]]:
    """Ids each check is defined on: (a)/(c) KEEP and later memories, (e) non-KEEP memories and gold dependencies
    ('Ma -> Mb'), (b) every question, (d) questions on a dependent (Q1.. as numbered in the validator prompt),
    (f) 'OBS'."""
    g = scen["gold"]
    keep = {i for i, a in g["actions"].items() if a == "KEEP"} | {p["id"] for p in g["persistence_memories"]}
    dep = {i for i, r in g["roles"].items() if r == "dependent"}
    qs = {f"Q{n}": q for n, q in enumerate(g["eval_questions"], 1)}
    return {"keep_affected": keep, "forbidden_violations": keep,
            "label_problems": (set(g["actions"]) - keep) | {f"{a} -> {b}" for a, b in g["dependencies"]},
            "unsupported_answers": set(qs), "leaky_questions": {k for k, q in qs.items() if dep & set(q["depends_on"])},
            "observation_kind": {"OBS"}}


def validator_reasons(verdict: dict, scen: dict, draft_id: dict[str, str]) -> tuple[list[str], list[str]]:
    """(reasons, ignored). One line per finding: '(a) H3 "text": reason'. Memory ids are given as the generator's
    draft ids (M2 / H3 / F1 / P2) so a redraft can act on them; questions as 'seed question i' / 'new question j';
    dependencies as 'dependency M1 -> M3'; check (f) as 'the observation'.
    A finding on an id its check is not defined on (e.g. (a) on a REVISE memory) is ignored, but logged."""
    text = {m["id"]: m["text"] for m in scen["memories"] + scen["gold"]["persistence_memories"]}
    qs, n_seed = scen["gold"]["eval_questions"], scen["generation"]["n_seed_questions"]
    applies = _applies(scen)
    out, ignored = [], []
    for key, letter in CHECKS.items():
        for f in verdict[key]:
            f = f if isinstance(f, dict) else {"id": "?", "reason": str(f)}
            i, why = _norm_id(str(f.get("id", "?")).strip()), str(f.get("reason", ""))
            if i in text:
                what = f'{draft_id.get(i, i)} "{text[i]}"'
            elif _DEP_ID.match(i):
                a, b = i.split(" -> ")
                what = f"dependency {draft_id.get(a, a)} -> {draft_id.get(b, b)}"
            elif i == "OBS":
                what = f'the observation "{scen["observation"]["text"]}"'
            elif i[:1] == "Q" and i[1:].isdigit() and 1 <= int(i[1:]) <= len(qs):
                n = int(i[1:]) - 1
                what = (f"seed question {n}" if n < n_seed else f"new question {n - n_seed}") + f' "{qs[n]["q"]}"'
            else:
                what = i
            (out if i in applies[key] else ignored).append(f"({letter}) {what}: {why}")
    return out, ignored


# ------------------------------------------------------------------------------------------------------- driver
def _write(path: Path, text: str) -> None:
    """Atomic, so an interrupted run never leaves a partial file that resume would skip."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def generate_batch(batch: list[tuple[str, int, str]], ctx: dict) -> list[tuple[dict | None, list[dict]]]:
    """Draft -> code checks -> validator for up to dataset.scenarios_per_request scenarios of ONE family, drafted in
    one generator request; each rejected one is then redrafted ALONE with its reasons (and the batch's other
    specifics to avoid). Returns (scenario or None, attempt log) per job. Depends only on files on disk before the
    batch and on the LLM cache, so a batch cut short by a quota stop replays from cache."""
    cfg, ds = ctx["cfg"], ctx["cfg"]["dataset"]
    fid = batch[0][0]
    assert all(f == fid for f, _, _ in batch), "a batch holds one family"
    fam = ctx["fams"][fid]
    k0 = min(k for _, k, _ in batch)
    earlier = [s for s in ctx["siblings"](fid) if s["generation"]["index"] < k0]  # written before this batch
    avoid = list(dict.fromkeys(x for s in earlier for x in s["generation"]["specifics"]))
    meta = {"generator_model": ds["generator_model"], "validator_model": ds["validator_model"],
            "seed_version": ctx["seed_version"], "seed_sha": family_sha(fam),
            "n_seed_questions": len(fam["eval_questions"]), "prompt_sha": PROMPT_SHA}
    items = [{"fid": fid, "k": k, "split": split, "fam": fam, "plan": make_plan(fam, k, cfg), "earlier": earlier,
              "feedback": [], "log": [], "scen": None, "specifics": [], "avoid": avoid, "meta": meta}
             for _, k, split in batch]

    def request(its: list[dict], attempt: int) -> None:
        slots = [(it["plan"], it["avoid"] + ([x for o in items if o is not it for x in o["specifics"]] if attempt
                                             else []), it["feedback"]) for it in its]
        n0 = len(llm.usage_log)
        raw = llm.try_json_valid(gen_prompt(fam, slots),
                                 lambda x: isinstance(x.get("scenarios"), list) and len(x["scenarios"]) == len(its),
                                 system=GEN_SYSTEM, model=ds["generator_model"], max_tokens=ds["generator_max_tokens"],
                                 cfg=cfg)
        ctx["requests"] += [{"kind": "generate", "scenarios": [scenario_id(fid, it["k"]) for it in its], **u}
                            for u in llm.usage_log[n0:]]
        # ponytail: None when the draft came from the cache (a resumed run); requests.jsonl of the first run has it
        provider = llm.usage_log[-1].get("provider") if len(llm.usage_log) > n0 else None
        for it, r in zip(its, raw["scenarios"] if raw else [None] * len(its)):
            it["provider"] = provider
            _check(it, r if isinstance(r, dict) else None, attempt, items, ctx)

    request(items, 0)
    for attempt in range(1, ds["max_regenerations"] + 1):
        for it in [it for it in items if not it["scen"]]:
            request([it], attempt)
    return [(it["scen"], it["log"]) for it in items]


def _fillers(scen: dict) -> list[str]:
    return [m["text"] for m in scen["memories"] if scen["gold"]["roles"].get(m["id"]) == "filler"]


def _check(it: dict, raw: dict | None, attempt: int, items: list[dict], ctx: dict) -> None:
    """Code checks, then the validator, on one drafted scenario: sets it["scen"] if accepted, else it["feedback"]."""
    cfg, fam, sid = ctx["cfg"], it["fam"], scenario_id(it["fid"], it["k"])
    ds = cfg["dataset"]
    done = [x["scen"] for x in items if x["scen"]]
    siblings = it["earlier"] + [s for s in done if s["generation"]["index"] < it["k"]]
    prior = ctx["fillers"].get(it["split"], []) + [t for s in done for t in _fillers(s)]
    d, problems, dropped = parse_draft(fam, raw, it["plan"], cfg, prior) if raw else (
        None, ["the draft was not valid JSON"], [])
    it["specifics"] = [str(x) for x in _list(raw, "specifics")] if raw else it["specifics"]
    stage, checks, ignored = "draft", None, []
    if d:
        meta = {**it["meta"], "attempts": attempt + 1, "generator_provider": it["provider"]}
        scen, draft_id = assemble(fam, d, it["plan"], it["k"], meta)
        problems, stage = code_checks(scen, d, fam, it["split"], ctx["split_of"], ctx["ref"], siblings, cfg), "code"
    if not problems:
        n0 = len(llm.usage_log)
        v = llm.try_json_valid(val_prompt(scen, fam), _verdict_ok, system=VAL_SYSTEM, model=ds["validator_model"],
                               max_tokens=ds["validator_max_tokens"], cfg=cfg)
        ctx["requests"] += [{"kind": "validate", "scenarios": [sid], **u} for u in llm.usage_log[n0:]]
        stage = "validator"
        problems, ignored = validator_reasons(v, scen, draft_id) if v else (["(validator gave no usable verdict)"], [])
        checks = Counter(r[1] for r in problems if r[0] == "(") if v else None
        checks = {c: checks[c] for c in CHECKS.values()} if v else None
    it["log"].append({"scenario": sid, "family": it["fid"], "attempt": attempt, "stage": stage,
                      "accepted": not problems, "checks": checks, "reasons": problems, "ignored": ignored,
                      "dropped": dropped})
    if problems:
        it["feedback"] = problems[:ds["feedback_max"]]
    else:
        it["scen"] = scen


DROP_KINDS = ("duplicates core memory", "stock template", "on the change's domain", "repeats a filler",
              "hard negative was dropped")  # summary keys: substrings of screen_added / parse_draft drop lines

VERIFY_COLS = ["scenario", "item", "label", "text", "gold_answer", "depends_on", "ok", "note"]


def verify_rows(scen: dict) -> list[dict]:
    """Rows a human checks for one test scenario: observation, memories with gold labels, later memories, questions.
    'ok' and 'note' are left blank for the reviewer."""
    g, sid = scen["gold"], scen["id"]
    rows = [{"scenario": sid, "item": "observation", "label": scen["observation"]["source"],
             "text": scen["observation"]["text"]}]
    rows += [{"scenario": sid, "item": m["id"], "label": f'{g["actions"][m["id"]]} ({g["roles"][m["id"]]})',
              "text": m["text"]} for m in sorted(scen["memories"], key=lambda m: int(m["id"][1:]))]
    rows += [{"scenario": sid, "item": p["id"], "label": "later", "text": p["text"]} for p in g["persistence_memories"]]
    rows += [{"scenario": sid, "item": f"Q{n}", "label": "pending" * bool(q.get("pending")), "text": q["q"],
              "gold_answer": q["gold_answer"], "depends_on": " ".join(q["depends_on"])}
             for n, q in enumerate(g["eval_questions"], 1)]
    return rows


def append_verify(out: Path, scen: dict) -> None:
    """Append a newly written test scenario to <out>/verify/test_<today>.csv: one file per day for human review."""
    path = out / "verify" / f"test_{datetime.now().date().isoformat()}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:  # BOM once, for Excel
        w = csv.DictWriter(f, VERIFY_COLS)
        if new:
            w.writeheader()
        w.writerows(verify_rows(scen))


def plan_jobs(fams: dict, split_of: dict, splits: list[str], only: list[str] | None, per_family: int | None,
              cfg: dict, shard_spec: str) -> list[tuple[str, int, str]]:
    """(family, k, split) jobs. Sharded by family, so one family's scenarios run in order in one shard (later ones
    avoid the specifics of earlier ones)."""
    chosen = [f for f in fams if split_of[f] in splits and (not only or f in only)]
    return [(f, k, split_of[f]) for f in shard(chosen, shard_spec)
            for k in range(per_family or cfg["dataset"]["scenarios_per_family"][split_of[f]])]


def run(out: Path, jobs: list[tuple[str, int, str]], fams: dict, split_of: dict, seed_version: int, cfg: dict) -> int:
    """Generate every job whose scenario file is missing. Returns the number written. SystemExit on QuotaExhausted."""
    def siblings(fid):
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob(f"*/{fid}__*.json"))]

    gen = cfg["dataset"]["generator_model"]
    if mixed := sorted({json.loads(p.read_text(encoding="utf-8"))["generation"]["generator_model"]
                        for p in out.glob("*/*.json")} - {gen}):
        raise SystemExit(f"{out} already has scenarios from generator {mixed}; one generator per dataset, not {gen!r}")
    fillers: dict[str, list[str]] = {}  # split -> filler texts of its scenarios on disk (split-level repeat check)
    for p in sorted(out.glob("*/*.json")):
        fillers.setdefault(p.parent.name, []).extend(_fillers(json.loads(p.read_text(encoding="utf-8"))))
    ctx = {"cfg": cfg, "fams": fams, "split_of": split_of, "seed_version": seed_version, "siblings": siblings,
           "ref": vd.reference_texts(), "requests": [], "fillers": fillers}
    n, done = cfg["dataset"]["scenarios_per_request"], 0
    by_fam: dict[str, list] = {}
    for j in jobs:
        by_fam.setdefault(j[0], []).append(j)
    # per family, fixed chunks of n scenarios, so a resumed batch hits the cache
    for batch in (js[i:i + n] for js in by_fam.values() for i in range(0, len(js), n)):
        ids = [scenario_id(fid, k) for fid, k, _ in batch]
        paths = [out / split / f"{sid}.json" for sid, (_, _, split) in zip(ids, batch)]
        if all(p.exists() for p in paths):
            continue
        try:
            results = generate_batch(batch, ctx)
        except llm.QuotaExhausted as e:
            raise SystemExit(f"{e}. Stopped at {ids} after {done} new scenarios; rerun the same command to resume.")
        except Exception as e:  # one bad batch must not stop the run
            out.mkdir(parents=True, exist_ok=True)
            with (out / "errors.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"scenarios": ids, "error": repr(e), "traceback": traceback.format_exc()}) + "\n")
            print(f"ERROR {ids}: {e!r}", file=sys.stderr)
            continue
        finally:  # token usage of every API request made, also when the batch stopped part-way
            if ctx["requests"]:
                stamp = datetime.now().isoformat(timespec="seconds")
                (out / "log").mkdir(parents=True, exist_ok=True)
                with (out / "log" / "requests.jsonl").open("a", encoding="utf-8") as f:
                    f.writelines(json.dumps({"time": stamp, **r}) + "\n" for r in ctx["requests"])
                ctx["requests"].clear()
        for sid, path, (scen, log) in zip(ids, paths, results):
            if path.exists():  # written by an earlier, interrupted run of this batch
                continue
            _write(out / "log" / f"{sid}.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in log))
            if scen:
                _write(path, json.dumps(scen, indent=2, ensure_ascii=False))
                fillers.setdefault(path.parent.name, []).extend(_fillers(scen))
                if path.parent.name == "test":
                    append_verify(out, scen)
                done += 1
            print(f"{sid}: {'written' if scen else 'FAILED'} after {len(log)} attempt(s)", flush=True)
    return done


def summarize(out: Path) -> dict:
    """Rejection rate and reasons over <out>/log/*.jsonl."""
    logs = [[json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x]
            for p in sorted((out / "log").glob("*.jsonl")) if p.name != "requests.jsonl"]
    req = out / "log" / "requests.jsonl"
    reqs = [json.loads(x) for x in req.read_text(encoding="utf-8").splitlines() if x] if req.exists() else []
    attempts = [a for lg in logs for a in lg]
    rejected = [a for a in attempts if not a["accepted"]]
    return {"scenarios": len(logs), "accepted": sum(lg[-1]["accepted"] for lg in logs),
            "first_try_accepted": sum(lg[0]["accepted"] for lg in logs),
            "attempts": len(attempts), "rejected_attempts": len(rejected),
            "rejection_rate": round(len(rejected) / len(attempts), 3) if attempts else None,
            "rejected_by_stage": dict(Counter(a["stage"] for a in rejected)),
            "validator_checks_failed": dict(Counter(c for a in rejected for c, n in (a["checks"] or {}).items() if n)),
            "failed": [lg[0]["scenario"] for lg in logs if not lg[-1]["accepted"]],
            "dropped": dict(Counter(k for a in attempts for x in a.get("dropped", []) for k in DROP_KINDS if k in x)),
            "requests": {kind: _token_stats([r for r in reqs if r["kind"] == kind]) for kind in ("generate", "validate")}}


def _token_stats(rs: list[dict]) -> dict:
    """API requests of one kind (log/requests.jsonl): count, scenarios per request, mean / max tokens per request."""
    out = {"n": len(rs), "scenarios_per_request": round(float(np.mean([len(r["scenarios"]) for r in rs])), 2)
           if rs else None}
    for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens"):
        v = [r[k] for r in rs if r.get(k) is not None]
        out[k] = {"mean": round(float(np.mean(v))), "max": max(v)} if v else None
    out["cost_usd"] = round(sum(r.get("cost") or 0 for r in rs), 4)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/generated")
    ap.add_argument("--seeds", default="data/seeds")
    ap.add_argument("--splits", default="test,val,train")
    ap.add_argument("--families", help="comma list of family ids (default: all in --splits)")
    ap.add_argument("--per-family", type=int, help="scenarios per family (default: dataset.scenarios_per_family)")
    ap.add_argument("--shard", default="1/1", help="i/n, 1-based, over families")
    ap.add_argument("--env-file", help="dotenv file with LLM_API_KEY / LLM_BASE_URL (overrides .env)")
    ap.add_argument("--set", action="append", default=[], dest="overrides", metavar="KEY=VALUE")
    ap.add_argument("--summary", action="store_true", help="only print the rejection summary of --out")
    args = ap.parse_args(argv)
    out = ROOT / args.out
    if not args.summary:
        if args.env_file:
            if not Path(args.env_file).is_file():
                ap.error(f"--env-file not found: {args.env_file}")
            load_dotenv(args.env_file, override=True)  # llm.py's later load_dotenv(.env) does not override
        cfg = load_config(overrides=args.overrides)
        version, fams, split_of = load_seeds(ROOT / args.seeds)
        only = args.families.split(",") if args.families else None
        if only and (bad := sorted(set(only) - set(fams))):
            ap.error(f"unknown families {bad}")
        jobs = plan_jobs(fams, split_of, args.splits.split(","), only, args.per_family, cfg, args.shard)
        print(f"done: {run(out, jobs, fams, split_of, version, cfg)} new scenarios")
    print(json.dumps(summarize(out), indent=2))


if __name__ == "__main__":
    main()


