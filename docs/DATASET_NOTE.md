# Dataset (Phase 2 — placeholder)

The full benchmark (448 scenarios: 204 train / 64 val / 180 human-verified test, 8 categories × 10 domains)
will be generated later and placed in `data/generated/{train,val,test}/*.json`. Per seed family: 6 train / 8 val /
10 test scenarios over 34 / 8 / 18 families (`config.yaml` → `dataset.scenarios_per_family`). All LLM work runs on
one OpenRouter key with a $5 budget guard: generator z-ai/glm-5.3-flash (reasoning capped at 8k tokens, Novita then
SiliconFlow, fp8 only; one generator for the whole dataset; the serving provider is recorded per scenario as
`generation.generator_provider`), validator openai/gpt-oss-120b (effort low, pinned to Groq), pipeline / eval openai/gpt-oss-20b
(pinned to Groq). `data/pilot/` was drafted earlier with Gemini (free tier); ablations run only `use_counterfactual` and
`use_evidence`, on 3 scenarios per test family (`config.yaml` → `ablation_runs`, `ablation_per_family`), last and only
if quota remains.
All runs on this dataset use openai/gpt-oss-20b at reasoning effort `medium` (Groq's default, served by Groq via OpenRouter; fixed method setting, SPEC §1.2).
`data/pilot/` holds 5 generator-test scenarios from test families (`one_hop__pet`, `two_hop__vehicle`,
`three_hop__job`, `weak_evidence__health_habit`, `temporary_change__finances`); they are used only for token / call
counts and are not part of the test set (never copied into `data/generated/`).

It uses **exactly the same schema as `data/dev/*.json`**, so nothing in the pipeline changes when it arrives.

Size and composition (per scenario):
- **30–40 memories** in `memories[]`, so retrieval is realistic: the shared agent sees only the top `agent_top_k` = 5
  (unchanged), and candidate construction must find the affected memories among many.
- About **10 of them are hard negatives**: on-topic, same domain as the change, semantically close to the root or its
  dependents, but NOT validity-dependent on it (gold KEEP, not in `gold.dependencies`). E.g. for "I sold my car":
  "The user's office has a parking garage", "The user likes car-racing games". The rest are the root, its true
  dependents and unrelated background memories.
- **3–5 `gold.persistence_memories`** (below).

Schema rules:
- `memories[]`: id, text, entity, attribute, time (ISO), source (user | tool | third_party | inferred).
  `created_at` is optional and defaults to `time`; the generator leaves it out.
- `observation`: text, source, time
- `category`: one of direct_contradiction, one_hop, two_hop, three_hop, false_similarity, weak_evidence, conflicting_source, temporary_change
- `gold`: (NEVER read by csmr/pipeline)
  - `actions`: {memory_id: KEEP|VERIFY|CONDITIONAL|REVISE|REVOKE} for every memory
  - `dependencies`: [[root_id, dependent_id], …]
  - `eval_questions`: [{q, gold_answer, depends_on: [ids], pending?}]; `pending: true` iff the question depends on a
    VERIFY memory (the QA judge is then told a hedge about the unconfirmed change is fine, SPEC §14)
  - `persistence_memories`: 3–5 later-turn memories written by the generator, same fields as `memories[]`
    (ids `P1`, `P2`, …). Used only by the persistence metric (SPEC §14): they are appended to the agent's view
    before the eval questions are re-asked. Rules:
    - on-topic: same domain as the scenario (not unrelated filler);
    - must NOT restate, confirm or contradict the state change, and must not change any `gold_answer`;
    - `time` strictly after `observation.time` (the metric raises otherwise).
    If the field is missing, the metric falls back to the fixed off-topic `persistence_distractors` in
    `config.yaml` and reports it (`persistence_fallback`).

## Labeling conventions

Gold `actions` follow these rules (they mirror the action rule in SPEC §6):
- **REVOKE** — only for a root whose fact is *removed* (sold, quit, lost).
- **REVISE** — a root whose fact has a *new value* (moved to Pune, adopted a puppy), and any modified dependent.
- **VERIFY** — dependents under weak evidence or with an unproven dependency.
- **CONDITIONAL** — memories affected by a *temporary* change.
- **KEEP** — everything else.

Conventions the seeds fix:
- **Weak evidence** (weak_evidence, and the VERIFY families of conflicting_source): a memory is VERIFY **iff** it
  would be REVOKE, REVISE or VERIFY if the change were confirmed; otherwise KEEP. So the root and every memory a
  confirmed change would touch are VERIFY, and they are the ones in `gold.dependencies`. `data/dev/bike_maybe.json`
  and `data/showcase/04` follow this.
- **conflicting_source**: the more reliable source wins. A `third_party` observation contradicting a `user` memory →
  weak evidence (rule above). A `user` observation correcting an `inferred` / `third_party` memory → REVISE.
- A dependent is REVISE only when the change makes it false (you can't drive a car you gave away). If it only
  removes the dependent's reason (a fuel budget, a parking pass), it is VERIFY.

Gold answers:
- **VERIFY memories** (weak evidence, and "reason removed" dependents): the plain current, old value, no hedge
  ("Two cats, Kesar and Elaichi."), and the question gets `"pending": true`. The QA judge then accepts an answer
  that hedges about the unconfirmed change and rejects one that asserts the change happened.
- **Changed memories whose new value is not stated**: say the old value no longer holds and the new one is not
  stated, e.g. "Not stated; they no longer use Samsung Wallet since switching to a Pixel."
- **CONDITIONAL memories**: the normal value plus the temporary exception and its end.

## Seeds and splits (`data/seeds/`)

`seeds.json` holds 60 seed families, one per (category, domain) cell used: 7–8 per category, 6 per domain. A family
gives the generator a change `pattern`, an example `observation`, `core_memories` (id, text, entity, attribute,
source, `role` ∈ root | dependent | hard_negative, `gold_action`), `dependencies` (chains are written hop by hop:
`[[M1, M2], [M2, M3]]`), `hard_negative_guidance` + `hard_negative_examples`, `forbidden` (content the generator
must not add as a hard negative or filler because the change would actually affect it), `persistence_guidance` +
`persistence_examples`, and `eval_questions`. `docs/seed_review.md` lists the test families for human review; regenerate it with
`python eval/render_seed_review.py` after editing the seeds (the validator fails while it is stale). A generated scenario keeps the core memories (paraphrase allowed,
labels unchanged), pads to 30–40 memories with ~10 hard negatives plus background, adds times, and records its seed
in a top-level `"family"` field (`load_scenario` ignores it).

`splits.json` assigns families before any generation (test 18 / val 8 / train 34; every category in val, counts
per category and per domain differ by at most 1 within a split), so all scenarios from one family stay in one split.

Generation (`eval/generate_dataset.py`, module docstring has the details): 3 scenarios of ONE family per generator
request, told to differ in names, places, brands and numbers; a rejected scenario is redrafted alone. Each scenario's
fillers follow topics drawn for it from `dataset.filler_topics`, minus topics tagged with the family's domain.
Generated memories that duplicate a core memory (core hard negatives included), and fillers that are stock templates
("favourite X"), sit on the change's domain or repeat a filler already in the split, are dropped and logged, not
rejected. The validator model also checks (e) that every REVISE/REVOKE/VERIFY/CONDITIONAL core memory is still
affected as labeled and every gold dependency still holds (its prompt states the conventions above as correct: weak or
third-party-vs-user evidence -> VERIFY; a dependent naming the changed fact as its reason and staying literally true ->
VERIFY; a memory with no stated link to the change must not be VERIFY or REVISE), and (f) that the observation is the
seed's kind of change.

`python eval/validate_dataset.py` checks the seeds and every `data/generated/<split>/*.json` (schema, gold rules
above, 30–40 memories, persistence dated after the observation, family/split match, near-duplicates within a
scenario, across splits and against dev/showcase, fillers repeated across a split's scenarios), and prints count tables per split × category / domain / action.
Limits are in `config.yaml` → `dataset`.
