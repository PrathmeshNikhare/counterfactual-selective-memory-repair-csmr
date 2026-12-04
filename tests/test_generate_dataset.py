"""eval/generate_dataset.py with the LLM and the embedder stubbed: gold comes from code, ids are shuffled, rejections
redraft with reasons, resume and sharding work."""
import csv
import json
import re
import sys
import zlib

import diskcache
import numpy as np
import pytest

from csmr import llm
from csmr.config import ROOT, load_config
from eval import generate_dataset as gd
from eval import validate_dataset as vd

CFG = load_config()
DS = CFG["dataset"]
VERSION, FAMS, SPLIT_OF = gd.load_seeds(ROOT / "data/seeds")
FAM = "two_hop__vehicle"  # test split; M1 REVOKE root, M2-M4 REVISE dependents, M5/M6 hard negatives
PASS = {k: [] for k in gd.CHECKS}


def _emb(texts):  # deterministic near-orthogonal unit vectors; identical texts collide
    v = np.stack([np.random.default_rng(zlib.crc32(t.encode())).normal(size=256) for t in texts]) if texts \
        else np.zeros((0, 256))
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def draft(fam, tag="a", n_hn=10, n_total=34, n_pers=4, n_newq=2):
    """A well-formed generator draft for a seed family. Includes a bogus gold_action the code must ignore."""
    core = [{"id": m["id"], "text": f"[{tag}] new version of: {m['text']}", "entity": "user"}
            for m in fam["core_memories"]]
    mem = lambda p, i: {"id": f"{p}{i}", "text": f"[{tag}] fact {p}{i}.", "entity": "user", "attribute": f"a_{p}{i}",
                        "source": "user", "gold_action": "REVOKE"}
    n_fill = n_total - len(core) - n_hn
    return {"specifics": [f"Brand-{tag}"], "observation": f"[{tag}] something changed.", "core_memories": core,
            "hard_negatives": [mem("H", i) for i in range(1, n_hn + 1)],
            "fillers": [mem("F", i) for i in range(1, n_fill + 1)],
            "persistence_memories": [mem("P", i) for i in range(1, n_pers + 1)],
            "seed_questions": [{"index": i, "q": f"[{tag}] {q['q']}", "gold_answer": f"[{tag}] {q['gold_answer']}"}
                               for i, q in enumerate(fam["eval_questions"])],
            "new_questions": [{"q": f"[{tag}] about H{i}?", "gold_answer": "As stored.", "depends_on": [f"H{i}"]}
                              for i in range(1, n_newq + 1)]}


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """LLM stub: generator model -> one draft per SCENARIO slot of the prompt's SEED family (tag = family, generator
    calls so far, position),
    validator -> verdicts[i] in turn (last one repeats); the validator call numbered quota_at raises QuotaExhausted.
    Returns the call log."""
    monkeypatch.setattr(llm, "_cache", diskcache.Cache(str(tmp_path / "cache")))
    monkeypatch.setattr(vd, "embed", _emb)
    monkeypatch.setattr(gd, "embed", _emb)
    monkeypatch.setattr(vd, "reference_texts", lambda: ["a dev text"])
    state = {"calls": [], "verdicts": [PASS], "quota_at": None}

    def _complete(model, system, prompt, json_mode, max_tokens, cfg):
        state["calls"].append((model, prompt))
        if model == DS["generator_model"]:
            n = sum(m == model for m, _ in state["calls"])
            f = re.search(r"SEED family (\S+) ", prompt).group(1)
            return json.dumps({"scenarios": [draft(FAMS[f], tag=f"{f}-{n}-{i}")
                                             for i in range(prompt.count("=== SCENARIO"))]})
        assert model == DS["validator_model"]
        n = sum(m == model for m, _ in state["calls"])
        if n == state["quota_at"]:
            raise llm.QuotaExhausted(llm.QUOTA_MSG)
        return json.dumps(state["verdicts"][min(n, len(state["verdicts"])) - 1])

    monkeypatch.setattr(llm, "_complete", _complete)
    return state


def _run(tmp_path, families=(FAM,), per_family=1):
    jobs = gd.plan_jobs(FAMS, SPLIT_OF, ["test", "val", "train"], list(families), per_family, CFG, "1/1")
    return gd.run(tmp_path / "out", jobs, FAMS, SPLIT_OF, VERSION, CFG)


def test_scenario_gold_from_code_and_valid(fake, tmp_path):
    assert _run(tmp_path) == 1
    path = tmp_path / "out" / "test" / f"{FAM}__00.json"
    s = json.loads(path.read_text(encoding="utf-8"))
    g, seed = s["gold"], FAMS[FAM]
    by_role = {}
    for i, r in g["roles"].items():
        by_role.setdefault(r, []).append(i)
    assert [g["actions"][i] for i in by_role["root"]] == ["REVOKE"]
    assert sorted(g["actions"][i] for i in by_role["dependent"]) == ["REVISE"] * 3
    added = by_role["generated_hard_negative"] + by_role["filler"]
    assert len(by_role["generated_hard_negative"]) == 10 and {g["actions"][i] for i in added} == {"KEEP"}
    assert len(g["dependencies"]) == len(seed["dependencies"]) and g["dependencies"][0][0] == by_role["root"][0]
    assert s["observation"]["source"] == seed["observation"]["source"]
    assert {m["source"] for m in s["memories"] if g["roles"][m["id"]] != "filler"} >= {"user"}
    assert s["generation"]["generator_model"] == DS["generator_model"]
    assert s["generation"]["validator_model"] == DS["validator_model"]
    assert s["generation"]["prompt_sha"] == gd.PROMPT_SHA
    assert s["generation"]["seed_version"] == VERSION and s["generation"]["seed_sha"] == gd.family_sha(seed)
    assert 4 <= len(g["eval_questions"]) <= 6
    assert vd.check_scenario(path, "test", SPLIT_OF, DS)[0] == []
    assert "gold_action" not in json.dumps(s["memories"])


def test_pending_follows_verify_labels(fake, tmp_path):
    fid = "weak_evidence__job"  # root and dependents VERIFY
    _run(tmp_path, [fid])
    s = json.loads(next((tmp_path / "out").glob(f"*/{fid}__00.json")).read_text(encoding="utf-8"))
    acts = s["gold"]["actions"]
    for q in s["gold"]["eval_questions"]:
        assert q.get("pending", False) == any(acts[i] == "VERIFY" for i in q["depends_on"])
    assert any(q.get("pending") for q in s["gold"]["eval_questions"])


def test_ids_shuffled_and_times_spread(fake):
    fam = FAMS[FAM]
    d, problems, _ = gd.parse_draft(fam, draft(fam), gd.make_plan(fam, 0, CFG), CFG)
    assert problems == []
    roots, oldest_core = set(), 0
    for k in range(12):
        plan = gd.make_plan(fam, k, CFG)
        s, _ = gd.assemble(fam, d, plan, k, {})
        root = next(i for i, r in s["gold"]["roles"].items() if r == "root")
        roots.add(root)
        times = {m["id"]: m["time"] for m in s["memories"]}
        core = [i for i, r in s["gold"]["roles"].items() if r in ("root", "dependent", "hard_negative")]
        oldest_core += min(times, key=times.get) in core
        assert all(t < plan["obs_time"] for t in times.values())
        assert all(p["time"] > plan["obs_time"] for p in s["gold"]["persistence_memories"])
        lo, hi = DS["obs_hours"]  # waking hours, sessions included
        hours = [int(t[11:13]) for t in [*times.values(), *(p["time"] for p in s["gold"]["persistence_memories"])]]
        assert all(lo <= h <= hi for h in hours)
    assert len(roots) > 3 and oldest_core < 12


def test_draft_problems_are_reported(fake):
    fam = FAMS[FAM]
    bad = draft(fam, n_hn=3)
    bad["core_memories"] = bad["core_memories"][1:]
    bad["new_questions"][0]["depends_on"] = ["F1"]
    _, problems, _ = gd.parse_draft(fam, bad, gd.make_plan(fam, 0, CFG), CFG)
    text = "\n".join(problems)
    assert "core_memories must rewrite exactly" in text and "3 hard_negatives" in text and "new_questions" in text


def test_surplus_fillers_trimmed_to_plan(fake):
    fam = FAMS[FAM]
    plan = gd.make_plan(fam, 0, CFG)
    d, problems, dropped = gd.parse_draft(fam, draft(fam, n_total=50, n_pers=7), plan, CFG)
    assert problems == [] and dropped == []
    assert len(d["core"]) + len(d["hn"]) + len(d["fill"]) == len(fam["core_memories"]) + plan["n_hn"] + plan["n_fill"]
    assert len(d["pers"]) == DS["persistence_max"]


def test_seed_copy_rejected(fake, tmp_path):
    fam = FAMS[FAM]
    raw = draft(fam)
    raw["core_memories"][0]["text"] = fam["core_memories"][0]["text"]  # verbatim seed text
    d, _, _ = gd.parse_draft(fam, raw, gd.make_plan(fam, 0, CFG), CFG)
    s, _ = gd.assemble(fam, d, gd.make_plan(fam, 0, CFG), 0, {})
    errs = gd.code_checks(s, d, fam, "test", SPLIT_OF, ["x"], [], CFG)
    assert any("too close to the seed" in e for e in errs)


def test_rejection_redrafts_with_reasons(fake, tmp_path):
    fake["verdicts"] = [{**PASS, "keep_affected": [{"id": "P1", "reason": "it is stale"}]}, PASS]
    assert _run(tmp_path) == 1
    log = [json.loads(x) for x in (tmp_path / "out" / "log" / f"{FAM}__00.jsonl").read_text("utf-8").splitlines()]
    assert [a["accepted"] for a in log] == [False, True] and log[0]["stage"] == "validator"
    assert log[0]["checks"]["a"] == 1 and log[0]["reasons"][0].startswith("(a) ")
    gen_prompts = [p for m, p in fake["calls"] if m == DS["generator_model"]]
    assert "rejected for these reasons" in gen_prompts[1] and "it is stale" in gen_prompts[1]
    assert log[0]["reasons"][0].startswith('(a) P1 "')


def test_gives_up_after_max_regenerations(fake, tmp_path):
    fake["verdicts"] = [{**PASS, "unsupported_answers": [{"id": "Q1", "reason": "no"}]}]
    assert _run(tmp_path) == 0
    assert not (tmp_path / "out" / "test" / f"{FAM}__00.json").exists()
    summ = gd.summarize(tmp_path / "out")
    assert summ["failed"] == [f"{FAM}__00"] and summ["attempts"] == DS["max_regenerations"] + 1
    assert summ["rejection_rate"] == 1.0 and summ["validator_checks_failed"] == {"b": DS["max_regenerations"] + 1}


def test_resume_skips_existing(fake, tmp_path):
    _run(tmp_path, per_family=2)
    n = len(fake["calls"])
    assert _run(tmp_path, per_family=2) == 0 and len(fake["calls"]) == n


def test_later_scenarios_avoid_earlier_specifics(fake, tmp_path):
    _run(tmp_path, per_family=DS["scenarios_per_request"] + 1)  # two batches
    gen_prompts = [p for m, p in fake["calls"] if m == DS["generator_model"]]
    assert len(gen_prompts) == 2 and gen_prompts[0].count("=== SCENARIO") == DS["scenarios_per_request"]
    assert "Other scenarios" not in gen_prompts[0] and f"Brand-{FAM}-1-0" in gen_prompts[1]


THREE = [FAM, "weak_evidence__job", next(f for f in FAMS if SPLIT_OF[f] == "val")]


def test_batch_is_one_family_and_rejects_are_redrafted_alone(fake, tmp_path):
    fake["verdicts"] = [PASS, {**PASS, "unsupported_answers": [{"id": "Q1", "reason": "wrong"}]}, PASS, PASS]
    assert _run(tmp_path, [FAM, "weak_evidence__job"], per_family=3) == 6
    gen_prompts = [p for m, p in fake["calls"] if m == DS["generator_model"]]
    fams = [re.search(r"SEED family (\S+) ", p).group(1) for p in gen_prompts]
    assert [p.count("=== SCENARIO") for p in gen_prompts] == [3, 1, 3] and fams == [FAM, FAM, "weak_evidence__job"]
    assert all(p.count("SEED family") == 1 for p in gen_prompts)
    assert "independent people" in gen_prompts[0] and "independent people" not in gen_prompts[1]
    assert "wrong" in gen_prompts[1] and f"Brand-{FAM}-1-0" in gen_prompts[1]  # avoids the batch's other specifics
    logs = [(tmp_path / "out" / "log" / f"{FAM}__{k:02d}.jsonl").read_text("utf-8").count("\n") for k in range(3)]
    assert logs == [1, 2, 1]


def test_quota_stop_mid_batch_resumes_from_cache(fake, tmp_path):
    fake["quota_at"] = 2  # validator quota runs out on the batch's second scenario
    with pytest.raises(SystemExit, match="rerun the same command"):
        _run(tmp_path, per_family=3)
    assert not list((tmp_path / "out").glob("*/*.json"))
    fake["quota_at"] = None
    assert _run(tmp_path, per_family=3) == 3
    assert sum(m == DS["generator_model"] for m, _ in fake["calls"]) == 1  # the draft came from the cache


def test_verification_csv_lists_test_scenarios_only(fake, tmp_path):
    _run(tmp_path, THREE)
    [path] = (tmp_path / "out" / "verify").glob("test_*.csv")
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    assert {r["scenario"] for r in rows} == {f"{f}__00" for f in THREE if SPLIT_OF[f] == "test"} == {f"{FAM}__00"}
    s = json.loads((tmp_path / "out" / "test" / f"{FAM}__00.json").read_text(encoding="utf-8"))
    mine = [r for r in rows if r["scenario"] == s["id"]]
    assert len(mine) == 1 + len(s["memories"]) + len(s["gold"]["persistence_memories"]) + len(s["gold"]["eval_questions"])
    assert mine[0]["item"] == "observation" and any(r["label"] == "REVOKE (root)" for r in mine)


def test_quota_stops_run(fake, tmp_path, monkeypatch):
    def boom(*a):
        raise llm.QuotaExhausted(llm.QUOTA_MSG)
    monkeypatch.setattr(llm, "_complete", boom)
    with pytest.raises(SystemExit, match="rerun the same command"):
        _run(tmp_path)


def test_shards_partition_by_family():
    fams = [f for f in FAMS if SPLIT_OF[f] == "test"]
    shards = [gd.plan_jobs(FAMS, SPLIT_OF, ["test"], None, 2, CFG, f"{i}/3") for i in (1, 2, 3)]
    jobs = [j for s in shards for j in s]
    assert sorted(jobs) == sorted((f, k, "test") for f in fams for k in range(2))
    owner = {f: i for i, s in enumerate(shards) for f, _, _ in s}
    assert all(owner[f] == i for i, s in enumerate(shards) for f, _, _ in s)


def test_validator_prompt_hides_nothing_needed_and_marks_dependents(fake, tmp_path):
    _run(tmp_path)
    p = [p for m, p in fake["calls"] if m == DS["validator_model"]][0]
    assert "dependent" in p and "[REVOKE]" in p and all(x in p for x in FAMS[FAM]["forbidden"])


def test_refuses_to_mix_generators(fake, tmp_path):
    _run(tmp_path)
    other = load_config(overrides=["dataset.generator_model=some-other-model"])
    jobs = gd.plan_jobs(FAMS, SPLIT_OF, ["test"], ["two_hop__devices"], 1, other, "1/1")
    with pytest.raises(SystemExit, match="one generator per dataset"):
        gd.run(tmp_path / "out", jobs, FAMS, SPLIT_OF, VERSION, other)


def test_inapplicable_findings_are_ignored_but_logged(fake):
    fam = FAMS[FAM]
    d, _, _ = gd.parse_draft(fam, draft(fam), gd.make_plan(fam, 0, CFG), CFG)
    s, draft_id = gd.assemble(fam, d, gd.make_plan(fam, 0, CFG), 0, {"n_seed_questions": 3})
    roles = s["gold"]["roles"]
    root = next(i for i, r in roles.items() if r == "root")
    filler = next(i for i, r in roles.items() if r == "filler")
    hn_q = f"Q{len(s['gold']['eval_questions'])}"  # last question: about a generated hard negative
    v = {**PASS, "keep_affected": [{"id": root, "reason": "x"}, {"id": filler, "reason": "y"}],
         "label_problems": [{"id": filler, "reason": "z"}], "leaky_questions": [{"id": hn_q, "reason": "w"}]}
    kept, ignored = gd.validator_reasons(v, s, draft_id)
    assert kept == [f'(a) {draft_id[filler]} "{next(m["text"] for m in s["memories"] if m["id"] == filler)}": y']
    assert len(ignored) == 3 and ignored[0].startswith("(a) M1 ")  # the root is seed M1


# ---------------------------------------------------------------- fillers, drops, validator checks (e)/(f)
def test_filler_topics_per_scenario_never_the_family_domain():
    fam = FAMS[FAM]  # domain vehicle
    plans = [gd.make_plan(fam, k, CFG) for k in range(3)]
    banned = {t for t, doms in DS["filler_topics"].items() if fam["domain"] in doms}
    for p in plans:
        assert len(p["filler_topics"]) == p["n_fill"] + DS["filler_spare"] == len(set(p["filler_topics"]))
        assert not banned & set(p["filler_topics"])
    assert len({tuple(p["filler_topics"]) for p in plans}) == 3
    prompt = gd.gen_prompt(fam, [(p, [], []) for p in plans])
    assert prompt.count("SEED family") == 1 and prompt.count("=== SCENARIO") == 3
    assert f"F1: {plans[1]['filler_topics'][0]}" in prompt and "already in the scenario" in prompt


def test_core_duplicates_and_bad_fillers_are_dropped_not_rejected(fake, tmp_path):
    fam = FAMS[FAM]
    raw = draft(fam, n_total=36)
    raw["hard_negatives"].append({"id": "H11", "text": raw["core_memories"][4]["text"], "entity": "user",
                                  "attribute": "dup", "source": "user"})  # repeats a core hard negative
    raw["new_questions"].append({"q": "About the dup?", "gold_answer": "x", "depends_on": ["H11"]})
    raw["fillers"][0]["text"] = "The user's favourite colour is teal."
    raw["fillers"][1]["text"] = raw["observation"]                       # on the change's domain
    raw["fillers"][2]["text"] = "The user restores old Lambretta scooters."
    plan = gd.make_plan(fam, 0, CFG)
    d, problems, dropped = gd.parse_draft(fam, raw, plan, CFG, prior_fillers=["The user restores old Lambretta scooters."])
    assert problems == [], problems
    text = "\n".join(dropped)
    assert "H11" in text and "duplicates core memory M5" in text and "its hard negative was dropped" in text
    assert "F1 " in text and "stock template" in text
    assert "F2 " in text and "on the change's domain" in text and "F3 " in text and "repeats a filler" in text
    assert "H11" not in d["hn"] and not {"F1", "F2", "F3"} & set(d["fill"])
    assert all("About the dup" not in q["q"] for q in d["new_questions"])


def test_drops_are_logged_and_too_many_drops_reject(fake, tmp_path):
    fam = FAMS[FAM]
    raw = draft(fam)
    for h in raw["hard_negatives"][:5]:
        h["text"] = raw["core_memories"][0]["text"]
    d, problems, dropped = gd.parse_draft(fam, raw, gd.make_plan(fam, 0, CFG), CFG)
    assert d is None and any("hard_negatives (after drops)" in p for p in problems) and len(dropped) >= 5


def test_fillers_do_not_repeat_across_the_split(fake, tmp_path, monkeypatch):
    real = draft

    def same_fillers(fam, tag="a", **kw):  # every draft uses the same filler texts
        r = real(fam, tag, **kw)
        for i, f in enumerate(r["fillers"]):
            f["text"] = f"Shared filler {i}."
        return r
    monkeypatch.setattr(sys.modules[__name__], "draft", same_fillers)
    assert _run(tmp_path, per_family=2) == 1  # 2nd scenario loses all its fillers -> too few memories -> fails
    logs = [json.loads(x) for x in (tmp_path / "out" / "log" / f"{FAM}__01.jsonl").read_text("utf-8").splitlines()]
    assert all(any("repeats a filler" in x for x in a["dropped"]) for a in logs)
    first = json.loads(next((tmp_path / "out").glob(f"*/{FAM}__00.json")).read_text(encoding="utf-8"))
    assert gd._fillers(first)  # the first scenario kept its fillers
    assert gd.summarize(tmp_path / "out")["dropped"]["repeats a filler"] > 0


def test_validator_sees_seed_observation_and_judges_dependencies(fake, tmp_path):
    fake["verdicts"] = [{**PASS, "label_problems": [{"id": "M1->M2", "reason": "no longer relies"}],
                         "observation_kind": [{"id": "OBS", "reason": "a purchase, not a theft"}]}, PASS]
    assert _run(tmp_path) == 1
    p = [p for m, p in fake["calls"] if m == DS["validator_model"]][0]
    assert FAMS[FAM]["observation"]["text"] in p and '"observation_kind"' in p
    log = [json.loads(x) for x in (tmp_path / "out" / "log" / f"{FAM}__00.jsonl").read_text("utf-8").splitlines()]
    assert log[0]["checks"]["f"] == 1 and any(r.startswith("(f) the observation") for r in log[0]["reasons"])
    s = json.loads(next((tmp_path / "out").glob(f"*/{FAM}__00.json")).read_text(encoding="utf-8"))
    a, b = s["gold"]["dependencies"][0]
    v = {**PASS, "label_problems": [{"id": f"{a} → {b}", "reason": "x"}, {"id": f"{b} -> {a}", "reason": "y"}]}
    kept, ignored = gd.validator_reasons(v, s, {})
    assert kept == [f"(e) dependency {a} -> {b}: x"] and len(ignored) == 1  # reversed pair is not a gold dependency


def test_generator_config_is_glm_capped_and_fp8_pinned():
    assert DS["generator_model"] == "z-ai/glm-5.3-flash"
    body = CFG["llm"]["endpoints"]["z-ai/glm-5.3-flash"]["params"]["extra_body"]
    assert body["reasoning"] == {"max_tokens": 8000}
    assert body["provider"] == {"order": ["novita", "siliconflow"], "quantizations": ["fp8"], "allow_fallbacks": False}
    pipe = CFG["llm"]["endpoints"][CFG["llm"]["model"]]["params"]["extra_body"]["provider"]
    assert pipe == {"order": ["groq"], "allow_fallbacks": False}


def test_serving_provider_is_recorded_per_scenario(fake, tmp_path, monkeypatch):
    stub = llm._complete

    def with_usage(model, *a):
        out = stub(model, *a)
        llm.usage_log.append({"model": model, "provider": "Novita" if model == DS["generator_model"] else "Groq"})
        return out

    monkeypatch.setattr(llm, "_complete", with_usage)
    assert _run(tmp_path) == 1
    s = json.loads((tmp_path / "out" / "test" / f"{FAM}__00.json").read_text(encoding="utf-8"))
    assert s["generation"]["generator_provider"] == "Novita"


# Check (e) conventions (docs/DATASET_NOTE.md): stubs. The validator model applies them; offline we can only check that
# the prompt it sees for a seed of each kind states the convention.
def _val_prompt(fid):
    from eval.check_seed_labels import seed_scenario
    return gd.val_prompt(seed_scenario(FAMS[fid]), FAMS[fid])


@pytest.mark.parametrize("fid", ["weak_evidence__residence", "conflicting_source__vehicle"])
def test_check_e_convention_i_weak_or_third_party_evidence_is_verify(fid):
    p = _val_prompt(fid)
    assert "(i) weak evidence" in p and "third_party report contradicting" in p and "are VERIFY" in p
    assert {a for a in seed_actions(fid)} <= {"VERIFY", "KEEP"}


def test_check_e_convention_ii_named_reason_dependent_is_verify():
    fid = "two_hop__health_habit"  # M4: "... mostly for their gym sessions"
    p = _val_prompt(fid)
    assert "(ii) reason removed" in p and '"mainly for X"' in p
    m4 = next(m for m in FAMS[fid]["core_memories"] if m["id"] == "M4")
    assert "mostly for" in m4["text"] and m4["gold_action"] == "VERIFY"


def test_check_e_convention_iii_unlinked_memory_not_verify_or_revise():
    p = _val_prompt("one_hop__finances")
    assert "(iii) a memory whose text has no stated link to the change must not be VERIFY or REVISE" in p


def seed_actions(fid):
    return [m["gold_action"] for m in FAMS[fid]["core_memories"]]
