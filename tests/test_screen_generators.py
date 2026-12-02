"""eval/screen_generators.py: config for a candidate generator and the full-dataset cost projection (no LLM)."""
import pytest

from csmr.config import load_config
from eval import screen_generators as sg


def test_screen_config_sets_generator_and_reasoning_without_touching_the_file_config():
    cfg = sg.screen_config("z-ai/glm-5.3-flash", {"enabled": True}, [])
    assert cfg["dataset"]["generator_model"] == "z-ai/glm-5.3-flash"
    assert cfg["llm"]["endpoints"]["z-ai/glm-5.3-flash"]["params"]["extra_body"]["reasoning"] == {"enabled": True}
    fresh = load_config()
    assert fresh["llm"]["endpoints"]["z-ai/glm-5.3-flash"]["params"]["extra_body"]["reasoning"] == {"max_tokens": 8000}
    assert fresh["dataset"]["generator_model"] != "z-ai/glm-5.3-flash"


def test_unknown_model_is_refused():
    with pytest.raises(SystemExit, match="no llm.endpoints entry"):
        sg.screen_config("nobody/model", None, [])


def test_projection_counts_failed_jobs_spend_against_accepted_scenarios():
    summ = {"accepted": 4, "scenarios": 8, "requests": {"generate": {"cost_usd": 0.06}, "validate": {"cost_usd": 0.02}}}
    p = sg.projection(summ, 448)
    assert p == {"cost_usd": 0.08, "per_accepted": 0.02, "full_dataset_per_accepted": 8.96, "full_dataset_per_job": 4.48}
    assert sg.projection({**summ, "accepted": 0}, 448)["full_dataset_per_accepted"] is None
