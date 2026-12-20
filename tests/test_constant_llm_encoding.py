from types import SimpleNamespace

from tot.agent.stage_manager import StageManager
from tot.sft.generate_freebase_plan_sft import ConstantLLM


def test_constant_llm_encoding_supports_stage_log_trimming():
    manager = StageManager(SimpleNamespace(llm=ConstantLLM()))

    trimmed = manager._trim_to_token_limit("zero one two three four", 3)

    assert trimmed == "two three four"
