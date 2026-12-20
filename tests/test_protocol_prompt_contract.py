import json
import re

import pytest

from tot.prompts.freebase_system_prompt import FREEBASE_FEWSHOT_POOL, FREEBASE_SYSTEM_PROMPT
from tot.prompts.graph_prompts import GRAPH_AGENT_INSTRUCTION
from tot.prompts.kqapro_system_prompt import KQAPRO_SYSTEM_PROMPT
from tot.prompts.wikidata_system_prompt import WIKIDATA_SYSTEM_PROMPT
from tot.protocol.actions import action_registry
from tot.protocol.prompt_contract import PromptContractState, prompt_contract_renderer


@pytest.mark.parametrize(
    ("profile", "prompt"),
    [
        (
            "freebase",
            FREEBASE_SYSTEM_PROMPT,
        ),
        (
            "kqapro",
            KQAPRO_SYSTEM_PROMPT,
        ),
        (
            "wikidata",
            WIKIDATA_SYSTEM_PROMPT,
        ),
    ], ids=("freebase", "kqapro", "wikidata"),
)
def test_registered_action_help_and_shared_disclosure_have_one_owner(profile, prompt):
    help_text = action_registry.prompt_help(profile)

    assert prompt.count(help_text) == 1
    assert prompt.count(prompt_contract_renderer.render_schema_disclosure_help()) == 1
    assert prompt.count(prompt_contract_renderer.render_action_help(profile)) == 1
    assert "schema_field.p" not in prompt
    assert "schema_class.p" not in prompt
    assert "same pre-action Observation" in prompt
    assert "Ordinary constant Filter and OrderBy do not require NodeFeature" in prompt
    assert "FeatureReference is internal metadata, not a model action" in prompt
    assert "Small schema lists show exact entries directly, without Expand" in prompt
    assert 'submit your answer with Finish' in prompt
    assert 'Answer correctness is evaluated after submission' in prompt
    assert "original ontology namespaces under the same navigation rules" in prompt
    assert '"catalog_scope":"classes"' in prompt
    assert "Always start with RetrieveNode" not in prompt


def test_prompt_help_rejects_an_unknown_profile():
    with pytest.raises(KeyError, match="unknown_prompt_help_profile"):
        action_registry.prompt_help("unknown")


def test_kqa_existing_bound_relation_and_projection_arguments_are_documented():
    help_text = action_registry.prompt_help("kqapro")
    examples = [json.loads(raw) for raw in re.findall(r'(\{"name":"MatchFact".*\})', help_text)]
    bound = next(row for row in examples if row["args"].get("key") == "*")
    assert bound["args"]["scope"] == "relation"
    assert {"head_set", "tail_set"} <= bound["args"].keys()
    action_registry.validate_structure(bound)
    assert '"selection":"all|first|last"' in help_text
    assert "does not identify a particular relation in advance" in help_text


def test_phase_contract_allows_legal_reexpansion_without_progressless_repeats():
    tail = prompt_contract_renderer.render_phase_tail("action", PromptContractState())
    assert "do NOT repeat a previous action signature" not in tail
    assert "Re-expansion after a consumed surface is allowed" in tail
    assert "Use only currently public schema" in tail
    assert "ExpandSeq and next_page" in tail


def test_generic_graph_prompt_consumes_shared_help_and_removes_latest_only_rule():
    unescaped = GRAPH_AGENT_INSTRUCTION.replace("{{", "{").replace("}}", "}")
    assert unescaped.count(prompt_contract_renderer.render_action_help()) == 1
    assert "Currently you can use **Six** graph actions" not in unescaped
    assert "only on feature keys that appear in the latest Observation" not in unescaped
    assert "constraint or ordering need not be read first" in unescaped


def test_question_only_start_explains_public_identity_navigation():
    legacy = prompt_contract_renderer.render_phase_tail("action", PromptContractState())
    public = prompt_contract_renderer.render_phase_tail(
        "action", PromptContractState(question_only_inputs=True)
    )
    assert "QUESTION-ONLY START" not in legacy
    assert '"catalog_scope":"identity_candidates"' in public
    assert "identity_not_visible" in public
    assert "does not search undisclosed names" in public
    assert "No starting ID is supplied by the benchmark" in public


@pytest.mark.parametrize("example", FREEBASE_FEWSHOT_POOL, ids=range(len(FREEBASE_FEWSHOT_POOL)))
def test_fewshots_never_batch_hidden_cross_layer_expansions(example):
    observation = ""
    blocks = re.findall(
        r"(?:^|\n)(Observation|Thought|Action):\n(.*?)(?=\n(?:Observation|Thought|Action):\n|\Z)",
        example, flags=re.DOTALL,
    )
    for kind, body in blocks:
        if kind == "Observation":
            observation = body
        if kind != "Action":
            continue
        action = json.loads(body.strip().splitlines()[0])
        action_registry.canonicalize(action)
        if action["name"] not in {"Expand", "ExpandSeq"}:
            continue
        args = action["args"]
        steps = args["steps"] if action["name"] == "ExpandSeq" else (args,)
        for step in steps:
            for category_id in step["category_ids"]:
                assert category_id in observation
                if re.search(r"\.p\d+$", category_id):
                    assert f"next_page={category_id}" in observation
            for source in step.get("node_ids", ()):
                assert source in observation
            if step.get("catalog_scope"):
                assert f"catalog_scope={step['catalog_scope']}" in observation


def test_direct_filter_example_uses_question_constant_without_feature_probe():
    example = next(item for item in FREEBASE_FEWSHOT_POOL if "constrain films using a visible field" in item)
    assert "runtime <float, minutes>" in example
    assert '"value":120' in example
    assert "120 minutes" in example
    assert "NodeFeature" not in example


def test_class_root_help_is_backend_neutral_and_catalog_aware():
    help_text = prompt_contract_renderer.render_class_root_help()
    assert "GrailQA" not in help_text
    assert "disclose it through the class catalog first" in help_text
    for raw in re.findall(r"^- (\{.*\})$", help_text, flags=re.MULTILINE):
        action_registry.validate_structure(json.loads(raw))
