import json
from types import SimpleNamespace
from unittest.mock import patch

from tot.env.graph_agent_env import _load_dataset
from tot.planner.sql2linear_pipeline import compile_query
from tot.run import (
    _apply_webqsp_topic_anchor_fallback,
    _build_sql_linear_bundle,
    _load_qa_pairs,
)


def test_sft_environment_loader_preserves_official_webqsp_question_id(tmp_path) -> None:
    qa_path = tmp_path / "train.json"
    qa_path.write_text(
        json.dumps(
            {
                "Questions": [
                    {
                        "QuestionId": "WebQTrn-42",
                        "RawQuestion": "Who was the president?",
                        "Parses": [
                            {
                                "Sparql": (
                                    "SELECT ?x WHERE { "
                                    "ns:m.042f1 ns:government.position_held ?x . }"
                                ),
                                "Answers": [
                                    {"AnswerArgument": "m.answer", "EntityName": "Answer"}
                                ],
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    dataset = _load_dataset(str(tmp_path), "WebQSP", backend="freebase_sparql")

    assert len(dataset.items) == 1
    assert dataset.items[0].qid == "WebQTrn-42"


def test_webqsp_loader_preserves_topic_anchor_and_parse_provenance(tmp_path) -> None:
    qa_path = tmp_path / "WebQSP.test.json"
    qa_path.write_text(
        json.dumps(
            {
                "Questions": [
                    {
                        "QuestionId": "WebQTest-1",
                        "RawQuestion": "Who was the president?",
                        "Parses": [
                            {
                                "ParseId": "parse-1",
                                "AnnotatorId": "ann-1",
                                "TopicEntityMid": "m.042f1",
                                "TopicEntityName": "James K. Polk",
                                "Sparql": (
                                    "SELECT ?x WHERE { "
                                    "ns:m.042f1 ns:government.position_held ?x . }"
                                ),
                                "Answers": [
                                    {"AnswerArgument": "m.answer", "EntityName": "Answer"}
                                ],
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    args = SimpleNamespace(qa_file=str(qa_path), path=str(tmp_path))

    rows = _load_qa_pairs(args)

    assert len(rows) == 1
    row = rows[0]
    assert row["topic_entity_mid"] == "m.042f1"
    assert row["topic_entity_name"] == "James K. Polk"
    assert row["parse_provenance"] == {
        "source": "official_webqsp_parse",
        "parse_index": 0,
        "parse_id": "parse-1",
        "annotator_id": "ann-1",
    }


def test_literal_only_query_is_explicitly_invalid_instead_of_reading_phantom_s0() -> None:
    output = compile_query(
        sparql=(
            "PREFIX ns: <http://rdf.freebase.com/ns/> "
            "SELECT DISTINCT ?x WHERE { "
            '?x ns:common.topic.alias "W H Smith"@en . }'
        )
    )

    assert output.status == "invalid_plan"
    assert {
        "kind": "read_before_produce",
        "step_index": 0,
        "step_uid": "s0",
        "step_kind": "node_feature_scan",
        "missing": ["S0"],
    } in output.validation_issues
    assert any(
        issue.get("kind") == "source_triple_not_lowered"
        for issue in output.validation_issues
    )


def test_unsupported_webqsp_plan_uses_only_annotated_topic_anchor() -> None:
    bundle, _ = _build_sql_linear_bundle(
        (
            "PREFIX ns: <http://rdf.freebase.com/ns/> "
            "SELECT ?x WHERE { ?x ns:test.from ?from . "
            "FILTER (xsd:dateTime(?reference) - xsd:dateTime(?from) > 0) }"
        )
    )
    qa = {
        "topic_entity_mid": "m.042f1",
        "topic_entity_name": "James K. Polk",
        "parse_provenance": {
            "source": "official_webqsp_parse",
            "parse_index": 1,
            "parse_id": "parse-2",
        },
    }

    fallback = _apply_webqsp_topic_anchor_fallback(bundle, qa)

    assert fallback["compiler_status"] == "unsupported"
    assert fallback["runtime_plan_status"] == "topic_anchor_fallback"
    assert fallback["linear"] == [
        {
            "uid": "s0",
            "kind": "retrieve",
            "produces": "S0",
            "produces_type": None,
            "requires": [],
            "retrieve": {
                "anchor_id": "m.042f1",
                "keyword": "James K. Polk",
                "provenance": {
                    "source": "official_webqsp_topic_entity",
                    "parse_id": "parse-2",
                    "parse_index": 1,
                },
            },
        }
    ]
    assert fallback["resolved_entities"] == {"James K. Polk": "m.042f1"}


def test_executable_plan_is_not_replaced_by_topic_fallback() -> None:
    bundle, _ = _build_sql_linear_bundle(
        "SELECT ?x WHERE { ns:m.anchor ns:test.relation ?x . }"
    )

    result = _apply_webqsp_topic_anchor_fallback(
        bundle,
        {"topic_entity_mid": "m.other", "topic_entity_name": "Other"},
    )

    assert result is bundle
    assert result["compiler_status"] == "executable"


def test_direct_runtime_bundle_forwards_public_property_range_resolver() -> None:
    resolver = lambda predicate: "type.float" if predicate == "test.value" else None
    output = SimpleNamespace(
        stage_linear_steps=[],
        plan_text="",
        L2_native_plan_text="",
        gated_reasons=[],
        status="executable",
        validation_issues=[],
        answer_agg=None,
        answer_agg_var=None,
    )

    with patch("tot.planner.plan_adapters._freebase_compiler") as compiler_loader:
        compile_query = compiler_loader.return_value
        compile_query.return_value = output
        _build_sql_linear_bundle(
            "SELECT ?x WHERE { ?x ns:test.value ?v . }",
            property_range_resolver=resolver,
        )

    assert compile_query.call_args.kwargs["property_range_resolver"] is resolver
