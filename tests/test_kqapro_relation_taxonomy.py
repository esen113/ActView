import json

import pytest

from tot.agent.kqapro_rule_relation_grouping import KQAProRuleRelationGrouper
from tot.ontology.kqapro_relation_taxonomy import (
    CachedJSONCaller,
    KQAProTaxonomyBuilder,
    RelationDescriptor,
    TaxonomyBuildError,
    _has_direct_assignment_support,
    _infer_atomic_fallbacks,
    is_generic_category_label,
    validate_taxonomy,
)


def descriptor(key):
    return RelationDescriptor(
        key=key,
        role="rel",
        label=key.split(":", 1)[1],
        description="Entity-to-entity relation",
        occurrence_count=1,
    )


class SemanticSplitModel:
    def invoke(self, prompt, *, expect_json=False, **kwargs):
        if "Audit this proposed KQA Pro taxonomy split" in prompt:
            return json.dumps({"verdict": "pass", "issues": []})
        if "Propose between" in prompt:
            return json.dumps(
                {
                    "categories": [
                        {
                            "label": "Temporal Relations",
                            "description": "Dates, times, and temporal boundaries associated with entities.",
                        },
                        {
                            "label": "Social and Organizational Relations",
                            "description": "Family, affiliation, and organizational links between entities.",
                        },
                    ]
                }
            )
        if "Assign every KQA Pro relation" in prompt:
            relations = []
            in_relations = False
            for line in prompt.splitlines():
                if line.strip() == "RELATIONS TO ASSIGN:":
                    in_relations = True
                    continue
                if in_relations and not line.strip():
                    if relations:
                        break
                    continue
                if in_relations and line.startswith("rel:"):
                    relations.append(line.split(" | ", 1)[0].strip())
            assignments = []
            for relation in relations:
                category_id = "C01" if any(token in relation for token in ("date", "time")) else "C02"
                assignments.append({"relation": relation, "category_id": category_id})
            return json.dumps({"assignments": assignments})
        raise AssertionError("unexpected prompt")


class GenericCategoryModel:
    def invoke(self, prompt, *, expect_json=False, **kwargs):
        return json.dumps(
            {
                "categories": [
                    {"label": "Other Relations", "description": "Everything not covered by a specific category."},
                    {"label": "Temporal Relations", "description": "Dates and temporal boundaries of facts."},
                ]
            }
        )


class CategoryNameReviewModel(SemanticSplitModel):
    def invoke(self, prompt, *, expect_json=False, **kwargs):
        if "Audit this proposed KQA Pro taxonomy split" in prompt:
            return json.dumps(
                {
                    "verdict": "fail",
                    "issues": [
                        {
                            "type": "sibling_overlap",
                            "category_ids": ["C01", "C02"],
                            "relations": ["Temporal Relations", "Social and Organizational Relations"],
                            "reason": "The two category names are incorrectly cited as if they were relation keys.",
                        }
                    ],
                }
            )
        return super().invoke(prompt, expect_json=expect_json, **kwargs)


class TypedDomainModel:
    def invoke(self, prompt, *, expect_json=False, **kwargs):
        if "Audit this proposed KQA Pro taxonomy split" in prompt:
            return json.dumps({"verdict": "pass", "issues": []})
        if "Propose between" in prompt:
            return json.dumps(
                {
                    "categories": [
                        {"label": "Temporal Fields", "description": "Dates, time zones, and calendar fields."},
                        {"label": "Quantitative Measurements", "description": "Numeric measurements and counts."},
                        {"label": "Dataset References", "description": "Textual references to external tabular datasets."},
                    ]
                }
            )
        if "Assign every KQA Pro relation" in prompt:
            assignments = []
            for line in prompt.splitlines():
                key = line.split(" | ", 1)[0].strip()
                if not key.startswith("attr:"):
                    continue
                if key == "attr:population":
                    category_id = "C02"
                elif key == "attr:tabular population":
                    category_id = "C03"
                else:
                    category_id = "C01"
                assignments.append({"relation": key, "category_id": category_id})
            return json.dumps({"assignments": assignments})
        raise AssertionError("unexpected prompt")


class LabelRepairModel:
    def invoke(self, prompt, *, expect_json=False, **kwargs):
        assert "Repair one generic category name" in prompt
        return json.dumps(
            {
                "label": "Location Scope and Applicability",
                "description": "Places that define where a fact applies, originates, or remains valid.",
            }
        )


def test_generic_category_labels_are_rejected():
    assert is_generic_category_label("Other Relations")
    assert is_generic_category_label("Other Geographic Identifiers")
    assert is_generic_category_label("Miscellaneous")
    assert is_generic_category_label("Remaining Facts")
    assert is_generic_category_label("General Location")
    assert not is_generic_category_label("General Elections")
    assert not is_generic_category_label("Geographic Identifiers")


def test_reviewer_cannot_override_direct_relation_label_support():
    relation = RelationDescriptor(
        key="attr:McCune-Reischauer romanization",
        role="attr",
        label="McCune-Reischauer romanization",
        description="Typed literal-valued attribute",
        occurrence_count=1,
        value_types=("string",),
        value_examples=("Kim Il Sung",),
    )
    category = {
        "label": "Language Romanization Systems",
        "description": "Romanization conventions and transliteration systems.",
    }

    assert _has_direct_assignment_support(relation, category)
    assert _has_direct_assignment_support(
        RelationDescriptor(
            key="qual:year of taxon name publication",
            role="qual",
            label="year of taxon name publication",
            description="Fact qualifier",
            occurrence_count=1,
            value_types=("year",),
        ),
        {
            "label": "Temporal and Chronological Information",
            "description": "Dates, time periods, and historical ordering.",
        },
    )
    assert _has_direct_assignment_support(
        RelationDescriptor(
            key="qual:languages spoken, written or signed",
            role="qual",
            label="languages spoken, written or signed",
            description="Fact qualifier",
            occurrence_count=1,
            value_types=("string",),
        ),
        {
            "label": "Cultural and Linguistic Attributes",
            "description": "Language and cultural characteristics.",
        },
    )


def test_runtime_never_falls_back_to_other_or_general_groups():
    grouper = KQAProRuleRelationGrouper(catalog_path="off")

    with pytest.raises(FileNotFoundError, match="frozen semantic relation taxonomy"):
        grouper.build_specs(items=[], id_to_rel={"R1": "rel:spouse"})


def test_atomic_fallback_diagnostics_can_be_recovered_from_cached_tree():
    roots = [
        {
            "id": "kqapro.qual",
            "role": "qual",
            "label": "Fact Qualifiers",
            "children": [
                {
                    "id": "kqapro.qual.roles",
                    "role": "qual",
                    "label": "Professional Roles",
                    "children": [
                        {
                            "id": "kqapro.qual.roles.a",
                            "role": "qual",
                            "label": "Composer Qualifier",
                            "description": "The concrete KQA Pro qualifier 'qual:composer', retained as its own semantic leaf after model-proposed grouped splits failed validation.",
                            "relations": ["qual:composer"],
                            "children": [],
                        },
                        {
                            "id": "kqapro.qual.roles.b",
                            "role": "qual",
                            "label": "Performer Qualifier",
                            "description": "The concrete KQA Pro qualifier 'qual:performer', retained as its own semantic leaf after model-proposed grouped splits failed validation.",
                            "relations": ["qual:performer"],
                            "children": [],
                        },
                    ],
                }
            ],
        }
    ]

    records = _infer_atomic_fallbacks(roots)
    assert len(records) == 1
    assert records[0]["relations"] == ["qual:composer", "qual:performer"]


def test_cached_generic_tree_label_is_repaired_without_changing_membership(tmp_path):
    relations = [descriptor("rel:location"), descriptor("rel:valid in place")]
    caller = CachedJSONCaller(LabelRepairModel(), tmp_path / "calls.jsonl", max_attempts=1)
    builder = KQAProTaxonomyBuilder(relations, caller, tmp_path, leaf_budget=2)
    roots = [
        {
            "id": "kqapro.rel",
            "role": "rel",
            "label": "Entity Relations",
            "description": "Entity relations.",
            "depth": 0,
            "relations": [item.key for item in relations],
            "children": [
                {
                    "id": "kqapro.rel.general-location",
                    "role": "rel",
                    "label": "General Location",
                    "description": "Broad location information.",
                    "depth": 1,
                    "relations": [item.key for item in relations],
                    "children": [],
                }
            ],
        }
    ]

    builder._repair_generic_tree_labels(roots)
    repaired = roots[0]["children"][0]
    assert repaired["label"] == "Location Scope and Applicability"
    assert repaired["relations"] == [item.key for item in relations]


def test_unverifiable_reviewer_relation_references_are_ignored(tmp_path):
    descriptors = [
        descriptor("rel:date of birth"),
        descriptor("rel:start time"),
        descriptor("rel:parent organization"),
        descriptor("rel:spouse"),
    ]
    caller = CachedJSONCaller(CategoryNameReviewModel(), tmp_path / "calls.jsonl", max_attempts=1)
    builder = KQAProTaxonomyBuilder(
        descriptors,
        caller,
        tmp_path,
        leaf_budget=2,
        max_children=4,
        assignment_batch_size=4,
        max_depth=4,
    )

    catalog = builder.build(model_name="fake", source_path="mini-kb.json")
    assert validate_taxonomy(catalog, (item.key for item in descriptors), expected_count=4)["valid"]


def test_string_valued_temporal_domain_is_allowed_but_numeric_text_is_separate(tmp_path):
    descriptors = [
        RelationDescriptor("attr:located in time zone", "attr", "located in time zone", "x", 1, ("string",)),
        RelationDescriptor("attr:calendar name", "attr", "calendar name", "x", 1, ("string",)),
        RelationDescriptor("attr:population", "attr", "population", "x", 1, ("quantity",)),
        RelationDescriptor("attr:tabular population", "attr", "tabular population", "x", 1, ("string",)),
    ]
    caller = CachedJSONCaller(TypedDomainModel(), tmp_path / "calls.jsonl", max_attempts=1)
    builder = KQAProTaxonomyBuilder(
        descriptors,
        caller,
        tmp_path,
        leaf_budget=2,
        max_children=4,
        assignment_batch_size=4,
        max_depth=4,
    )

    catalog = builder.build(model_name="fake", source_path="mini-kb.json")
    assert validate_taxonomy(catalog, (item.key for item in descriptors), expected_count=4)["valid"]


def test_builder_creates_complete_semantic_partition_and_runtime_projects_it(tmp_path):
    descriptors = [
        descriptor("rel:date of birth"),
        descriptor("rel:start time"),
        descriptor("rel:parent organization"),
        descriptor("rel:spouse"),
    ]
    caller = CachedJSONCaller(SemanticSplitModel(), tmp_path / "calls.jsonl", max_attempts=2)
    builder = KQAProTaxonomyBuilder(
        descriptors,
        caller,
        tmp_path,
        leaf_budget=2,
        max_children=4,
        assignment_batch_size=2,
        max_depth=4,
    )
    assert builder.atomic_fallback_max_relations == 6
    catalog = builder.build(model_name="fake", source_path="mini-kb.json")
    audit = validate_taxonomy(catalog, (item.key for item in descriptors), expected_count=4)

    assert audit["valid"] is True
    assert audit["max_leaf_size"] == 2
    assert audit["generic_category_count"] == 0

    catalog_path = tmp_path / "taxonomy.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    grouper = KQAProRuleRelationGrouper(leaf_budget=2, max_depth=4, catalog_path=str(catalog_path))
    specs, diagnostics = grouper.build_specs(
        items=[],
        id_to_rel={"R1": "rel:date of birth", "R2": "rel:spouse"},
    )

    assert diagnostics["protocol"] == "kqapro_frozen_semantic_taxonomy_v1"
    assert diagnostics["fallback_relation_count"] == 0
    assert [child["label"] for child in specs[0]["children"]] == [
        "Temporal Relations",
        "Social and Organizational Relations",
    ]
    assert {rid for child in specs[0]["children"] for rid in child["ids"]} == {"R1", "R2"}


def test_builder_never_falls_back_to_generic_category(tmp_path):
    descriptors = [descriptor(f"rel:relation {index}") for index in range(3)]
    caller = CachedJSONCaller(GenericCategoryModel(), tmp_path / "calls.jsonl", max_attempts=2)
    builder = KQAProTaxonomyBuilder(
        descriptors,
        caller,
        tmp_path,
        leaf_budget=2,
        max_children=4,
        assignment_batch_size=3,
        max_depth=4,
        split_attempts=1,
    )

    with pytest.raises(TaxonomyBuildError, match="failed after"):
        builder.build(model_name="fake", source_path="mini-kb.json")
