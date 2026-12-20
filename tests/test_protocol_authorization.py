from tot.protocol.authorization import authorize
from tot.protocol.catalog import SchemaBinding, SchemaEntry, SchemaFrontier
from tot.protocol.evidence import EvidenceFrontier, schema_frontier_observation
from tot.protocol.profiles import profile_registry


OBS = {"kind": "observation", "observation_id": "O1"}


def test_quantity_policy_never_silently_runs_on_an_unsupported_backend():
    action = {"name": "Compare", "args": {"from_set": "S0", "value": "5 minute", "unit_policy": "same_unit"}}
    for dataset in ("CWQ", "WebQSP", "GrailQA", "LC-QuAD2"):
        result = authorize(action, EvidenceFrontier(sets={"S0": OBS}), profile=profile_registry.resolve(dataset))
        assert not result.allowed
        assert result.reason == "quantity_unit_policy_backend_unsupported"


def _schema(kind, scope_id, *, fields=(), relations=(), classes=(), categories=(), datatype="float"):
    entries = [SchemaEntry(key, ("filter", "order", "project"), value_types=(datatype,), scope_kinds=(kind,)) for key in fields]
    entries += [SchemaEntry(key, ("hop",), scope_kinds=(kind,), directions=("forward",)) for key in relations]
    entries += [SchemaEntry(key, ("class_select",), scope_kinds=(kind,)) for key in classes]
    bindings = [SchemaBinding(entry.public_id, entry.capabilities, "forward" if "hop" in entry.capabilities else "", entry.value_types) for entry in entries]
    surface = SchemaFrontier("taxonomy", "view", "state", tuple(categories), tuple(entry.public_id for entry in entries), (),
                             tuple({"category_id": key, "label": key} for key in categories), tuple(entries),
                             bindings=tuple(bindings), scope_kind=kind, scope_id=scope_id)
    return {f"{kind}:{scope_id}": schema_frontier_observation(surface)["schema_frontier"]}


def test_authorizer_is_pure_and_rejects_hidden_nodefeature_field():
    frontier = EvidenceFrontier(
        sets={"S0": OBS},
        fields={"set:S0": {"visible.field": OBS}},
        schema_frontiers=_schema("entity_set", "S0", fields=("visible.field",)),
        surfaces_by_set={
            "S0": {
                "relations": (),
                "category_ids": (),
                "feature_keys": ("visible.field",),
            }
        },
    )

    accepted = authorize(
        {"name": "NodeFeature", "args": {"from_set": "S0", "attr": "visible.field"}},
        frontier,
        profile=profile_registry.resolve("CWQ"),
    )
    rejected = authorize(
        {"name": "NodeFeature", "args": {"from_set": "S0", "attr": "hidden.field"}},
        frontier,
        profile=profile_registry.resolve("CWQ"),
    )

    assert accepted.allowed is True
    assert rejected.allowed is False
    assert rejected.reason == "field_not_visible"


def test_authorizer_binds_relation_to_its_source_handle():
    frontier = EvidenceFrontier(
        sets={"S0": OBS, "S1": OBS},
        surfaces_by_set={
            "S0": {"relations": ("rel:a",)},
            "S1": {"relations": ("rel:b",)},
        },
    )
    action = {
        "name": "MatchFact",
        "args": {
            "from_set": "S0",
            "scope": "qualifier",
            "qualifier_key": "rel:b",
        },
    }

    result = authorize(action, frontier, profile=profile_registry.resolve("KQAPro"))

    assert result.allowed is False
    assert result.reason == "typed_relation_not_visible"


def test_authorizer_rejects_profile_action_capability_mismatch():
    result = authorize(
        {"name": "MatchFact", "args": {"from_set": "S0", "key": "rel:a"}},
        EvidenceFrontier(sets={"S0": OBS}),
        profile=profile_registry.resolve("CWQ"),
    )

    assert result.allowed is False
    assert result.reason == "action_not_available:MatchFact"


def test_kqapro_quantity_value_is_grounded_by_question_surface():
    frontier = EvidenceFrontier(
        question=(
            "Among metropolitan areas greater than 1,500 square kilometres, "
            "which has the smallest area?"
        ),
        sets={"S0": OBS},
        surfaces_by_set={"S0": {"relations": ("attr:area",)}},
        schema_frontiers=_schema("entity_set", "S0", fields=("attr:area",), datatype="quantity"),
    )
    action = {
        "name": "MatchFact",
        "args": {
            "from_set": "S0",
            "scope": "attribute",
            "key": "attr:area",
            "value": "1500 square kilometre",
            "value_type": "quantity",
            "op": ">",
            "output": "head",
        },
    }

    result = authorize(
        action,
        frontier,
        profile=profile_registry.resolve("KQAPro"),
    )

    assert result.allowed is True
    value_requirement = next(
        row for row in result.requirements if row["id"] == "args.value"
    )
    assert value_requirement["source"]["equivalence"] == "typed_quantity"


def test_kqapro_numeric_value_matches_question_thousands_separator():
    frontier = EvidenceFrontier(
        question="Which place reached a population of 203,373?",
        sets={"S0": OBS},
        surfaces_by_set={"S0": {"relations": ("attr:population",)}},
        schema_frontiers=_schema("entity_set", "S0", fields=("attr:population",)),
    )
    action = {
        "name": "MatchFact",
        "args": {
            "from_set": "S0",
            "scope": "attribute",
            "key": "attr:population",
            "value": "203373",
            "op": "=",
            "output": "fact",
        },
    }

    assert authorize(
        action,
        frontier,
        profile=profile_registry.resolve("KQAPro"),
    ).allowed is True


def test_kqapro_instance_class_requires_schema_disclosure_despite_question_inflection():
    frontier = EvidenceFrontier(
        question="How many civil wars ended before 1950?",
        sets={"S0": OBS},
        fields={"set:S0": {"pred:instance_of": OBS}},
        surfaces_by_set={"S0": {"feature_keys": ("pred:instance_of",)}},
        schema_frontiers=_schema("entity_set", "S0", fields=("pred:instance_of",), datatype="entity_reference"),
    )

    result = authorize(
        {
            "name": "Filter",
            "args": {
                "from_set": "S0",
                "attr": "pred:instance_of",
                "op": "==",
                "value": "civil war",
            },
        },
        frontier,
        profile=profile_registry.resolve("KQAPro"),
    )

    assert result.allowed is False
    assert result.reason == "setop_class_not_visible"
    value_requirement = next(
        row for row in result.requirements if row["id"] == "args.value"
    )
    assert value_requirement["source"] is None


def test_authorizer_binds_node_relation_and_feature_to_visible_entity():
    frontier = EvidenceFrontier(
        entities={"m.a": OBS},
        fields={"entity:m.a": {"field:visible": OBS}},
        schema_frontiers=_schema("entity", "m.a", fields=("field:visible",), relations=("rel:visible",), categories=("cat_01",)),
        surfaces_by_node={
            "m.a": {
                "relations": ("rel:visible",),
                "category_ids": ("cat_01",),
                "feature_keys": ("field:visible",),
            }
        },
    )

    hop = authorize(
        {
            "name": "ForwardHop",
            "args": {"src": ["m.a"], "rel": "rel:visible", "k": 1},
        },
        frontier,
        profile=profile_registry.resolve("CWQ"),
    )
    hidden = authorize(
        {
            "name": "NodeFeature",
            "args": {"ids": ["m.a"], "attr": "field:hidden"},
        },
        frontier,
        profile=profile_registry.resolve("CWQ"),
    )
    expand = authorize(
        {
            "name": "Expand",
            "args": {"node_ids": ["m.a"], "category_ids": ["cat_01"]},
        },
        frontier,
        profile=profile_registry.resolve("CWQ"),
    )

    assert hop.allowed is True
    assert hidden.allowed is False
    assert hidden.reason == "field_not_visible"
    assert expand.allowed is True


def test_authorizer_checks_class_and_bucket_references():
    frontier = EvidenceFrontier(
        sets={"S0": OBS},
        classes={"people.person": OBS},
        schema_frontiers=_schema("catalog", "classes", classes=("people.person",)),
        buckets_by_set={"S0": {"tb_01": OBS}},
    )

    assert authorize(
        {"name": "ClassSet", "args": {"type": "people.person"}},
        frontier,
        profile=profile_registry.resolve("GrailQA"),
    ).allowed
    assert authorize(
        {
            "name": "SelectSetBuckets",
            "args": {"set": "S0", "bucket_ids": ["tb_01"]},
        },
        frontier,
        profile=profile_registry.resolve("CWQ"),
    ).allowed
    rejected = authorize(
        {
            "name": "SelectSetBuckets",
            "args": {"set": "S0", "bucket_ids": ["tb_02"]},
        },
        frontier,
        profile=profile_registry.resolve("CWQ"),
    )
    assert not rejected.allowed
    assert rejected.reason == "bucket_not_visible"


def test_expandseq_category_cannot_borrow_visibility_from_another_set():
    frontier = EvidenceFrontier(
        sets={"S0": OBS, "S1": OBS},
        surfaces_by_set={
            "S0": {"category_ids": ("cat_01",)},
            "S1": {"category_ids": ("cat_02",)},
        },
    )
    result = authorize(
        {
            "name": "ExpandSeq",
            "args": {
                "steps": [
                    {"from_set": "S0", "category_ids": ["cat_02"]}
                ]
            },
        },
        frontier,
        profile=profile_registry.resolve("CWQ"),
    )

    assert not result.allowed
    assert result.reason == "expand_category_not_visible:cat_02"
