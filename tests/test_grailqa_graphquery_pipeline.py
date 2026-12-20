from tot.planner.grailqa_graphquery_pipeline import compile_graph_query


def _compile(nodes, edges, *, function="none", sexpr="", sparql=""):
    bundle, _ = compile_graph_query(
        raw={
            "qid": "synthetic",
            "function": function,
            "s_expression": sexpr,
            "sparql_query": sparql,
            "graph_query": {"nodes": nodes, "edges": edges},
        },
        question="synthetic question",
        qid="synthetic",
    )
    return bundle["linear"]


def _class(nid, type_id, *, question_node=0):
    return {
        "nid": nid,
        "node_type": "class",
        "id": type_id,
        "class": type_id,
        "question_node": question_node,
        "function": "none",
    }


def _literal(nid, value, datatype, *, function="none"):
    return {
        "nid": nid,
        "node_type": "literal",
        "id": value,
        "class": datatype,
        "question_node": 0,
        "function": function,
    }


def _entity(nid, mid, type_id):
    return {
        "nid": nid,
        "node_type": "entity",
        "id": mid,
        "class": type_id,
        "question_node": 0,
        "function": "none",
    }


def test_literal_comparator_is_preserved_in_filter_step():
    steps = _compile(
        [_class(0, "physics.particle", question_node=1), _literal(1, "-1.0^^xsd:float", "type.float", function=">")],
        [{"start": 0, "end": 1, "relation": "physics.particle.electric_charge"}],
    )

    filter_step = next(step for step in steps if step["kind"] == "filter")
    assert filter_step["filter"]["op"] == ">"
    assert filter_step["filter"]["value"] == -1.0


def test_primitive_answer_root_is_generated_by_hop_without_classset_or_name_projection():
    steps = _compile(
        [
            _class(0, "type.int", question_node=1),
            _entity(1, "m.player", "cricket.cricket_player"),
        ],
        [{"start": 1, "end": 0, "relation": "cricket.cricket_player.odi_stumps"}],
    )

    assert [step["kind"] for step in steps] == ["retrieve", "hop"]
    assert steps[-1]["produces_type"] == "type.int"


def test_all_range_comparators_are_preserved():
    for comparator in (">", ">=", "<", "<="):
        steps = _compile(
            [_class(0, "measurement_unit.unit", question_node=1), _literal(1, "10^^xsd:int", "type.int", function=comparator)],
            [{"start": 0, "end": 1, "relation": "measurement_unit.unit.value"}],
        )
        filter_step = next(step for step in steps if step["kind"] == "filter")
        assert filter_step["filter"]["op"] == comparator


def test_argextreme_topk_is_tie_preserving():
    steps = _compile(
        [_class(0, "wine.wine", question_node=1), _literal(1, "0^^xsd:float", "type.float", function="argmax")],
        [{"start": 0, "end": 1, "relation": "wine.wine.percent_new_oak"}],
        function="argmax",
        sexpr="(ARGMAX wine.wine wine.wine.percent_new_oak)",
    )

    topk = next(step for step in steps if step["kind"] == "topk")
    assert topk["topk"] == {"from_set": topk["requires"][0], "k": 1, "include_ties": True}


def test_three_edge_argmin_path_compiles_and_returns_to_root():
    steps = _compile(
        [
            _class(0, "aviation.aircraft_designer", question_node=1),
            _class(1, "aviation.aircraft_model"),
            _class(2, "measurement_unit.monetary_range"),
            _literal(3, "0^^xsd:float", "type.float", function="argmin"),
        ],
        [
            {"start": 1, "end": 0, "relation": "aviation.aircraft_model.designed_by"},
            {"start": 1, "end": 2, "relation": "aviation.aircraft_model.unit_cost"},
            {"start": 2, "end": 3, "relation": "measurement_unit.monetary_range.min_value"},
        ],
        function="argmin",
        sexpr="(ARGMIN aviation.aircraft_designer aviation.aircraft_model.designed_by aviation.aircraft_model.unit_cost measurement_unit.monetary_range.min_value)",
    )

    sort_step = next(step for step in steps if step["kind"] == "sort")
    topk_step = next(step for step in steps if step["kind"] == "topk")
    assert sort_step["sort"]["attr"] == "measurement_unit.monetary_range.min_value"
    assert topk_step["topk"]["include_ties"] is True
    assert sum(step["kind"] == "hop" for step in steps) >= 4
    assert steps[-2]["kind"] == "intersect"
    assert steps[-1]["kind"] == "node_feature_scan"


def test_entity_inequalities_are_applied_to_root_and_internal_binding():
    steps = _compile(
        [
            _class(0, "music.genre", question_node=1),
            _class(1, "music.genre"),
            _entity(2, "m.anchor", "music.genre"),
        ],
        [
            {"start": 0, "end": 1, "relation": "music.genre.subgenre"},
            {"start": 1, "end": 2, "relation": "music.genre.parent_genre"},
        ],
        sparql="FILTER (?x0 != ?x1 && ?x0 != ?x2 && ?x1 != ?x2)",
    )

    retrieve_steps = [step for step in steps if step["kind"] == "retrieve"]
    diff_steps = [step for step in steps if step["kind"] == "diff"]
    assert len(retrieve_steps) == 1
    assert len(diff_steps) == 2
    assert sum(
        step["requires"][1] == retrieve_steps[0]["produces"]
        for step in diff_steps
    ) == 2
    assert steps[-1]["node_feature_scan"]["from_set"] == diff_steps[-1]["produces"]


def test_identical_class_roots_are_commoned_without_merging_downstream_paths():
    steps = _compile(
        [
            _class(0, "music.genre", question_node=1),
            _class(1, "music.genre"),
            _entity(2, "m.anchor", "music.artist"),
        ],
        [
            {"start": 0, "end": 1, "relation": "music.genre.subgenre"},
            {"start": 1, "end": 2, "relation": "music.genre.artists"},
        ],
    )

    class_steps = [step for step in steps if step["kind"] == "classset"]
    hop_steps = [step for step in steps if step["kind"] == "hop"]
    assert len(class_steps) == 1
    assert class_steps[0]["classset"]["type"] == "music.genre"
    assert len(hop_steps) >= 2
    assert len({step["produces"] for step in hop_steps}) == len(hop_steps)


def test_answer_entity_diff_requires_explicit_official_inequality():
    steps = _compile(
        [_class(0, "music.genre", question_node=1), _entity(1, "m.anchor", "music.genre")],
        [{"start": 0, "end": 1, "relation": "music.genre.parent_genre"}],
    )

    assert not any(step["kind"] == "diff" for step in steps)


def test_answer_type_survives_constraints_diff_sort_and_topk():
    steps = _compile(
        [
            _class(0, "computer.computer_emulator", question_node=1),
            _literal(1, "0^^xsd:int", "type.datetime", function="argmax"),
            _entity(2, "m.java", "computer.programming_language"),
        ],
        [
            {
                "start": 0,
                "end": 1,
                "relation": "computer.software.latest_release_date",
            },
            {
                "start": 0,
                "end": 2,
                "relation": "computer.software.languages_used",
            },
        ],
        function="argmax",
        sparql="FILTER (?x0 != ?x2)",
    )

    typed_kinds = {"intersect", "diff", "sort", "topk"}
    typed_steps = [step for step in steps if step["kind"] in typed_kinds]
    assert {step["kind"] for step in typed_steps} == typed_kinds
    assert all(
        step["produces_type"] == "computer.computer_emulator"
        for step in typed_steps
    )


def test_internal_class_entity_inequality_is_applied_before_parent_projection():
    steps = _compile(
        [
            _class(0, "religion.religious_text", question_node=1),
            _class(1, "religion.religion"),
            _entity(2, "m.anglican", "religion.religion"),
            _entity(3, "m.holiday", "time.holiday"),
        ],
        [
            {"start": 0, "end": 1, "relation": "religion.religious_text.religious_text_of"},
            {"start": 2, "end": 0, "relation": "religion.religion.texts"},
            {"start": 3, "end": 1, "relation": "time.holiday.featured_in_religions"},
        ],
        function="count",
        sparql="FILTER (?x0 != ?x1 && ?x0 != ?x2 && ?x1 != ?x2)",
    )

    anglican_set = next(
        step["produces"]
        for step in steps
        if step["kind"] == "retrieve" and step["retrieve"]["anchor_id"] == "m.anglican"
    )
    religion_diff = next(
        step
        for step in steps
        if step["kind"] == "diff"
        and step["requires"][1] == anglican_set
        and step["produces_type"] == "religion.religion"
    )
    projected_texts = next(
        step
        for step in steps
        if step["kind"] == "hop"
        and step["hop"]["rel"] == "religion.religious_text.religious_text_of"
    )
    assert projected_texts["hop"]["bind_from"] == religion_diff["produces"]


def test_class_class_inequality_is_not_approximated_by_global_set_difference():
    steps = _compile(
        [
            _class(0, "meteorology.tropical_cyclone", question_node=1),
            _class(1, "meteorology.tropical_cyclone_season"),
            _class(2, "meteorology.tropical_cyclone"),
            _entity(3, "m.area", "location.location"),
        ],
        [
            {"start": 1, "end": 0, "relation": "meteorology.tropical_cyclone_season.tropical_cyclones"},
            {"start": 2, "end": 1, "relation": "meteorology.tropical_cyclone.tropical_cyclone_season"},
            {"start": 3, "end": 2, "relation": "meteorology.cyclone_affected_area.cyclones"},
        ],
        sparql="FILTER (?x0 != ?x2)",
    )

    assert not any(step["kind"] == "diff" for step in steps)


def test_argmax_reuses_child_binding_when_only_child_side_is_constrained():
    steps = _compile(
        [
            _class(0, "aviation.aircraft_owner", question_node=1),
            _class(1, "aviation.aircraft_ownership_count"),
            _literal(2, "0^^xsd:int", "type.int", function="argmax"),
            _entity(3, "m.b737", "aviation.aircraft_model"),
        ],
        [
            {"start": 0, "end": 1, "relation": "aviation.aircraft_owner.aircraft_fleet_composition"},
            {"start": 1, "end": 2, "relation": "aviation.aircraft_ownership_count.number_owned"},
            {"start": 3, "end": 1, "relation": "aviation.aircraft_model.number_owned_by"},
        ],
        function="argmax",
    )

    order = next(step for step in steps if step["kind"] == "sort")
    owner_to_tuple_hops = [
        step
        for step in steps
        if step["kind"] == "hop"
        and step["hop"]["rel"] == "aviation.aircraft_owner.aircraft_fleet_composition"
        and not step["hop"]["reverse"]
    ]
    constrained_tuple = next(
        step
        for step in steps
        if step["kind"] == "intersect"
        and step["produces_type"] == "aviation.aircraft_ownership_count"
    )
    assert order["sort"]["from_set"] == constrained_tuple["produces"]
    assert owner_to_tuple_hops == []


def test_argmax_rehops_from_root_when_only_root_side_is_constrained():
    steps = _compile(
        [
            _class(0, "book.periodical", question_node=1),
            _class(1, "book.periodical_frequency"),
            _entity(2, "m.savannah", "book.periodical_subject"),
            _literal(3, "0^^xsd:int", "type.int", function="argmax"),
        ],
        [
            {"start": 0, "end": 1, "relation": "book.periodical.frequency_or_issues_per_year"},
            {"start": 2, "end": 0, "relation": "book.periodical_subject.periodicals"},
            {"start": 1, "end": 3, "relation": "book.periodical_frequency.issues_per_year"},
        ],
        function="argmax",
    )

    root_to_frequency = next(
        step
        for step in steps
        if step["kind"] == "hop"
        and step["hop"]["rel"] == "book.periodical.frequency_or_issues_per_year"
        and not step["hop"]["reverse"]
    )
    root_constraint = next(
        step
        for step in steps
        if step["kind"] == "intersect"
        and step["produces"] == root_to_frequency["hop"]["bind_from"]
    )
    order = next(step for step in steps if step["kind"] == "sort")
    assert root_to_frequency["hop"]["bind_from"] == root_constraint["produces"]
    assert order["sort"]["from_set"] == root_to_frequency["produces"]


def test_argmin_does_not_sort_an_independently_truncated_bare_classset():
    steps = _compile(
        [
            _class(0, "law.patent_office", question_node=1),
            _class(1, "law.us_patent"),
            _literal(2, "0^^xsd:int", "type.datetime", function="argmin"),
        ],
        [
            {"start": 0, "end": 1, "relation": "law.patent_office.patents"},
            {"start": 1, "end": 2, "relation": "law.us_patent.issue_date"},
        ],
        function="argmin",
    )

    root_to_patents = [
        step
        for step in steps
        if step["kind"] == "hop"
        and step["hop"]["rel"] == "law.patent_office.patents"
        and not step["hop"]["reverse"]
    ][-1]
    order = next(step for step in steps if step["kind"] == "sort")
    assert order["sort"]["from_set"] == root_to_patents["produces"]


def test_explicit_calendar_precision_and_timezone_survive_lowering():
    for datatype, value in (("gYear", "2004"), ("gYearMonth", "2004-02"),
                            ("date", "2004-02-29"), ("dateTime", "2004-02-29T12:00:00")):
        for zone in ("", "Z", "-08:00"):
            typed = value + zone + "^^http://www.w3.org/2001/XMLSchema#" + datatype
            steps = _compile([_class(0, "test.object", question_node=1),
                              _literal(1, typed, "type.datetime")],
                             [{"start": 0, "end": 1, "relation": "test.calendar"}])
            actual = next(step["filter"] for step in steps if step["kind"] == "filter")
            assert actual["value"] == value + zone
            assert actual["value_type"] == "http://www.w3.org/2001/XMLSchema#" + datatype
