import pytest
import tot.planner.sql2linear_pipeline as sql2linear_pipeline

from tot.planner.plan_actions import PlanExecutionView, plan_action_adapter
from tot.planner.sql2linear_pipeline import (
    BuildCtx,
    _combine_conjunct_aliases,
    _extract_var_lit_filters,
    _ontology_property_target_type,
    compile_query,
    parse_sparql,
)


def _ops(query: str) -> list[str]:
    return [step.op for step in compile_query(sparql=query).L3b_visible_steps]


def _steps(query: str):
    return compile_query(sparql=query).L3b_visible_steps


def test_parser_expands_semicolon_predicate_lists_and_ignores_comments():
    query = """
    PREFIX ns: <http://rdf.freebase.com/ns/>
    SELECT DISTINCT ?x WHERE {
      ?e ns:government.election.winner ns:m.09b6zr ; # winner
         ns:government.election.office ns:m.060d2 ;
         ns:government.election.election_year ?x .
    }
    """

    ast = parse_sparql(query)

    assert ast.triples == [
        ("?e", "government.election.winner", "ns:m.09b6zr"),
        ("?e", "government.election.office", "ns:m.060d2"),
        ("?e", "government.election.election_year", "?x"),
    ]


def test_parser_preserves_adjacent_triples_without_whitespace_after_dot():
    query = (
        "SELECT DISTINCT ?x WHERE { "
        "ns:m.a ns:foo.left ?x .?x ns:foo.tail ns:m.b . "
        "}"
    )

    ast = parse_sparql(query)
    out = compile_query(sparql=query)

    assert ast.triples == [
        ("ns:m.a", "foo.left", "?x"),
        ("?x", "foo.tail", "ns:m.b"),
    ]
    assert out.status == "executable"
    assert out.source_coverage == 1.0
    assert out.validation_issues == []


def test_schema_resource_object_constraint_lowers_to_public_filter():
    query = (
        "SELECT DISTINCT ?x WHERE { "
        "ns:m.a ns:foo.left ?x . "
        "?x ns:kg.object_profile.prominent_type ns:location.country . "
        "}"
    )

    out = compile_query(sparql=query)
    filters = [step for step in out.L3b_visible_steps if step.op == "FILTER"]

    assert len(filters) == 1
    assert filters[0].args == {
        "attr": "kg.object_profile.prominent_type",
        "op": "==",
        "value": "location.country",
        "value_type": "entity_reference",
        "value_source": {"contract_version": "filter_value_source_v1", "kind": "identity_reference", "public_id": "location.country"},
    }
    assert out.status == "executable"
    assert out.source_coverage == 1.0


def test_inverse_equivalent_hop_cse_is_covered_by_source_audit():
    query = (
        "SELECT DISTINCT ?x WHERE { "
        "ns:m.a ns:base.disaster2.attack_process.attacker ?x . "
        "?x ns:base.disaster2.attacker.attack_s ns:m.a . "
        "}"
    )

    out = compile_query(sparql=query)
    hops = [step for step in out.L3b_visible_steps if step.op == "HOP"]
    inverse_record = next(
        record
        for record in out.source_clause_records
        if record["predicate"] == "base.disaster2.attacker.attack_s"
    )

    assert len(hops) == 1
    assert out.status == "executable"
    assert out.source_coverage == 1.0
    assert inverse_record["status"] == "lowered"
    assert inverse_record["equivalent_plan_relation"] == (
        "base.disaster2.attack_process.attacker"
    )


def test_union_constraint_only_tail_is_applied_to_each_branch():
    query = (
        "SELECT DISTINCT ?x WHERE { "
        "{ ns:m.a ns:foo.left ?x . } UNION "
        "{ ns:m.b ns:foo.right ?x . } "
        "?x ns:organization.organization.date_founded \"1947\" . "
        "}"
    )

    out = compile_query(sparql=query)
    filters = [step for step in out.L3b_visible_steps if step.op == "FILTER"]

    assert len(filters) == 2
    assert all(
        step.args == {
            "attr": "organization.organization.date_founded",
            "op": "==",
            "value": "1947",
        }
        for step in filters
    )
    assert out.status == "executable"
    assert out.source_coverage == 1.0
    assert out.validation_issues == []


def test_webqsp_manual_property_list_without_final_dot_preserves_order_and_limit():
    query = """
    #MANUAL SPARQL
    PREFIX ns: <http://rdf.freebase.com/ns/>
    SELECT DISTINCT ?x
    WHERE {
      ?x ns:common.topic.notable_types ns:m.01xljq9 ; # skyscraper
         ns:location.location.containedby ns:m.01f08r ; # Dubai
         ns:architecture.structure.height_meters ?y
    }
    ORDER BY DESC(xsd:float(?y))
    LIMIT 1
    """

    ast = parse_sparql(query)
    out = compile_query(
        sparql=query,
        question="what is the world's tallest building in dubai called?",
    )

    assert ast.triples == [
        ("?x", "common.topic.notable_types", "ns:m.01xljq9"),
        ("?x", "location.location.containedby", "ns:m.01f08r"),
        ("?x", "architecture.structure.height_meters", "?y"),
    ]
    assert ast.order == [("xsd:float(?y)", "DESC")]
    assert ast.limit == 1
    assert out.status == "executable"
    assert out.source_coverage == 1.0
    assert out.validation_issues == []
    assert [step.op for step in out.L3b_visible_steps] == [
        "RETRIEVE",
        "HOP",
        "FILTER",
        "ORDER_BY",
        "TOPK",
        "NODE_FEATURE",
    ]
    assert out.L3b_visible_steps[0].args["mid"] == "m.01f08r"
    assert out.L3b_visible_steps[3].args == {
        "attr": "architecture.structure.height_meters",
        "dir": "DESC",
        "field_cast": "xsd:float",
    }


def test_source_coverage_fails_closed_when_normalizer_drops_a_predicate(monkeypatch):
    query = """
    SELECT ?x WHERE {
      ?x ns:test.first ns:m.anchor ;
         ns:test.second ?y
    }
    """
    normalize = sql2linear_pipeline._normalize_sparql_surface

    def drop_second_predicate(text):
        normalized = normalize(text)
        return normalized.replace("?x ns:test.second ?y .", "")

    monkeypatch.setattr(
        sql2linear_pipeline,
        "_normalize_sparql_surface",
        drop_second_predicate,
    )

    out = compile_query(sparql=query)

    assert out.status == "invalid_plan"
    assert out.source_coverage == 0.5
    assert any(
        issue["kind"] == "source_triple_parse_mismatch"
        and issue["missing_from_ast"] == {"test.second": 1}
        for issue in out.validation_issues
    )


def test_fixed_subject_type_like_relation_remains_forward_anchor():
    query = """
    PREFIX ns: <http://rdf.freebase.com/ns/>
    SELECT DISTINCT ?x WHERE {
      ns:m.09889g ns:music.artist.genre ?x .
    }
    """

    out = compile_query(
        sparql=query,
        question="What style of music does Michael Jackson perform?",
    )
    hops = [step for step in out.L3b_visible_struct_steps if step.get("op") == "HOP"]

    assert hops
    assert hops[0]["args"]["pred"] == "music.artist.genre"
    assert hops[0]["args"]["direction"] == "fwd"


def test_type_named_property_range_does_not_hide_fixed_entity_anchor(monkeypatch):
    monkeypatch.setattr(
        sql2linear_pipeline,
        "_load_property_range_map",
        lambda: {
            "engineering.mains_power.compatible_plugs": "engineering.power_plug_type",
        },
    )
    monkeypatch.setattr(
        sql2linear_pipeline,
        "_type_ancestors",
        lambda type_id: {type_id},
    )
    query = """
    PREFIX ns: <http://rdf.freebase.com/ns/>
    SELECT DISTINCT ?x WHERE {
      ns:m.country ns:test.partner ?x .
      ?x ns:engineering.location_with_mains_power.mains_power_standards ?power .
      ?power ns:engineering.mains_power.compatible_plugs ns:m.plug .
    }
    """

    out = compile_query(sparql=query)
    retrieves = [
        step.args.get("mid")
        for step in out.L3b_visible_steps
        if step.op == "RETRIEVE"
    ]
    compatible_hops = [
        step
        for step in out.L3b_visible_steps
        if step.op == "HOP"
        and step.args.get("pred") == "engineering.mains_power.compatible_plugs"
    ]

    assert out.status == "executable"
    assert "m.plug" in retrieves
    assert any(step.args.get("direction") == "rev" for step in compatible_hops)


def test_var_aware_intersect_projects_alias_before_combine():
    ctx = BuildCtx(counter={"i": 3}, steps=[])
    ctx.bind_alias("S1", "?membership")
    ctx.bind_alias("S2", "?person")

    out = _combine_conjunct_aliases(
        ctx,
        ["S1", "S2"],
        var_edges=[("?membership", "test.membership.member", "?person")],
        target_var="?person",
    )

    assert out == "S4"
    assert [step.op for step in ctx.steps] == ["HOP", "INTERSECT"]
    assert ctx.steps[0].args == {"pred": "test.membership.member", "direction": "fwd"}
    assert ctx.steps[1].args["sets"] == ["S3", "S2"]
    assert ctx.var_for_alias(out) == "?person"


def test_cvt_branch_is_projected_to_answer_var_before_intersect():
    query = """
    SELECT DISTINCT ?person WHERE {
      ns:m.band ns:music.musical_group.member ?membership .
      ?membership ns:music.group_membership.member ?person .
      ns:m.cause ns:people.cause_of_death.people ?person .
    }
    """

    steps = _steps(query)
    membership_hop = next(
        step for step in steps
        if step.op == "HOP"
        and step.args.get("pred") == "music.musical_group.member"
    )
    projection_hop = next(
        step for step in steps
        if step.op == "HOP"
        and step.args.get("pred") == "music.group_membership.member"
    )
    intersect = next(step for step in steps if step.op == "INTERSECT")

    assert membership_hop.produces not in intersect.args["sets"]
    assert projection_hop.produces in intersect.args["sets"]


def test_cvt_range_is_projected_by_ontology_before_direct_intersect():
    query = """
    SELECT DISTINCT ?x WHERE {
      ns:m.01wv9xn ns:music.musical_group.member ?x .
      ns:m.0qcr0 ns:people.cause_of_death.people ?x .
    }
    """

    steps = _steps(query)
    projection_hops = [
        step for step in steps
        if step.op == "HOP"
        and step.args.get("pred") == "music.group_membership.member"
    ]
    intersect = next(step for step in steps if step.op == "INTERSECT")

    assert len(projection_hops) == 1
    assert projection_hops[0].produces in intersect.args["sets"]
    assert not any(
        step.args.get("pred") == "music.musical_group.member"
        and step.produces in intersect.args["sets"]
        for step in steps
        if step.op == "HOP"
    )


def test_entity_branch_is_not_projected_through_semantic_relation_before_intersect():
    query = """
    PREFIX ns: <http://rdf.freebase.com/ns/>
    SELECT DISTINCT ?x WHERE {
      ?x ns:sports.sports_team.sport ns:m.018jz .
      ?x ns:sports.defunct_sports_team.later_known_as ns:m.04mjl .
    }
    """

    steps = _steps(query)
    later_known_as_hops = [
        step
        for step in steps
        if step.op == "HOP"
        and step.args.get("pred")
        == "sports.defunct_sports_team.later_known_as"
    ]
    intersect = next(step for step in steps if step.op == "INTERSECT")

    assert len(later_known_as_hops) == 1
    assert later_known_as_hops[0].args.get("direction") == "rev"
    assert later_known_as_hops[0].produces in intersect.args["sets"]


def test_roles_range_does_not_populate_regular_property_type_chain():
    pred = "organization.organization.headquarters"

    assert _ontology_property_target_type(pred) == "location.mailing_address"
    steps = [
        sql2linear_pipeline.Step("RETRIEVE", {"mid": "m.anchor"}, "S0", []),
        sql2linear_pipeline.Step("HOP", {"pred": pred}, "S1", ["S0"]),
    ]
    sql2linear_pipeline._normalize_visible_steps(steps, sql2linear_pipeline.GraphCatalog())
    assert steps[1].produces_type is None
    assert steps[1].type_chain == []


def test_regular_hop_preserves_explicit_query_type_chain():
    catalog = sql2linear_pipeline.GraphCatalog()
    steps = [
        sql2linear_pipeline.Step("RETRIEVE", {"mid": "m.anchor"}, "S0", []),
        sql2linear_pipeline.Step(
            "FILTER", {"attr": catalog.type_predicate, "op": "==", "value": "ns:m.query_type"},
            "S1", ["S0"],
        ),
        sql2linear_pipeline.Step(
            "HOP", {"pred": "organization.organization.headquarters"}, "S2", ["S1"],
        ),
    ]
    sql2linear_pipeline._normalize_visible_steps(steps, catalog)

    assert steps[1].type_chain == ["m.query_type"]
    assert steps[2].type_chain == ["m.query_type"]
    assert steps[2].produces_type == "m.query_type"


def test_regular_hop_type_chain_does_not_use_ontology_range_fallback():
    query = """
    SELECT DISTINCT ?x WHERE {
      ns:m.03d0l76 ns:sports.school_sports_team.school ?school .
      ?school ns:organization.organization.headquarters ?addr .
      ?addr ns:location.mailing_address.state_province_region ?x .
    }
    """

    steps = _steps(query)
    by_pred = {
        step.args.get("pred"): step
        for step in steps
        if step.op == "HOP"
    }

    assert by_pred["organization.organization.headquarters"].args["type_chain"] == []
    assert by_pred["location.mailing_address.state_province_region"].args["type_chain"] == []


def test_target_aware_neq_const_generates_diff_for_non_x_target():
    query = """
    SELECT DISTINCT ?school WHERE {
      ns:m.02mjmr ns:people.person.education ?edu .
      ?edu ns:education.education.institution ?school .
      FILTER (?school != ns:m.01w5m)
    }
    """

    steps = compile_query(
        sparql=query,
        question="Where did this person live on 2015-08-10?",
    ).L3b_visible_steps
    diff_steps = [step for step in steps if step.op == "DIFF"]

    assert len(diff_steps) == 1
    assert diff_steps[0].args["sets"] == ["S2", "S3"]


def test_legacy_x_neq_const_behavior_is_preserved():
    query = """
    SELECT DISTINCT ?x WHERE {
      ns:m.02mjmr ns:people.person.education ?edu .
      ?edu ns:education.education.institution ?x .
      FILTER (?x != ns:m.01w5m)
    }
    """

    assert _ops(query) == ["RETRIEVE", "HOP", "HOP", "RETRIEVE", "DIFF", "NODE_FEATURE"]


def test_projected_var_neq_var_preserves_joint_binding():
    query = """
    SELECT DISTINCT ?school WHERE {
      ns:m.02mjmr ns:people.person.education ?edu .
      ?edu ns:education.education.institution ?school .
      FILTER (?school != ?edu)
    }
    """

    steps = _steps(query)
    compare = next(step for step in steps if step.op == "COMPARE")
    assert not any(step.op == "DIFF" for step in steps)
    assert compare.args == {"from_set": "S2", "mode": "same_path", "op": "!=",
                            "left_path": ["S2"], "right_path": ["S2", "S1"]}


def test_transport_terminus_predicate_is_not_parsed_as_minus_clause():
    query = """
    SELECT DISTINCT ?x WHERE {
      ?c ns:film.film_location.featured_in_films ns:m.02q6jqm .
      ?c ns:travel.travel_destination.how_to_get_here ?y .
      ?y ns:travel.transportation.transport_terminus ?x .
      ?y ns:travel.transportation.mode_of_transportation ns:m.07jdr .
      ?x ns:location.location.containedby ?c .
    }
    """

    steps = _steps(query)

    assert any(step.op == "INTERSECT" for step in steps)
    assert any(
        step.op == "HOP" and step.args.get("pred") == "travel.transportation.transport_terminus"
        for step in steps
    )


def test_schema_like_object_constant_can_seed_anchor():
    query = """
    SELECT DISTINCT ?x WHERE {
      FILTER (?x != ?c)
      ?c ns:religion.religion.types_of_places_of_worship ns:m.0pc5qwj .
      ?c ns:religion.religion.beliefs ?x .
    }
    """

    steps = _steps(query)

    assert steps[0].op == "RETRIEVE"
    assert steps[0].args["mid"] == "m.0pc5qwj"
    assert [step.op for step in steps][-2:] == ["COMPARE", "NODE_FEATURE"]
    assert steps[-2].args["mode"] == "same_path"
    assert len(steps[-2].args["right_path"]) > 1


def test_cross_hop_order_applies_topk_before_projecting_back():
    query = """
    SELECT DISTINCT ?x WHERE {
      ns:m.0f8l9c ns:government.governmental_jurisdiction.governing_officials ?y .
      ?y ns:government.government_position_held.office_holder ?x .
      ?x ns:government.politician.party ?c .
      ?c ns:government.political_party_tenure.from ?num .
    }
    ORDER BY ?num LIMIT 1
    """

    steps = _steps(query)
    topk_idx = next(i for i, step in enumerate(steps) if step.op == "TOPK")
    return_hop_idx = next(
        i
        for i, step in enumerate(steps)
        if i > topk_idx
        and step.op == "HOP"
        and step.args.get("pred") == "government.politician.party"
        and step.args.get("direction") == "rev"
    )

    assert topk_idx < return_hop_idx
    party_hops = [
        step
        for step in steps
        if step.op == "HOP"
        and step.args.get("pred") == "government.politician.party"
    ]
    assert [step.args.get("direction") for step in party_hops] == ["fwd", "rev"]


def test_time_window_supports_start_date_end_date_overlap_filters():
    query = """
    SELECT DISTINCT ?x WHERE {
      ns:m.016yzz ns:people.person.places_lived ?y .
      ?y ns:people.place_lived.location ?x .
      FILTER(NOT EXISTS {?y ns:people.place_lived.end_date ?sk0} ||
        EXISTS {?y ns:people.place_lived.end_date ?sk1 .
          FILTER(xsd:datetime(?sk1) >= "2015-08-10"^^xsd:dateTime) })
      FILTER(NOT EXISTS {?y ns:people.place_lived.start_date ?sk2} ||
        EXISTS {?y ns:people.place_lived.start_date ?sk3 .
          FILTER(xsd:datetime(?sk3) <= "2015-08-10"^^xsd:dateTime) })
      ?x ns:location.location.time_zones ns:m.027wjl3 .
    }
    """

    steps = compile_query(
        sparql=query,
        question="Where did this person live on 2015-08-10?",
    ).L3b_visible_steps
    overlap_steps = [
        step for step in steps
        if step.op == "FILTER" and step.args.get("attr") == "overlap"
    ]

    assert len(overlap_steps) == 1
    assert overlap_steps[0].args["value"] == (
        "people.place_lived.start_date",
        "people.place_lived.end_date",
        "2015-08-10",
        "2015-08-10",
    )


def test_present_residence_window_uses_public_dataset_snapshot():
    query = """
    SELECT DISTINCT ?x WHERE {
      ns:m.016yzz ns:people.person.places_lived ?y .
      ?y ns:people.place_lived.location ?x .
      FILTER(NOT EXISTS {?y ns:people.place_lived.end_date ?sk0} ||
        EXISTS {?y ns:people.place_lived.end_date ?sk1 .
          FILTER(xsd:datetime(?sk1) >= "2015-08-10"^^xsd:dateTime) })
      FILTER(NOT EXISTS {?y ns:people.place_lived.start_date ?sk2} ||
        EXISTS {?y ns:people.place_lived.start_date ?sk3 .
          FILTER(xsd:datetime(?sk3) <= "2015-08-10"^^xsd:dateTime) })
    }
    """

    output = compile_query(sparql=query, question="Where does Joey King live?")
    overlap = next(
        step
        for step in output.L3b_visible_steps
        if step.op == "FILTER" and step.args.get("attr") == "overlap"
    )

    assert output.status == "executable"
    assert overlap.args["value"] == (
        "people.place_lived.start_date",
        "people.place_lived.end_date",
        "as_of_dataset",
        "as_of_dataset",
    )


def test_historical_time_window_without_question_source_is_not_lowered():
    query = """
    SELECT DISTINCT ?x WHERE {
      ns:m.05cb70 ns:sports.pro_athlete.teams ?y .
      ?y ns:sports.sports_team_roster.team ?x .
      FILTER(NOT EXISTS {?y ns:sports.sports_team_roster.from ?sk0} ||
        EXISTS {?y ns:sports.sports_team_roster.from ?sk1 .
          FILTER(xsd:datetime(?sk1) <= "2011-12-31"^^xsd:dateTime) })
      FILTER(NOT EXISTS {?y ns:sports.sports_team_roster.to ?sk2} ||
        EXISTS {?y ns:sports.sports_team_roster.to ?sk3 .
          FILTER(xsd:datetime(?sk3) >= "2011-01-01"^^xsd:dateTime) })
    }
    """

    output = compile_query(
        sparql=query,
        question="What sports team includes Reggie Bush on its roster?",
    )
    assert output.status == "unsupported"
    assert not any(step.args.get("attr") == "overlap" for step in output.L3b_visible_steps)


def test_cvt_time_window_with_explicit_question_year_is_pushed_before_answer_hop():
    query = """
    SELECT DISTINCT ?x WHERE {
      ns:m.05cb70 ns:sports.pro_athlete.teams ?y .
      ?y ns:sports.sports_team_roster.team ?x .
      FILTER(NOT EXISTS {?y ns:sports.sports_team_roster.from ?sk0} ||
        EXISTS {?y ns:sports.sports_team_roster.from ?sk1 .
          FILTER(xsd:datetime(?sk1) <= "2011-12-31"^^xsd:dateTime) })
      FILTER(NOT EXISTS {?y ns:sports.sports_team_roster.to ?sk2} ||
        EXISTS {?y ns:sports.sports_team_roster.to ?sk3 .
          FILTER(xsd:datetime(?sk3) >= "2011-01-01"^^xsd:dateTime) })
    }
    """

    steps = compile_query(
        sparql=query,
        question="What sports team includes Reggie Bush on its roster in 2011?",
    ).L3b_visible_steps
    ops = [step.op for step in steps[:4]]

    assert ops == ["RETRIEVE", "HOP", "FILTER", "HOP"]
    assert steps[2].args["value"][2:] == ("2011-01-01", "2011-12-31")


def test_type_constraint_uses_public_owner_filter():
    query = """
    SELECT DISTINCT ?x WHERE {
      ns:m.06mkj ns:location.location.adjoin_s ?y .
      ?y ns:location.adjoining_relationship.adjoins ?x .
      ?x ns:common.topic.notable_types ns:m.01mp .
    }
    """

    steps = compile_query(sparql=query).L3b_visible_steps
    type_filters = [
        step for step in steps
        if step.op == "FILTER" and step.args.get("attr") == "common.topic.notable_types"
    ]

    assert len(type_filters) == 1
    assert type_filters[0].helpers == []
    assert type_filters[0].bound_var == "?x"
    assert not any(
        step.op == "HOP" and step.args.get("pred") == "common.topic.notable_types"
        for step in steps
    )


def test_target_type_constraint_precedes_order_and_topk():
    query = """
    SELECT DISTINCT ?x WHERE {
      ns:m.06mkj ns:location.location.adjoin_s ?y .
      ?y ns:location.adjoining_relationship.adjoins ?x .
      ?x ns:common.topic.notable_types ns:m.01mp .
      ?x ns:location.country.calling_code ?num .
    }
    ORDER BY DESC(xsd:integer(?num)) LIMIT 1
    """

    steps = compile_query(sparql=query).L3b_visible_steps
    type_idx = next(
        idx
        for idx, step in enumerate(steps)
        if step.op == "FILTER" and step.args.get("attr") == "common.topic.notable_types"
    )
    order_idx = next(idx for idx, step in enumerate(steps) if step.op == "ORDER_BY")
    topk_idx = next(idx for idx, step in enumerate(steps) if step.op == "TOPK")

    assert type_idx < order_idx < topk_idx


def test_adjoining_relationship_does_not_invent_source_exclusion():
    query = """
    SELECT DISTINCT ?x WHERE {
      ns:m.06mkj ns:location.location.adjoin_s ?y .
      ?y ns:location.adjoining_relationship.adjoins ?x .
    }
    """

    steps = compile_query(sparql=query).L3b_visible_steps
    adjoining_hop = next(
        step for step in steps
        if step.op == "HOP" and step.args.get("pred") == "location.adjoining_relationship.adjoins"
    )
    assert not any(step.op in {"DIFF", "COMPARE"} for step in steps)
    assert steps[-1].requires == [adjoining_hop.produces]


def test_type_filter_preserves_id_and_keeps_label_as_metadata():
    query = """
    SELECT DISTINCT ?x WHERE {
      ns:m.06mkj ns:location.location.adjoin_s ?x .
      ?x ns:common.topic.notable_types ns:m.01mp .
    }
    """

    out = compile_query(
        sparql=query,
        question="What country borders Russia?",
        label_resolver=lambda mid: {"m.01mp": "Country"}.get(mid),
    )
    type_step = next(
        step for step in out.stage_linear_steps
        if step["kind"] == "filter"
        and step["filter"].get("attr") == "common.topic.notable_types"
    )

    assert type_step["filter"]["value"] == "m.01mp"
    assert type_step["filter"]["value_source"]["kind"] == "identity_reference"
    assert type_step["filter"]["value_label"] == "Country"
    assert type_step["filter"]["resolved_value"] == "ns:m.01mp"
    assert '"m.01mp"' in out.plan_text


def test_government_title_filter_preserves_original_resource_identity():
    query = """
    SELECT DISTINCT ?x WHERE {
      ns:m.0abc ns:government.politician.government_positions_held ?y .
      ?y ns:government.government_position_held.basic_title ns:m.0fkvn .
      ?y ns:government.government_position_held.jurisdiction_of_office ?x .
    }
    """

    out = compile_query(
        sparql=query,
        question="What state did the governor serve?",
        label_resolver=lambda mid: {"m.0fkvn": "Governor"}.get(mid),
    )
    filters = [
        step for step in out.stage_linear_steps
        if step["kind"] == "filter"
    ]

    assert filters[0]["filter"]["attr"] == "government.government_position_held.basic_title"
    assert filters[0]["filter"]["value"] == "m.0fkvn"
    assert filters[0]["filter"]["value_label"] == "Governor"
    assert filters[0]["filter"]["resolved_value"] == "ns:m.0fkvn"
    assert not any(
        step["kind"] == "filter" and step["filter"].get("attr") == "id"
        for step in out.stage_linear_steps
    )


def test_diff_pushes_left_across_helperless_filter_only():
    query = """
    SELECT DISTINCT ?school WHERE {
      ns:m.02mjmr ns:people.person.education ?edu .
      ?edu ns:education.education.institution ?school .
      ?school ns:type.object.name "Harvard University"@en .
      FILTER (?school != ns:m.01w5m)
    }
    """

    steps = _steps(query)

    assert [step.op for step in steps] == [
        "RETRIEVE",
        "HOP",
        "HOP",
        "RETRIEVE",
        "DIFF",
        "FILTER",
        "NODE_FEATURE",
    ]
    assert steps[4].args["sets"] == ["S2", "S4"]
    assert steps[5].requires == ["S3"]


def test_diff_does_not_cross_public_owner_filter():
    query = """
    SELECT DISTINCT ?x WHERE {
      ns:m.06mkj ns:location.location.adjoin_s ?y .
      ?y ns:location.adjoining_relationship.adjoins ?x .
      ?x ns:common.topic.notable_types ns:m.01mp .
      ?x ns:location.country.administrative_divisions ns:m.017927 .
      FILTER (?x != ns:m.06mkj)
    }
    """

    steps = _steps(query)
    base_alias = next(
        step.produces
        for step in steps
        if step.op == "RETRIEVE" and step.args.get("mid") == "m.06mkj"
    )
    compact_filters = [
        step for step in steps
        if step.op == "FILTER"
        and step.args.get("attr") == "common.topic.notable_types"
    ]

    assert len(compact_filters) == 1
    assert compact_filters[0].helpers == []
    assert compact_filters[0].bound_var == "?x"
    assert steps[-2].op == "DIFF"
    assert steps[-2].args["sets"] == [steps[-3].produces, base_alias]


def test_diff_does_not_cross_order_or_topk():
    query = """
    SELECT DISTINCT ?x WHERE {
      ns:m.02mjmr ns:people.person.education ?edu .
      ?edu ns:education.education.institution ?x .
      ?x ns:type.object.name ?name .
      FILTER (?x != ns:m.01w5m)
    }
    ORDER BY ASC(?name)
    LIMIT 1
    """

    assert _ops(query) == [
        "RETRIEVE",
        "HOP",
        "HOP",
        "ORDER_BY",
        "TOPK",
        "RETRIEVE",
        "DIFF",
        "NODE_FEATURE",
    ]


def test_dynamic_reference_interval_lowers_to_overlap_filter():
    query = """
    SELECT DISTINCT ?x WHERE {
      ns:m.081pw ns:time.event.start_date ?start ;
                   ns:time.event.end_date ?end .
      ?x ns:government.politician.government_positions_held ?y .
      ?y ns:government.government_position_held.office_position_or_title ns:m.060d2 ;
         ns:government.government_position_held.from ?from ;
         ns:government.government_position_held.to ?to .
      FILTER (?from < ?end)
      FILTER (?to > ?start)
    }
    """

    out = compile_query(sparql=query, question="Who led the US during WWII?")
    retrieves = [step for step in out.stage_linear_steps if step["kind"] == "retrieve"]
    overlap_step = next(
        step
        for step in out.stage_linear_steps
        if step["kind"] == "filter" and step["filter"].get("attr") == "overlap"
    )
    overlap = overlap_step["filter"]

    assert [step["retrieve"]["anchor_id"] for step in retrieves] == ["m.081pw", "m.060d2"]
    assert overlap["value"] == (
        "government.government_position_held.from",
        "government.government_position_held.to",
        "reference_interval",
        "reference_interval",
    )
    assert overlap["dynamic_bounds"] == {
        "anchor_id": "m.081pw",
        "start_attr": "time.event.start_date",
        "end_attr": "time.event.end_date",
        "start_op": "<",
        "end_op": ">",
        "reference_set": "S0",
    }
    assert overlap["overlap_ops"] == ("<", ">")
    assert out.status == "executable"
    assert out.source_coverage == 1.0

    candidate = next(
        step["produces"] for step in out.stage_linear_steps
        if step["kind"] == "hop"
        and step["hop"]["bind_from"] == retrieves[1]["produces"]
        and step["bound_var"] == "?y"
    )
    reference = retrieves[0]["produces"]
    assert candidate != reference
    assert overlap_step["requires"] == [candidate, reference]
    assert overlap["from_set"] == candidate
    visible = next(step for step in out.L3b_visible_steps if step.op == "FILTER")
    assert visible.args["from_set"] == candidate
    assert visible.requires == [candidate, reference]

    # Additional semantic dependencies must not become the Filter target,
    # including after the shared adapter remaps plan IDs to public set IDs.
    remap = {candidate: "S40", reference: "S10"}
    materialized = plan_action_adapter.materialize(
        overlap_step,
        PlanExecutionView(
            resolve_ref=lambda ref: remap.get(ref, ref),
            resolve_member_ref=lambda ref: remap.get(ref, ref),
            has_backend_expr=lambda _ref: True,
        ),
    )
    action = materialized.wire_action
    assert action["args"]["from_set"] == "S40"
    assert action["args"]["dynamic_bounds"]["reference_set"] == "S10"
    assert action["args"]["dynamic_bounds"]["anchor_id"] == "m.081pw"
    assert action["args"]["overlap_ops"] == ["<", ">"]


def test_downstream_fixed_object_constraint_is_applied_before_answer_projection():
    out = compile_query(
        sparql="""
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?x WHERE {
          ?c ns:music.featured_artist.recordings ns:m.recording .
          ?c ns:sports.sports_award_winner.awards ?award .
          ?award ns:sports.sports_award.season ?x .
          ?award ns:sports.sports_award.award ns:m.award_category .
        }
        """,
        property_range_resolver=lambda predicate: {
            "music.featured_artist.recordings": "music.recording",
            "sports.sports_award_winner.awards": "sports.sports_award",
            "sports.sports_award.season": "sports.sports_league_season",
            "sports.sports_award.award": "award.award_category",
        }.get(predicate),
    )

    assert out.status == "executable"
    assert out.source_coverage == 1.0
    assert [step.op for step in out.L3b_visible_steps] == [
        "RETRIEVE",
        "HOP",
        "HOP",
        "FILTER",
        "HOP",
        "NODE_FEATURE",
    ]
    assert [
        step.args.get("mid")
        for step in out.L3b_visible_steps
        if step.op == "RETRIEVE"
    ] == ["m.recording"]
    fixed_filter = next(
        step for step in out.L3b_visible_steps if step.op == "FILTER"
    )
    assert fixed_filter.bound_var == "?award"
    assert fixed_filter.args == {
        "attr": "sports.sports_award.award",
        "op": "==",
        "value": "m.award_category",
        "value_type": "entity_reference",
        "value_source": {"contract_version": "filter_value_source_v1", "kind": "identity_reference", "public_id": "m.award_category"},
    }
    season_hop = next(
        step
        for step in out.L3b_visible_steps
        if step.op == "HOP"
        and step.args.get("pred") == "sports.sports_award.season"
    )
    assert season_hop.requires == [fixed_filter.produces]


def test_fixed_object_on_answer_variable_remains_an_independent_anchor():
    out = compile_query(
        sparql="""
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?x WHERE {
          ns:m.sea ns:location.location.adjoin_s ?edge .
          ?edge ns:location.adjoining_relationship.adjoins ?x .
          ?x ns:location.country.currency_used ns:m.currency .
        }
        """,
        property_range_resolver=lambda predicate: {
            "location.location.adjoin_s": "location.adjoining_relationship",
            "location.adjoining_relationship.adjoins": "location.location",
            "location.country.currency_used": "finance.currency",
        }.get(predicate),
    )

    assert out.status == "executable"
    assert out.source_coverage == 1.0
    assert [
        step.args.get("mid")
        for step in out.L3b_visible_steps
        if step.op == "RETRIEVE"
    ] == ["m.currency", "m.sea"]
    assert not any(
        step.op == "FILTER"
        and step.args.get("attr") == "location.country.currency_used"
        for step in out.L3b_visible_steps
    )
    assert any(step.op == "INTERSECT" for step in out.L3b_visible_steps)
    assert out.validation_issues == []


def test_var_literal_extractor_does_not_slice_variable_suffix_as_number():
    ast = parse_sparql(
        "SELECT ?x WHERE { ?x ns:test.rel ?f . FILTER (?f1 = ?f) }"
    )

    assert _extract_var_lit_filters(ast.filters) == []


def test_var_literal_extractor_does_not_lower_date_arithmetic_as_zero_filter():
    ast = parse_sparql(
        "SELECT ?x WHERE { "
        "?x ns:test.from ?from . "
        "FILTER (xsd:dateTime(?reference) - xsd:dateTime(?from) > 0) "
        "}"
    )

    assert _extract_var_lit_filters(ast.filters) == []


def test_simple_numeric_filter_still_lowers_to_filter_step():
    out = compile_query(
        sparql=(
            "SELECT ?x WHERE { "
            "ns:m.anchor ns:test.items ?x . "
            "?x ns:test.score ?score . FILTER (?score >= 10) "
            "}"
        )
    )

    filt = next(step for step in out.L3b_visible_steps if step.op == "FILTER")
    assert filt.args == {"attr": "test.score", "op": ">=", "value": "10"}


def test_unsupported_date_arithmetic_filter_fails_closed():
    out = compile_query(
        sparql=(
            "SELECT ?x WHERE { "
            "?x ns:test.from ?from . "
            "FILTER (xsd:dateTime(?reference) - xsd:dateTime(?from) > 0) "
            "}"
        )
    )

    assert out.gated_reasons == ["unsupported_filter_arithmetic"]
    assert out.L3b_visible_steps == []


def test_variable_equality_filter_unifies_planir_bindings():
    out = compile_query(
        sparql=(
            "SELECT ?x WHERE { "
            "ns:m.anchor ns:test.left ?f . ?x ns:test.right ?f1 . "
            "FILTER (?f1 = ?f) "
            "}"
        )
    )

    assert out.gated_reasons == []
    assert out.status == "executable"
    assert out.constraint_coverage == 1.0


def test_zero_difference_date_comparison_defers_explicit_feature_reference():
    out = compile_query(
        sparql=(
            "SELECT ?x WHERE { "
            "ns:m.person ns:test.rows ?row . "
            "?row ns:test.location ?x . "
            "?row ns:test.start ?candidate_date . "
            "ns:m.event ns:test.start ?reference_date . "
            "FILTER (xsd:dateTime(?candidate_date) - "
            "xsd:dateTime(?reference_date) < 0) "
            "}"
        )
    )

    assert out.status == "executable"
    filtered = next(step for step in out.L3b_visible_steps if step.op == "FILTER")
    assert all(step.args.get("attr") != "test.start" for step in out.L3b_visible_steps if step.op == "NODE_FEATURE")
    source = filtered.args["value_source"]
    assert source["kind"] == "feature_reference"
    assert source["attr"] == "test.start"
    assert filtered.requires == [filtered.args["from_set"], source["from_set"]]
    assert "value" not in filtered.args
    assert "value_from" not in filtered.args
    stage = next(step["filter"] for step in out.stage_linear_steps if step["kind"] == "filter")
    assert stage["value_source"] == source
    assert "value" not in stage
    # The semantic comparison read is deferred, not the answer projection.
    assert out.L3b_visible_steps[-1].op == "NODE_FEATURE"
    assert out.L3b_visible_steps[-1].produces == "Ans"


def test_fixed_owner_literal_answer_uses_public_node_feature_projection():
    out = compile_query(
        sparql="""
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?x WHERE {
          ns:m.049sb ns:base.schemastaging.context_name.official_name ?x .
          FILTER (!isLiteral(?x) OR lang(?x) = '' OR langMatches(lang(?x), 'en'))
        }
        """,
        property_range_resolver=lambda predicate: (
            "type.text"
            if predicate == "base.schemastaging.context_name.official_name"
            else None
        ),
    )

    assert out.status == "executable"
    assert [step.op for step in out.L3b_visible_steps] == ["RETRIEVE", "NODE_FEATURE"]
    assert out.L3b_visible_steps[-1].args == {
        "attr": "base.schemastaging.context_name.official_name",
        "scope": "to",
        "from_set": "S0",
    }
    assert out.source_coverage == 1.0
    assert out.constraint_coverage == 1.0


def test_fixed_owner_entity_answer_remains_a_graph_hop():
    out = compile_query(
        sparql="""
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?x WHERE {
          ns:m.anchor ns:people.person.place_of_birth ?x .
        }
        """,
        property_range_resolver=lambda predicate: (
            "location.location"
            if predicate == "people.person.place_of_birth"
            else None
        ),
    )

    assert out.status == "executable"
    assert [step.op for step in out.L3b_visible_steps] == [
        "RETRIEVE",
        "HOP",
        "NODE_FEATURE",
    ]


def test_correlated_fixed_owner_literal_projection_fails_closed():
    out = compile_query(
        sparql="""
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?x WHERE {
          ns:m.anchor ns:measurement.value ?x .
          ns:m.anchor ns:measurement.unit ns:m.unit .
        }
        """,
        property_range_resolver=lambda predicate: (
            "type.float" if predicate == "measurement.value" else None
        ),
    )

    assert out.status == "unsupported"
    assert out.L3b_visible_steps == []
    assert out.gated_reasons == [
        "unsupported_tuple_join:correlated_constant_scalar_projection"
    ]


def test_unused_target_entity_edge_lowers_to_public_existence_semijoin():
    out = compile_query(
        sparql="""
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?x WHERE {
          ns:m.anchor ns:test.members ?x .
          ?x ns:test.contained_by ?container .
        }
        """,
        property_range_resolver=lambda predicate: {
            "test.members": "common.topic",
            "test.contained_by": "location.location",
        }.get(predicate),
    )

    assert out.status == "executable"
    assert out.source_coverage == 1.0
    assert [
        (step.args.get("pred"), step.args.get("direction"))
        for step in out.L3b_visible_steps
        if step.op == "HOP"
    ] == [
        ("test.members", "fwd"),
        ("test.contained_by", "fwd"),
        ("test.contained_by", "rev"),
    ]
    assert sum(step.op == "INTERSECT" for step in out.L3b_visible_steps) == 1


def test_target_property_consumed_by_filter_is_not_lowered_again_as_semijoin():
    out = compile_query(
        sparql="""
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?x WHERE {
          ns:m.actor ns:film.actor.film ?performance .
          ?performance ns:film.performance.film ?x .
          ?x ns:film.film.netflix_id ?number .
          FILTER (xsd:integer(?number) > 70020295)
        }
        """,
        property_range_resolver=lambda predicate: {
            "film.actor.film": "film.performance",
            "film.performance.film": "film.film",
            # Freebase models this scalar identifier as type.enumeration.
            "film.film.netflix_id": "type.enumeration",
        }.get(predicate),
    )

    assert out.status == "executable"
    assert out.source_coverage == 1.0
    assert [
        step.args.get("pred")
        for step in out.L3b_visible_steps
        if step.op == "HOP"
    ] == ["film.actor.film", "film.performance.film"]
    filters = [step for step in out.L3b_visible_steps if step.op == "FILTER"]
    assert len(filters) == 1
    assert filters[0].args == {
        "attr": "film.film.netflix_id",
        "op": ">",
        "value": "70020295",
        "field_cast": "xsd:integer",
        "value_type": "xsd:integer",
    }


def test_explicit_numeric_field_cast_is_not_erased_from_executable_plan():
    out = compile_query(
        sparql="""
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?x WHERE {
          ns:m.anchor ns:test.records ?x .
          ?x ns:test.record.identifier ?number .
          FILTER (xsd:integer(?number) > 70020295)
        }
        """,
        property_range_resolver=lambda predicate: {
            "test.records": "test.record",
            "test.record.identifier": "type.enumeration",
        }.get(predicate),
    )
    assert out.status == "executable"
    filters = [step for step in out.L3b_visible_steps if step.op == "FILTER"]
    assert len(filters) == 1
    # The stored schema stays enumeration; this is an explicit transformation
    # of field values, not a false declaration that the storage is typed int.
    assert filters[0].args.get("field_cast") == "xsd:integer"
    assert filters[0].args.get("value_type") != "type.int"


def test_unused_target_cycle_edge_compares_the_same_witness_endpoint():
    out = compile_query(
        sparql="""
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?x WHERE {
          ns:m.anchor ns:test.jurisdiction ?country .
          ?country ns:test.languages ?x .
          ?x ns:test.main_country ?country .
        }
        """,
        property_range_resolver=lambda predicate: {
            "test.jurisdiction": "location.country",
            "test.languages": "language.human_language",
            "test.main_country": "location.country",
        }.get(predicate),
    )

    assert out.status == "executable"
    assert out.source_coverage == 1.0
    main_country_hops = [
        step
        for step in out.L3b_visible_steps
        if step.op == "HOP" and step.args.get("pred") == "test.main_country"
    ]
    assert [step.args.get("direction") for step in main_country_hops] == ["fwd"]
    comparison, = [step for step in out.L3b_visible_steps if step.op == "COMPARE"]
    assert comparison.args["op"] == "=="
    assert any(step.op == "PROJECT" for step in out.L3b_visible_steps)


def test_unused_target_literal_edge_remains_fail_closed():
    out = compile_query(
        sparql="""
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?x WHERE {
          ns:m.anchor ns:test.members ?x .
          ?x ns:test.start_date ?date .
        }
        """,
        property_range_resolver=lambda predicate: {
            "test.members": "common.topic",
            "test.start_date": "type.datetime",
        }.get(predicate),
    )

    assert out.status == "invalid_plan"
    assert any(
        issue["kind"] == "source_triple_not_lowered"
        for issue in out.validation_issues
    )


@pytest.mark.parametrize("prefix", ["alpha", "renamed"])
def test_enum_only_anchors_preserve_correlated_record_answers(monkeypatch, prefix):
    types = {"test.role": "type.type", "test.degree": "type.type"}
    monkeypatch.setattr(sql2linear_pipeline, "_load_property_range_map", lambda: types)
    monkeypatch.setattr(sql2linear_pipeline, "_type_ancestors", lambda kind: {kind})
    role, degree = f"m.{prefix}_role", f"m.{prefix}_degree"
    out = compile_query(sparql=f"""
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?answer WHERE {{
          ?person ns:test.appointments ?appointment .
          ?appointment ns:test.role ns:{role} .
          ?person ns:test.educations ?record .
          ?record ns:test.degree ns:{degree} .
          ?record ns:test.school ?answer .
        }}
    """)
    assert out.status == "executable" and out.source_coverage == 1.0
    # The distractor school satisfies each projected branch independently,
    # but its selected person's education has the wrong degree.
    triples = {
        ("person", "test.appointments", "appointment"),
        ("appointment", "test.role", role),
        ("person", "test.educations", "right_record"),
        ("person", "test.educations", "wrong_record"),
        ("right_record", "test.degree", degree),
        ("right_record", "test.school", "right_school"),
        ("wrong_record", "test.degree", "other_degree"),
        ("wrong_record", "test.school", "distractor_school"),
        ("unrelated_record", "test.degree", degree),
        ("unrelated_record", "test.school", "distractor_school"),
    }
    sets = {}
    for step in out.L3b_visible_steps:
        args = step.args
        if step.op == "RETRIEVE":
            value = {args["mid"]}
        elif step.op == "HOP":
            source = sets[step.requires[0]]
            if args.get("direction") == "rev":
                value = {s for s, p, o in triples if p == args["pred"] and o in source}
            else:
                value = {o for s, p, o in triples if p == args["pred"] and s in source}
        elif step.op == "FILTER":
            value = {s for s in sets[step.requires[0]] if (s, args["attr"], args["value"]) in triples}
        elif step.op == "INTERSECT":
            value = set.intersection(*(sets[s] for s in step.requires))
        elif step.op == "NODE_FEATURE":
            assert sets[step.requires[0]] == {"right_school"}
            continue
        else:
            pytest.fail(f"unexpected fixture operation: {step.op}")
        sets[step.produces] = value


@pytest.mark.parametrize("range_type", ["type.text", "type.enumeration"])
def test_owner_ranking_property_is_not_also_a_residual_hop(range_type):
    out = compile_query(
        sparql="""PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?answer WHERE {
          ns:m.source ns:test.items ?answer .
          ?answer ns:test.metric ?value .
        } ORDER BY DESC(xsd:integer(?value)) LIMIT 1""",
        property_range_resolver=lambda pred: range_type if pred == "test.metric" else "common.topic",
    )
    assert out.status == "executable" and out.source_coverage == 1.0
    assert not any(s.op == "HOP" and s.args["pred"] == "test.metric" for s in out.L3b_visible_steps)
    ranking = next(s for s in out.L3b_visible_steps if s.op == "ORDER_BY")
    assert ranking.args == {"attr": "test.metric", "dir": "DESC", "field_cast": "xsd:integer"}
