from tot.planner.sql2linear_pipeline import compile_query


Q1979 = """
PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT DISTINCT ?x WHERE {
  FILTER (?x != ?c)
  FILTER (!isLiteral(?x) OR lang(?x) = '' OR langMatches(lang(?x), 'en'))
  ?c ns:sports.sports_team.fight_song ns:m.0pm6fmn .
  ?c ns:sports.sports_team.roster ?y .
  ?y ns:sports.sports_team_roster.player ?x .
  ?y ns:sports.sports_team_roster.number ?sk0 .
  FILTER (str(?sk0) = "22")
  FILTER(NOT EXISTS {?y ns:sports.sports_team_roster.from ?sk1} ||
    EXISTS {?y ns:sports.sports_team_roster.from ?sk2 .
    FILTER(xsd:datetime(?sk2) <= "2015-08-10"^^xsd:dateTime) })
  FILTER(NOT EXISTS {?y ns:sports.sports_team_roster.to ?sk3} ||
    EXISTS {?y ns:sports.sports_team_roster.to ?sk4 .
    FILTER(xsd:datetime(?sk4) >= "2015-08-10"^^xsd:dateTime) })
}
"""


Q358 = """
PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT DISTINCT ?x WHERE {
  FILTER (?x != ns:m.07ldhs)
  FILTER (!isLiteral(?x) OR lang(?x) = '' OR langMatches(lang(?x), 'en'))
  ns:m.07ldhs ns:film.actor.film ?y .
  ?y ns:film.performance.film ?x .
  FILTER(NOT EXISTS {?x ns:film.film.initial_release_date ?sk0} ||
    EXISTS {?x ns:film.film.initial_release_date ?sk1 .
    FILTER(xsd:datetime(?sk1) >= "2011-01-01"^^xsd:dateTime) })
  FILTER(NOT EXISTS {?x ns:film.film.initial_release_date ?sk2} ||
    EXISTS {?x ns:film.film.initial_release_date ?sk3 .
    FILTER(xsd:datetime(?sk3) <= "2011-12-31"^^xsd:dateTime) })
  ?x ns:film.film.initial_release_date ?num .
  FILTER (?num < "2011-10-30"^^xsd:dateTime) .
}
"""


Q1519 = """
PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT DISTINCT ?x WHERE {
  FILTER (?x != ns:m.0wsr)
  FILTER (!isLiteral(?x) OR lang(?x) = '' OR langMatches(lang(?x), 'en'))
  ns:m.0wsr ns:sports.sports_team.roster ?y .
  ?y ns:sports.sports_team_roster.player ?x .
  ?y ns:sports.sports_team_roster.position ns:m.06b1q .
  FILTER(NOT EXISTS {?y ns:sports.sports_team_roster.from ?sk0} ||
    EXISTS {?y ns:sports.sports_team_roster.from ?sk1 .
    FILTER(xsd:datetime(?sk1) <= "2012-12-31"^^xsd:dateTime) })
  FILTER(NOT EXISTS {?y ns:sports.sports_team_roster.to ?sk2} ||
    EXISTS {?y ns:sports.sports_team_roster.to ?sk3 .
    FILTER(xsd:datetime(?sk3) >= "2012-01-01"^^xsd:dateTime) })
  ?x ns:sports.pro_athlete.career_start ?num .
}
ORDER BY DESC(?num) LIMIT 1
"""


Q866 = """
PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT DISTINCT ?x WHERE {
  FILTER (?x != ?c)
  FILTER (!isLiteral(?x) OR lang(?x) = '' OR langMatches(lang(?x), 'en'))
  ?c ns:music.composer.compositions ns:m.01099x08 .
  ?c ns:people.person.spouse_s ?y .
  ?y ns:people.marriage.spouse ?x .
  ?y ns:people.marriage.type_of_union ns:m.04ztj .
  ?y ns:people.marriage.from ?sk0 .
}
ORDER BY xsd:datetime(?sk0)
LIMIT 1
"""


Q_WEBQSP_663 = """
PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT DISTINCT ?x WHERE {
  FILTER (?x != ns:m.083qr)
  FILTER (!isLiteral(?x) OR lang(?x) = '' OR langMatches(lang(?x), 'en'))
  ns:m.083qr ns:people.person.spouse_s ?y .
  ?y ns:people.marriage.from ?x .
  ?y ns:people.marriage.type_of_union ns:m.04ztj .
}
"""


Q_WEBQSP_1695 = """
PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT DISTINCT ?x WHERE {
  FILTER (?x != ns:m.09bg4l)
  FILTER (!isLiteral(?x) OR lang(?x) = '' OR langMatches(lang(?x), 'en'))
  ns:m.09bg4l ns:government.politician.government_positions_held ?y .
  ?y ns:government.government_position_held.from ?x .
  ?y ns:government.government_position_held.basic_title ns:m.060c4 .
}
"""


Q_CWQ_2536 = """
PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT DISTINCT ?x WHERE {
  FILTER (?x != ns:m.0g2lq)
  ns:m.0g2lq ns:film.actor.film ?y .
  ?y ns:film.performance.film ?x .
  ?x ns:film.film.directed_by ns:m.0g2lq .
  ?x ns:film.film.initial_release_date ?num .
}
ORDER BY DESC(?num) LIMIT 1
"""


Q_WEBQSP_1924 = """
PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT DISTINCT ?x WHERE {
  ns:m.09c7w0 ns:location.location.contains ?x .
  ?x ns:travel.travel_destination.climate ?y .
  ?y ns:travel.travel_destination_monthly_climate.month ns:m.028kb .
  ?y ns:travel.travel_destination_monthly_climate.average_max_temp_c ?max_temp .
}
ORDER BY DESC(xsd:float(?max_temp)) LIMIT 1
"""


Q_WEBQSP_1857 = """
PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT DISTINCT ?x WHERE {
  FILTER (?x != ns:m.06mt91)
  FILTER (!isLiteral(?x) OR lang(?x) = '' OR langMatches(lang(?x), 'en'))
  ns:m.06mt91 ns:music.artist.album ?x .
  FILTER(NOT EXISTS {?x ns:music.album.release_date ?sk0} ||
    EXISTS {?x ns:music.album.release_date ?sk1 .
    FILTER(xsd:datetime(?sk1) >= "2012-01-01"^^xsd:dateTime) })
  FILTER(NOT EXISTS {?x ns:music.album.release_date ?sk2} ||
    EXISTS {?x ns:music.album.release_date ?sk3 .
    FILTER(xsd:datetime(?sk3) <= "2012-12-31"^^xsd:dateTime) })
}
"""


Q_WEBQSP_3489 = """
PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT DISTINCT ?x WHERE {
  FILTER (?x != ns:m.05ftlg)
  FILTER (!isLiteral(?x) OR lang(?x) = '' OR langMatches(lang(?x), 'en'))
  ns:m.05ftlg ns:type.object.name ?x .
}
"""


Q_WEBQSP_3447 = """
PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT DISTINCT ?x WHERE {
  ns:m.022wsn ns:people.person.place_of_birth ?y .
  ?y ns:location.location.containedby ?x .
  ?x ns:geography.island.body_of_water [] .
}
"""


def _filters(output, attr=None):
    return [
        step
        for step in output.L3b_visible_steps
        if step.op == "FILTER" and (attr is None or step.args.get("attr") == attr)
    ]


def test_webqsp_663_projects_marriage_date_as_public_feature_not_hop():
    output = compile_query(
        sparql=Q_WEBQSP_663,
        question="what age did william penn get married?",
    )

    assert output.status == "executable"
    assert output.constraint_coverage == 1.0
    assert not any(
        step.op == "HOP" and step.args.get("pred") == "people.marriage.from"
        for step in output.L3b_visible_steps
    )
    answer = output.L3b_visible_steps[-1]
    assert answer.op == "NODE_FEATURE"
    assert answer.args["attr"] == "people.marriage.from"
    assert answer.bound_var is None


def test_webqsp_1695_projects_position_start_as_public_feature_not_hop():
    output = compile_query(
        sparql=Q_WEBQSP_1695,
        question="when did truman become president?",
    )

    assert output.status == "executable"
    assert output.constraint_coverage == 1.0
    assert not any(
        step.op == "HOP" and step.args.get("pred") == "government.government_position_held.from"
        for step in output.L3b_visible_steps
    )
    answer = output.L3b_visible_steps[-1]
    assert answer.op == "NODE_FEATURE"
    assert answer.args["attr"] == "government.government_position_held.from"


def test_webqsp_1857_preserves_null_safe_release_date_semantics():
    output = compile_query(
        sparql=Q_WEBQSP_1857,
        question="what rihanna new album called 2012?",
    )

    assert output.status == "executable"
    assert output.constraint_coverage == 1.0
    filters = _filters(output, "music.album.release_date")
    assert [step.args["op"] for step in filters] == [">=", "<="]
    assert all(step.args.get("missing_policy") == "include" for step in filters)


def test_webqtest_1979_str_constraint_is_lowered_on_roster_row():
    output = compile_query(
        sparql=Q1979,
        question="Who is the athlete with #22 jersey on the Miami Dolphins team?",
    )

    assert output.status == "executable"
    assert output.constraint_coverage == 1.0
    number_filter = _filters(output, "sports.sports_team_roster.number")
    assert len(number_filter) == 1
    assert number_filter[0].args == {
        "attr": "sports.sports_team_roster.number",
        "op": "=",
        "value": "22",
    }
    assert number_filter[0].bound_var == "?y"
    record = next(
        item
        for item in output.constraint_records
        if item["predicate"] == "sports.sports_team_roster.number"
    )
    assert record["wrapper"].lower() == "str"
    assert record["status"] == "lowered"
    assert record["lowered_plan_step"] == number_filter[0].uid


def test_webqtrn_358_preserves_all_three_release_date_constraints():
    output = compile_query(
        sparql=Q358,
        question=(
            "In what films released between January 1 and October 30 of 2011 "
            "did Taylor Lautner star?"
        ),
    )

    assert output.status == "executable"
    assert output.constraint_coverage == 1.0
    release_filters = _filters(output, "film.film.initial_release_date")
    assert {
        (step.args["op"], step.args["value"], step.bound_var)
        for step in release_filters
    } == {
        (">=", "2011-01-01", "?x"),
        ("<=", "2011-12-31", "?x"),
        ("<", "2011-10-30", "?x"),
    }
    lowered = [
        item
        for item in output.constraint_records
        if item["predicate"] == "film.film.initial_release_date"
    ]
    assert len(lowered) == 3
    assert all(item["status"] == "lowered" for item in lowered)


def test_webqtrn_1519_intersects_shared_roster_cvt_before_projection():
    output = compile_query(
        sparql=Q1519,
        question="What pro athlete who started his career latest was a Falcons 2012 quarterback?",
    )

    assert output.status == "executable"
    steps = output.L3b_visible_steps
    position = next(
        step
        for step in steps
        if step.op == "HOP"
        and step.args.get("pred") == "sports.sports_team_roster.position"
    )
    roster = next(
        step
        for step in steps
        if step.op == "HOP" and step.args.get("pred") == "sports.sports_team.roster"
    )
    intersect = next(step for step in steps if step.op == "INTERSECT")
    overlap = next(
        step
        for step in steps
        if step.op == "FILTER" and step.args.get("attr") == "overlap"
    )
    player = next(
        step
        for step in steps
        if step.op == "HOP"
        and step.args.get("pred") == "sports.sports_team_roster.player"
    )

    assert position.args["direction"] == "rev"
    assert position.bound_var == roster.bound_var == intersect.bound_var == "?y"
    assert set(intersect.requires) == {position.produces, roster.produces}
    assert overlap.requires == [intersect.produces]
    assert overlap.bound_var == "?y"
    assert player.requires == [overlap.produces]
    assert player.bound_var == "?x"


def test_webqtrn_866_orders_marriage_rows_before_spouse_projection():
    output = compile_query(
        sparql=Q866,
        question="Who composed Come in Stranger's first wife?",
    )

    assert output.status == "executable"
    steps = output.L3b_visible_steps
    marriage_filter = next(
        step
        for step in steps
        if step.op == "FILTER" and step.args.get("attr") == "people.marriage.type_of_union"
    )
    order = next(step for step in steps if step.op == "ORDER_BY")
    topk = next(step for step in steps if step.op == "TOPK")
    spouse = next(
        step
        for step in steps
        if step.op == "HOP" and step.args.get("pred") == "people.marriage.spouse"
    )

    assert marriage_filter.helpers == []
    assert marriage_filter.bound_var == order.bound_var == topk.bound_var == "?y"
    assert order.args == {"attr": "people.marriage.from", "dir": "ASC"}
    compare = next(step for step in steps if step.op == "COMPARE")
    projections = [step for step in steps if step.op == "PROJECT" and step.args.get("mode") == "same_path"]
    assert len(projections) == 2
    assert steps.index(spouse) < steps.index(compare) < steps.index(order) < steps.index(topk)
    assert order.requires == [projections[0].produces]
    assert projections[0].args["from_set"] == compare.produces
    assert projections[0].args["binding_path"][-1] == marriage_filter.produces
    assert projections[1].args["from_set"] == topk.produces
    assert projections[1].args["binding_path"][-1] == compare.produces
    assert topk.requires == [order.produces]
    assert spouse.requires == [marriage_filter.produces]
    assert spouse.bound_var == "?x"


def test_cwq_2536_intersects_answer_branches_before_topk():
    output = compile_query(
        sparql=Q_CWQ_2536,
        question=(
            "Of the films directed by Ron Howard, which is the film that was "
            "released last?"
        ),
    )

    assert output.status == "executable"
    steps = output.L3b_visible_steps
    intersect_index = next(
        index
        for index, step in enumerate(steps)
        if step.op == "INTERSECT" and step.bound_var == "?x"
    )
    order_index = next(index for index, step in enumerate(steps) if step.op == "ORDER_BY")
    topk_index = next(index for index, step in enumerate(steps) if step.op == "TOPK")

    assert intersect_index < order_index < topk_index
    assert steps[order_index].requires == [steps[intersect_index].produces]


def test_webqsp_1924_constrains_rank_owner_after_answer_branch_merge():
    output = compile_query(
        sparql=Q_WEBQSP_1924,
        question="where is the warmest weather in the united states in december?",
    )

    assert output.status == "executable"
    steps = output.L3b_visible_steps
    topk_index = next(index for index, step in enumerate(steps) if step.op == "TOPK")
    answer_intersects = [
        index
        for index, step in enumerate(steps)
        if step.op == "INTERSECT" and step.bound_var == "?x"
    ]
    owner_intersects = [
        index
        for index, step in enumerate(steps)
        if step.op == "INTERSECT" and step.bound_var == "?y"
    ]

    assert answer_intersects
    assert owner_intersects
    # The first answer intersection constrains the ranking domain.  A second
    # intersection after TopK projects the winning climate row back to the
    # already-constrained answer set.
    assert min(answer_intersects) < min(owner_intersects) < topk_index
    assert max(answer_intersects) > topk_index


def test_webqsp_3489_language_guard_uses_canonical_public_name_projection():
    output = compile_query(
        sparql=Q_WEBQSP_3489,
        question="what is the australian open called?",
    )

    assert output.status == "executable"
    feature = output.L3b_visible_steps[-1]
    assert feature.op == "NODE_FEATURE"
    assert feature.args["attr"] == "name"


def test_webqsp_3447_anonymous_existential_edge_is_lowered_as_semijoin():
    output = compile_query(
        sparql=Q_WEBQSP_3447,
        question="what island is bethany hamilton from?",
    )

    assert output.status == "executable"
    assert output.constraint_coverage == 1.0
    body_hops = [
        step
        for step in output.L3b_visible_steps
        if step.op == "HOP"
        and step.args.get("pred") == "geography.island.body_of_water"
    ]
    assert [step.args.get("direction") for step in body_hops] == ["fwd", "rev"]
    assert any(step.op == "INTERSECT" for step in output.L3b_visible_steps)
