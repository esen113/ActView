from tot.planner.sql2linear_pipeline import _extract_question_time_mentions


def test_mixed_date_separators_preserve_calendar_ambiguity_rejection():
    from tot.protocol.literals import extract_question_time_mentions
    parsed = extract_question_time_mentions("Who was born on 05-13/1801?")
    assert any(item.get("start") == "1801-05-13" for item in parsed)
    assert not any(item.get("source") == "date" for item in extract_question_time_mentions("05-06/1801"))


def test_typed_number_derivation_retains_question_span_and_not_text_identity():
    from tot.protocol.evidence import EvidenceFrontier
    from tot.protocol.literals import question_numeric_derivations
    question = "Which two cities exceed 279.5 billion?"
    frontier = EvidenceFrontier(question=question)
    for value, text in (("2", "two"), ("279500000000", "279.5 billion")):
        proof = frontier.resolve({"kind": "value", "value": value, "datatype": "xsd:decimal", "allowed_sources": ["question"]})
        assert proof and proof["derivations"][0]["text"] == text
        span = proof["derivations"][0]
        assert question[span["start"]:span["end"]] == text
    assert not frontier.resolve({"kind": "value", "value": "2", "datatype": "xsd:string", "allowed_sources": ["question"]})
    assert question_numeric_derivations("one hundred and twenty five")[0]["value"] == "125"
    assert question_numeric_derivations("two and three") == []
from decimal import Decimal

import pytest

from tot.protocol.literals import (
    is_catalog_field_datatype,
    canonical_quantity,
    canonical_temporal,
    extract_question_time_mentions,
    is_literal_datatype,
    project_public_value,
    question_has_current_intent,
    quantity_literal_in_text,
    temporal_literal_in_text,
    temporal_equivalent,
)


def test_current_intent_recognizes_open_ended_since_wording() -> None:
    assert question_has_current_intent(
        "Which justices have been part of the court since August 10th of 1993?"
    )


def test_current_intent_does_not_reclassify_closed_historical_interval() -> None:
    assert not question_has_current_intent(
        "Which justices served from August 10th of 1993 to January 1st of 2001?"
    )


def test_current_intent_recognizes_present_team_membership() -> None:
    assert question_has_current_intent(
        "Who is the athlete with #22 jersey on the Miami Dolphins team?"
    )
    assert question_has_current_intent("who is number 22 on miami dolphins?")


def test_current_intent_does_not_reclassify_historical_team_membership() -> None:
    assert not question_has_current_intent(
        "Who was the athlete with #22 jersey on the Miami Dolphins team in 2011?"
    )


def test_current_intent_recognizes_public_state_predicates() -> None:
    questions = [
        "Where does the president of Noelani Elementary School live?",
        "What home of Sherrod Brown has a location GNIS feature ID larger than 1056410?",
        "Which city of residence for Barack Obama has a neighborhood named Brentwood?",
        "who does marion barber play 4?",
        "who is the falcons kicker?",
        "what team is ronaldinho on?",
        "who is chris cooley married to?",
        "who are the judges of the supreme court?",
        "who is president of france?",
        "what is the king of spain's name?",
        "who is the new governor of oregon?",
    ]

    assert all(question_has_current_intent(question) for question in questions)


def test_inferred_current_intent_yields_to_explicit_historic_date() -> None:
    assert not question_has_current_intent(
        "What team is Ronaldinho on in 2004?"
    )
    assert not question_has_current_intent(
        "Where does the president live in 1999?"
    )


@pytest.mark.parametrize("question", [
    "What team does Chris Humphrey play for?",
    "Which club does the player play for?",
    "Which team do the players play for?",
])
def test_present_team_question_with_does_or_do(question):
    assert question_has_current_intent(question)


@pytest.mark.parametrize("question", [
    "What team does the player play for in 2012?",
    "Which club did the player play for?",
    "Which club will the player play for?",
    "Which club does the player want to play for?",
    "Which club does the player not play for?",
])
def test_team_question_does_not_infer_current_positive_membership(question):
    assert not question_has_current_intent(question)


@pytest.mark.parametrize("question,expected,pushdown", [
    ("What team does Chris Humphrey play for?", "as_of_dataset", True),
    ("Which team did the player play for?", "2015-08-10", False),
    ("What team does the player play for in 2012?", "2015-08-10", False),
])
def test_present_team_window_never_exposes_an_unmentioned_source_date(question, expected, pushdown):
    from tot.planner.sql2linear_pipeline import _normalize_time_windows_for_question

    window, = _normalize_time_windows_for_question([
        ("?roster", "sports.sports_team_roster", "sports.sports_team_roster.from",
         "sports.sports_team_roster.to", "2015-08-10", "2015-08-10"),
    ], question)
    assert window["pushdown"] is pushdown
    assert window["value"][2:] == (expected, expected)
    assert window["value_source"] == ("as_of_dataset" if pushdown else "unavailable")


def test_literal_datatype_is_owned_by_shared_contract() -> None:
    assert is_literal_datatype("type.datetime")
    assert is_literal_datatype("type.enumeration")
    assert is_literal_datatype("http://www.w3.org/2001/XMLSchema#string")
    assert not is_literal_datatype("measurement_unit.dated_integer")
    assert not is_literal_datatype("film.film_genre")
    assert not is_catalog_field_datatype("type.enumeration")
    assert is_catalog_field_datatype("type.datetime")


@pytest.mark.parametrize("prefix", ["", "fb:", "ns:", "http://rdf.freebase.com/ns/"])
def test_measurement_cvt_types_are_entities_but_their_primitive_ranges_are_literals(prefix):
    for entity_type in ("measurement_unit.dated_integer", "measurement_unit.dated_float", "measurement_unit.unit"):
        assert not is_literal_datatype(prefix + entity_type)
        assert not is_catalog_field_datatype(prefix + entity_type)
    for literal_type in ("type.int", "type.float", "type.datetime"):
        assert is_literal_datatype(prefix + literal_type)
        assert is_catalog_field_datatype(prefix + literal_type)


def test_unit_aliases_and_public_urls_are_canonicalized_without_fuzzy_repair() -> None:
    from tot.protocol.literals import (
        extract_url_literals,
        unit_literal_in_text,
        units_equivalent,
        url_literal_in_text,
    )

    assert units_equivalent("minute", "minutes")
    assert units_equivalent("United States dollars", "USD")
    assert unit_literal_in_text("foot", "The elevation is 873 feet.")
    assert url_literal_in_text("http://www.curtis.edu", "See www.curtis.edu.")
    assert extract_url_literals('http"//www.anticon.com') == (
        "http://anticon.com",
    )
    assert url_literal_in_text(
        "http://www.anticon.com",
        'Which site is http"//www.anticon.com?',
    )


def test_shared_question_time_parser_preserves_planner_semantics():
    question = (
        "Which event happened on March 5, 2012, after 13/04/2011 "
        "but before the ambiguous 04/05/2010 date?"
    )

    expected = [
        {"start": "2012-03-05", "end": "2012-03-05", "source": "date"},
        {"start": "2011-04-13", "end": "2011-04-13", "source": "date"},
        {"start": "2010-01-01", "end": "2010-12-31", "source": "year"},
    ]
    assert extract_question_time_mentions(question) == expected
    assert _extract_question_time_mentions(question) == expected


def test_question_time_parser_rejects_invalid_and_ambiguous_dates():
    assert extract_question_time_mentions("Was it 31/02/2012 or 04/05/2010?") == [
        {"start": "2012-01-01", "end": "2012-12-31", "source": "year"},
        {"start": "2010-01-01", "end": "2010-12-31", "source": "year"},
    ]


@pytest.mark.parametrize("surface, expected", [
    ("11-11-1926", "1926-11-11"),
    ("November 6,2000", "2000-11-06"),
    ("24 February 1871", "1871-02-24"),
    ("February 24th,1871", "1871-02-24"),
    ("1871-02-24", "1871-02-24"),
    ("24/02/1871", "1871-02-24"),
    ("02/24/1871", "1871-02-24"),
    ("02/02/1871", "1871-02-02"),
    ("August 10th of 1993", "1993-08-10"),
    ("24th of February,1871", "1871-02-24"),
    ("Sep. the 27th, 2009", "2009-09-27"),
    ("September the 27th of 2009", "2009-09-27"),
    ("FEB. THE 29TH, 2000", "2000-02-29"),
])
def test_explicit_dates_share_exact_grounding_with_planner(surface, expected):
    question = f"Which event happened on {surface}?"
    mentions = [{"start": expected, "end": expected, "source": "date"}]
    assert extract_question_time_mentions(question) == mentions
    assert _extract_question_time_mentions(question) == mentions
    assert temporal_literal_in_text(expected, question, "date")


@pytest.mark.parametrize("surface", [
    "04/05/1871", "29 February 1871", "31/02/1871", "13/13/1871",
    "00/00/1871", "February 24,0000", "February 241871", "-1871-02-24",
    "February the 29th, 1871", "September the 31st, 1871",
])
def test_date_extension_does_not_guess_or_accept_invalid_calendar_dates(surface):
    assert not any(item["source"] == "date" for item in extract_question_time_mentions(surface))
    assert not temporal_literal_in_text("1871-02-25", surface, "date")


def test_date_grounding_preserves_precision_and_untyped_identifier_boundary():
    assert not temporal_literal_in_text("1913-10-14", "It happened in the year 1913.", "date")
    # Complete historic dates have calendar syntax; a bare number does not.
    assert extract_question_time_mentions("The identifier is 1800.") == []
    assert temporal_literal_in_text("1800", "It happened in 1800.", "year")


def test_slash_date_supports_a_proposed_day_without_assuming_a_date_order():
    question = "Which legislative session began on 01/03/1969?"
    for value in ("1969-01-03", "1969-03-01"):
        assert temporal_literal_in_text(value, question, "date")
        assert not temporal_literal_in_text(value, question, "date", boundary="start")
    assert not temporal_literal_in_text("1969-01-04", question, "date")
    assert not temporal_literal_in_text("1969-01-03T12:00:00", question, "datetime")
    assert _extract_question_time_mentions(question) == [
        {"start": "1969-01-01", "end": "1969-12-31", "source": "year"}
    ]


@pytest.mark.parametrize("surface,value", [
    ("04-05/2010", "2010-04-05"),
    ("31/02/2012", "2012-02-31"),
    ("12/04/05/2010", "2010-04-05"),
    ("04/05/2010/2", "2010-04-05"),
    ("ID-04/05/2010", "2010-04-05"),
])
def test_slash_date_grounding_rejects_invalid_dates_and_identifier_fragments(surface, value):
    assert not temporal_literal_in_text(value, surface, "date")


@pytest.mark.parametrize("surface, month, end", [
    ("10-1992", "1992-10", "1992-10-31"),
    ("01/1992", "1992-01", "1992-01-31"),
    ("1992-02", "1992-02", "1992-02-29"),
    ("February 1871", "1871-02", "1871-02-28"),
    ("December of 2010", "2010-12", "2010-12-31"),
    ("Feb. of 2024", "2024-02", "2024-02-29"),
    ("in AUGUST OF 1999", "1999-08", "1999-08-31"),
])
def test_month_mentions_keep_precision_and_share_interval_bounds(surface, month, end):
    start = month + "-01"
    expected = [{"start": start, "end": end, "source": "month"}]
    assert extract_question_time_mentions(surface) == expected
    assert _extract_question_time_mentions(surface) == expected
    assert temporal_literal_in_text(month, surface, "type.datetime")
    assert not temporal_literal_in_text(start, surface, "type.datetime")
    assert not temporal_literal_in_text(end, surface, "type.datetime")
    assert temporal_literal_in_text(start, surface, "type.datetime", boundary="start")
    assert temporal_literal_in_text(end, surface, "type.datetime", boundary="end")
    assert not temporal_literal_in_text(end, surface, "type.datetime", boundary="start")


@pytest.mark.parametrize("surface", ["00-1992", "13-1992", "part-10-1992", "1/10/1992", "1992-13-01"])
def test_month_parser_does_not_reinterpret_invalid_dates_or_identifier_fragments(surface):
    assert not any(item["source"] == "month" for item in extract_question_time_mentions(surface))


@pytest.mark.parametrize("question", [
    "Which country is a member of the council?",
    "Which countries are members of the association?",
    "Which place is home to the athlete?",
])
def test_current_affiliation_and_residence_have_explicit_positive_predicates(question):
    assert question_has_current_intent(question)
    assert not question_has_current_intent(question[:-1] + " in 1999?")


@pytest.mark.parametrize("question", [
    "Which country has members of the council?",
    "Which country was a member of the council?",
    "Which country is not a member of the council?",
    "Which place was home to the athlete?",
    "Which place is not home to the athlete?",
])
def test_affiliation_and_residence_do_not_imply_unstated_current_membership(question):
    assert not question_has_current_intent(question)


@pytest.mark.parametrize("value", ["1992-01", "1992-12", "1992-01-01", "1992-12-31"])
def test_scalar_calendar_evidence_cannot_borrow_year_interval_endpoints(value):
    assert not temporal_literal_in_text(value, "It happened in 1992.", "type.datetime")


def test_calendar_bound_derivation_is_explicit_and_does_not_invent_clock_time():
    assert temporal_literal_in_text("1992-01-01", "in 1992", "date", boundary="start")
    assert temporal_literal_in_text("1992-12-31", "in 1992", "date", boundary="end")
    assert not temporal_literal_in_text("1992-06-01", "in 1992", "date", boundary="start")
    assert not temporal_literal_in_text("1992-10-01T12:00:00", "October 1, 1992", "datetime")
    assert temporal_literal_in_text("1992-10-01T12:00:00", "at 1992-10-01T12:00:00", "datetime")
    assert not temporal_literal_in_text("1871-02-24", "on -1871-02-24", "date")


def test_public_value_projection_renders_entity_label_and_attests_pair():
    projection = project_public_value(
        ["Q5"],
        label_resolver=lambda value: "human" if value == "Q5" else "",
    )

    assert projection.display_values == ("human (Q5)",)
    assert projection.evidence_atoms == ("Q5", "human", "human (Q5)")
    assert projection.entity_labels == {"Q5": "human"}


def test_public_value_projection_keeps_quantity_unit_atomic():
    projection = project_public_value(
        {"type": "quantity", "value": "42", "unit": "kilogram"}
    )

    assert projection.display_values == ("42 kilogram",)
    assert projection.evidence_atoms == ("42", "kilogram", "42 kilogram")
    assert projection.units == ("kilogram",)


def test_quantity_grounding_accepts_public_plural_and_unit_aliases():
    assert quantity_literal_in_text(
        "1500 square kilometre",
        "Which area is greater than 1,500 square kilometres?",
    )
    assert quantity_literal_in_text(
        "12346000000 United States dollar",
        "Which company reports 12346000000 USD?",
    )
    assert quantity_literal_in_text(
        "1.9 daughter",
        "Does that person have fewer than 1.9 daughters?",
    )


def test_declared_year_grounding_accepts_historic_question_year_only() -> None:
    assert temporal_literal_in_text(
        "1800",
        "Tell me the one with the biggest area within the entities founded in 1800.",
        "year",
    )
    assert not temporal_literal_in_text("1800", "The identifier is 18001.", "year")


@pytest.mark.parametrize("value,text", [
    ("697", "established after 697?"),
    ("0697", "established after 697?"),
    ("69", "founded in 69"),
    ("-69", "recorded in -69"),
    ("697", "Founded in 697."),
])
def test_declared_historic_year_evidence_is_not_changed_by_zero_padding(value, text):
    assert temporal_literal_in_text(value, text, "year")


@pytest.mark.parametrize("text", ["identifier 1697", "identifier id697", "amount 697.5", "year -697",
                                 "amount 0697.5", "amount 1,697", "code 12/697", "code part-697"])
def test_historic_year_evidence_never_borrows_substrings_or_opposite_sign(text):
    assert not temporal_literal_in_text("697", text, "year")


def test_canonical_quantity_parses_combined_public_value_and_unit():
    assert canonical_quantity("98 minutes") == (
        "duration_s",
        Decimal("5880"),
        "minute",
    )
    assert canonical_quantity("6 feet") == (
        "length_m",
        Decimal("1.8288"),
        "foot",
    )


def test_canonical_temporal_disambiguates_gyear_timezone() -> None:
    value = canonical_temporal("1991-08:00", "xsd:gYear")

    assert value is not None
    assert value.lexical == "1991"
    assert value.precision == "year"
    assert value.timezone == "-08:00"
    assert temporal_equivalent(
        "1991",
        "1991-08:00",
        observed_datatype="xsd:gYear",
    )


def test_canonical_temporal_accepts_sql_datetime_lexical() -> None:
    value = canonical_temporal("1991-01-01 00:00:00")

    assert value is not None
    assert value.lexical == "1991-01-01T00:00:00"
    assert value.precision == "datetime"


@pytest.mark.parametrize("datatype,value,finer", [
    ("gYear", "2004", "2004-02"),
    ("gYearMonth", "2004-02", "2004-02-29"),
    ("date", "2004-02-29", "2004-02-29T12:00:00"),
])
def test_explicit_calendar_equality_requires_rdf_precision(datatype, value, finer):
    from rdflib import Graph, Literal, Namespace, URIRef
    from tot.protocol.literals import temporal_calendar_equality_expr
    xsd = "http://www.w3.org/2001/XMLSchema#"
    ns = Namespace("urn:test:")
    graph = Graph()
    next_type = {"gYear": "gYearMonth", "gYearMonth": "date", "date": "dateTime"}[datatype]
    for name, lexical, dtype in (("same", value, datatype), ("zoned", value + "-08:00", datatype),
                                 ("finer", finer, next_type), ("text", value, "string")):
        graph.add((ns[name], ns["calendar"], Literal(lexical, datatype=URIRef(xsd + dtype), normalize=False)))
    expression = temporal_calendar_equality_expr("?v", value, datatype="xsd:" + datatype)
    answer = {str(row[0]) for row in graph.query(f"SELECT ?s WHERE {{ ?s <urn:test:calendar> ?v FILTER({expression}) }}")}
    assert answer == {str(ns["same"]), str(ns["zoned"])}
    expression = temporal_calendar_equality_expr("?v", value + "-08:00", datatype="xsd:" + datatype)
    answer = {str(row[0]) for row in graph.query(f"SELECT ?s WHERE {{ ?s <urn:test:calendar> ?v FILTER({expression}) }}")}
    assert answer == {str(ns["zoned"])}


def test_explicit_calendar_type_cannot_silently_accept_a_different_precision():
    from tot.protocol.literals import temporal_calendar_equality_expr
    with pytest.raises(ValueError, match="precision_mismatch"):
        temporal_calendar_equality_expr("?v", "2004-02-29", datatype="xsd:gYearMonth")


@pytest.mark.parametrize("question", [
    "Where in a coastal region does the author live?",
    "In what distant island country does the composer live?",
    "Which state is also the residence of the author?",
    "Which location is where the composer lives?",
    "The nominated composer lives where?",
    "Where does the nominated artist make their home?",
    "What team does the person shown in the photograph play on?",
    "Which football team does the player who won an award play for?",
    "Which team has the player on its roster?",
    "Who is the sports team that uses the stadium who the athlete plays for?",
    "Which club is the one that the player plays for?",
    "What sports team, founded in 1987, includes the player on its roster?",
    "Which sports team, established in 1923, does the player play for?",
])
def test_current_intent_covers_public_present_tense_variants(question):
    assert question_has_current_intent(question)


@pytest.mark.parametrize("question", [
    "Where in the region did the author live?",
    "Where does the author want to live?",
    "In what country does the author want to live?",
    "Which state does the author not live in?",
    "Where does the artist not make their home?",
    "Where would the artist like to live?",
    "Which sports team, founded in 1987, does the player play for in 2001?",
    "Which team does not have the player on its roster?",
])
def test_current_variants_do_not_authorize_past_negated_or_hypothetical_states(question):
    assert not question_has_current_intent(question)


@pytest.mark.parametrize("bounds", [("2011-01-01", "2011-12-31"), ("2011-01-01", "2011-01-01")])
def test_current_wording_cannot_replace_hidden_historical_reference_dates(bounds):
    from tot.planner.sql2linear_pipeline import _normalize_time_windows_for_question
    window, = _normalize_time_windows_for_question([
        ("?r", "test.roster", "test.roster.from", "test.roster.to", *bounds),
    ], "Which team currently has the player on its roster?")
    assert not window["pushdown"]
    assert window["value"][2:] == bounds


@pytest.mark.parametrize("snapshot,allowed", [("2017-06-01", True), ("2015-08-10", False), ("", False)])
def test_compiler_current_window_matches_the_selected_public_snapshot(snapshot, allowed):
    from tot.planner.sql2linear_pipeline import _normalize_time_windows_for_question
    window, = _normalize_time_windows_for_question([
        ("?r", "test.roster", "test.from", "test.to", "2017-06-01", "2017-06-01"),
    ], "Which team currently has the player on its roster?", dataset_snapshot_date=snapshot)
    assert window["pushdown"] is allowed


@pytest.mark.parametrize("datatype", ["xsd:string", "xsd:integer", "xsd:gYear", "rdf:langString", "type.text"])
def test_literal_classification_reuses_public_datatype_aliases(datatype):
    from tot.protocol.literals import public_datatype_family
    assert public_datatype_family(datatype) in {"numeric", "temporal", "text"}
    assert is_literal_datatype(datatype)
