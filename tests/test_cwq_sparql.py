from tot.utils.cwq_sparql import (
    normalize_cwq_sparql_for_denotation_parity,
    normalize_cwq_sparql_for_virtuoso,
    normalize_webqsp_sparql_for_denotation_parity,
)


def test_normalize_cwq_datetime_function_for_virtuoso():
    query = (
        'FILTER(xsd:datetime(?start) <= "2010-12-31"^^xsd:dateTime) '
        'FILTER(XSD:DATETIME (?end) >= "2010-01-01"^^xsd:dateTime)'
    )

    normalized = normalize_cwq_sparql_for_virtuoso(query)

    assert "xsd:dateTime(?start)" in normalized
    assert "xsd:dateTime (?end)" in normalized
    assert normalized.count("^^xsd:dateTime") == 2


def test_normalize_cwq_sparql_leaves_non_function_datatypes_unchanged():
    query = 'BIND("2010-01-01"^^xsd:dateTime AS ?date)'

    assert normalize_cwq_sparql_for_virtuoso(query) == query


def test_denotation_parity_rewrites_grounded_date_literal():
    query = (
        '?x ns:government.politician.government_positions_held ?c . '
        '?c ns:government.government_position_held.from '
        '"1943-03-20"^^xsd:dateTime .'
    )

    normalized = normalize_cwq_sparql_for_denotation_parity(query)

    assert '?c ns:government.government_position_held.from ?__cwq_parity_literal_0 .' in normalized
    assert 'SUBSTR(STR(?__cwq_parity_literal_0), 1, 10) = "1943-03-20"' in normalized


def test_denotation_parity_rewrites_grounded_numeric_literal():
    query = '?x ns:tv.tv_series_episode.season_number "0" .'

    normalized = normalize_cwq_sparql_for_denotation_parity(query)

    assert '?x ns:tv.tv_series_episode.season_number ?__cwq_parity_literal_0 .' in normalized
    assert 'DATATYPE(?__cwq_parity_literal_0) = xsd:float' in normalized
    assert 'xsd:float(?__cwq_parity_literal_0) = xsd:float("0")' in normalized
    assert 'xsd:decimal(?__cwq_parity_literal_0) = xsd:decimal("0")' in normalized


def test_denotation_parity_compares_calendar_date_without_timezone_shift():
    query = 'FILTER (?num > "2009-01-02"^^xsd:dateTime) .'

    normalized = normalize_cwq_sparql_for_denotation_parity(query)

    assert 'SUBSTR(STR(?num), 1, 10) > "2009-01-02"' in normalized


def test_denotation_parity_does_not_relax_plain_string_term_equality():
    query = '?x ns:type.object.name "Example" .'

    assert normalize_cwq_sparql_for_denotation_parity(query) == query


def test_denotation_parity_orders_before_distinct_projection():
    query = """PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT DISTINCT ?x
WHERE {
  ?x ns:government.politician.government_positions_held ?c .
  ?c ns:government.government_position_held.from ?num .
}
ORDER BY DESC(xsd:dateTime(?num)) LIMIT 1"""

    normalized = normalize_cwq_sparql_for_denotation_parity(query)

    assert "SELECT DISTINCT ?x" in normalized
    assert "SELECT ?x ?num" in normalized
    assert "ORDER BY DESC(xsd:dateTime(?num))" in normalized
    assert normalized.count("LIMIT 1") == 1


def test_denotation_parity_does_not_rewrite_ordered_projected_key():
    query = """SELECT DISTINCT ?x ?num
WHERE { ?x ?p ?num . }
ORDER BY ?num LIMIT 1"""

    assert normalize_cwq_sparql_for_denotation_parity(query) == query


def test_denotation_parity_superlative_rewrite_is_idempotent():
    query = """SELECT DISTINCT ?x
WHERE { ?x ?p ?num . }
ORDER BY ?num LIMIT 1"""

    once = normalize_cwq_sparql_for_denotation_parity(query)

    assert normalize_cwq_sparql_for_denotation_parity(once) == once


def test_webqsp_denotation_parity_rewrites_hidden_order_key_only():
    query = """SELECT DISTINCT ?x
WHERE { ?team ?p ?x . ?team ?from ?date . }
ORDER BY DESC(xsd:datetime(?date)) LIMIT 1"""

    normalized = normalize_webqsp_sparql_for_denotation_parity(query)

    assert "SELECT ?x ?date" in normalized
    assert "xsd:dateTime(?date)" in normalized
    assert "?__cwq_parity_literal_" not in normalized
