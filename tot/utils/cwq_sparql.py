"""CWQ SPARQL compatibility helpers."""

from __future__ import annotations

import re

from tot.protocol.literals import (
    temporal_calendar_comparison_expr,
    temporal_calendar_equality_expr,
)


_XSD_DATETIME_CALL_RE = re.compile(
    r"\bxsd:datetime(?=\s*\()",
    flags=re.IGNORECASE,
)

_GROUNDED_LITERAL_TRIPLE_RE = re.compile(
    r"(?P<subject>\?[A-Za-z_][A-Za-z0-9_]*|ns:[A-Za-z0-9_.]+)"
    r"(?P<ws1>[ \t]+)"
    r"(?P<predicate>ns:[A-Za-z0-9_.]+)"
    r"(?P<ws2>[ \t]+)"
    r'"(?P<literal>(?:\\.|[^"\\])*)"'
    r"(?P<datatype>\s*\^\^\s*xsd:dateTime)?"
    r"\s*\.",
    flags=re.IGNORECASE,
)

_DATETIME_CAST_COMPARISON_RE = re.compile(
    r"xsd:dateTime\s*\(\s*(?P<variable>\?[A-Za-z_][A-Za-z0-9_]*)\s*\)"
    r"\s*(?P<operator><=|>=|<|>)\s*"
    r'"(?P<literal>[+-]?\d{1,}(?:-\d{2}(?:-\d{2})?)?)"'
    r"\s*\^\^\s*xsd:dateTime",
    flags=re.IGNORECASE,
)

_DATETIME_VARIABLE_COMPARISON_RE = re.compile(
    r"(?P<variable>\?[A-Za-z_][A-Za-z0-9_]*)"
    r"\s*(?P<operator><=|>=|<|>)\s*"
    r'"(?P<literal>[+-]?\d{1,}(?:-\d{2}(?:-\d{2})?)?)"'
    r"\s*\^\^\s*xsd:dateTime",
    flags=re.IGNORECASE,
)

_NUMERIC_LITERAL_RE = re.compile(
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
)

_SELECT_DISTINCT_RE = re.compile(
    r"\bSELECT\s+DISTINCT\s+(?P<projection>.*?)\bWHERE\s*\{",
    flags=re.IGNORECASE | re.DOTALL,
)

_ORDER_BY_LIMIT_ONE_RE = re.compile(
    r"\s*(?P<order_by>ORDER\s+BY\s+.+?)\s+LIMIT\s+1\s*",
    flags=re.IGNORECASE | re.DOTALL,
)

_VARIABLE_RE = re.compile(r"\?[A-Za-z_][A-Za-z0-9_]*")


def _calendar_comparison(variable: str, operator: str, literal: str) -> str:
    """Compare temporal literals at the precision encoded by CWQ."""
    return temporal_calendar_comparison_expr(variable, operator, literal)


def _calendar_equality(variable: str, literal: str) -> str:
    """Compare one CWQ calendar literal at its declared precision."""
    return temporal_calendar_equality_expr(variable, literal)


def _numeric_equality(variable: str, literal: str) -> str:
    """Compare against the RDF numeric datatype stored by the snapshot.

    CWQ literals are untyped decimal strings.  Casting every stored value to
    double loses the original float32 semantics: for example the query value
    ``2225.872`` is stored as the equivalent xsd:float value
    ``2225.8720703125``.  Branch on the stored datatype so the comparison uses
    the same value space without introducing an arbitrary tolerance.
    """
    return (
        f"isLiteral({variable}) && ("
        f"(DATATYPE({variable}) = xsd:float && "
        f'xsd:float({variable}) = xsd:float("{literal}")) || '
        f"(DATATYPE({variable}) = xsd:double && "
        f'xsd:double({variable}) = xsd:double("{literal}")) || '
        f"(DATATYPE({variable}) != xsd:float && "
        f"DATATYPE({variable}) != xsd:double && "
        f'xsd:decimal({variable}) = xsd:decimal("{literal}"))'
        ")"
    )


def _matching_closing_brace(text: str, opening_index: int) -> int:
    """Return the closing brace for one SPARQL group, ignoring string braces."""
    depth = 0
    quote = ""
    escaped = False
    for index in range(opening_index, len(text)):
        char = text[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char in {'"', "'"}:
            quote = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
    return -1


def _rewrite_order_before_distinct_projection(sparql: str) -> str:
    """Preserve CWQ row-level superlative semantics on Virtuoso.

    CWQ emits ``SELECT DISTINCT ?x ... ORDER BY ?num LIMIT 1`` while ``?num``
    is not projected.  Virtuoso may choose one arbitrary ``?num`` per ``?x``
    before ordering, which changes the answer.  A narrow subquery rewrite
    performs ORDER/LIMIT while the sort variable is still present and only
    then projects the answer variable.  Queries outside this exact template
    are left untouched.
    """
    match = _SELECT_DISTINCT_RE.search(sparql)
    if match is None:
        return sparql
    projection = match.group("projection").strip()
    projected_vars = _VARIABLE_RE.findall(projection)
    if not projected_vars:
        return sparql
    if _VARIABLE_RE.sub("", projection).strip():
        return sparql

    opening_index = match.end() - 1
    closing_index = _matching_closing_brace(sparql, opening_index)
    if closing_index < 0:
        return sparql
    suffix_match = _ORDER_BY_LIMIT_ONE_RE.fullmatch(sparql[closing_index + 1 :])
    if suffix_match is None:
        return sparql
    order_by = suffix_match.group("order_by").strip()
    order_vars = _VARIABLE_RE.findall(order_by)
    hidden_order_vars = [
        variable
        for variable in dict.fromkeys(order_vars)
        if variable not in projected_vars
    ]
    if not hidden_order_vars:
        return sparql

    prefix = sparql[: match.start()]
    body = sparql[opening_index + 1 : closing_index].strip()
    inner_projection = " ".join(projected_vars + hidden_order_vars)
    return (
        f"{prefix}SELECT DISTINCT {projection}\n"
        "WHERE {\n"
        "  {\n"
        f"    SELECT {inner_projection}\n"
        "    WHERE {\n"
        f"{body}\n"
        "    }\n"
        f"    {order_by}\n"
        "    LIMIT 1\n"
        "  }\n"
        "}"
    )


def normalize_cwq_sparql_for_virtuoso(sparql: str) -> str:
    """Normalize CWQ function spellings that Virtuoso treats case-sensitively."""
    return _XSD_DATETIME_CALL_RE.sub("xsd:dateTime", str(sparql or ""))


def normalize_webqsp_sparql_for_denotation_parity(sparql: str) -> str:
    """Normalize only the evaluator semantics shared by WebQSP and CWQ."""
    normalized = normalize_cwq_sparql_for_virtuoso(sparql)
    return _rewrite_order_before_distinct_projection(normalized)


def normalize_cwq_sparql_for_denotation_parity(sparql: str) -> str:
    """Adapt CWQ gold literals to the typed Freebase snapshot for auditing.

    CWQ gold queries encode grounded numbers as plain RDF strings and dates as
    ``xsd:dateTime``.  The frozen dump stores those values as typed numeric
    literals and ``xsd:date``/``xsd:gYear`` values with timezone suffixes.
    Exact RDF-term equality therefore returns an empty denotation even though
    the lexical value is present.  This rewrite is used only by the offline
    three-way parity gate; it does not affect online agent execution.
    """
    normalized = normalize_cwq_sparql_for_virtuoso(sparql)
    literal_index = 0

    def replace_grounded_literal(match: re.Match[str]) -> str:
        nonlocal literal_index
        subject = match.group("subject")
        predicate = match.group("predicate")
        literal = match.group("literal")
        datatype = match.group("datatype")
        if not datatype and not _NUMERIC_LITERAL_RE.fullmatch(literal):
            return match.group(0)
        variable = f"?__cwq_parity_literal_{literal_index}"
        literal_index += 1
        triple = f"{subject} {predicate} {variable} ."
        if datatype:
            condition = _calendar_equality(variable, literal)
        else:
            condition = _numeric_equality(variable, literal)
        return f"{triple} FILTER({condition}) ."

    normalized = _GROUNDED_LITERAL_TRIPLE_RE.sub(
        replace_grounded_literal,
        normalized,
    )

    def replace_temporal_comparison(match: re.Match[str]) -> str:
        return _calendar_comparison(
            match.group("variable"),
            match.group("operator"),
            match.group("literal"),
        )

    normalized = _DATETIME_CAST_COMPARISON_RE.sub(
        replace_temporal_comparison,
        normalized,
    )
    normalized = _DATETIME_VARIABLE_COMPARISON_RE.sub(
        replace_temporal_comparison,
        normalized,
    )
    return _rewrite_order_before_distinct_projection(normalized)
