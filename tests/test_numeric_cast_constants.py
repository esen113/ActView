from decimal import Decimal
import pytest

from tot.protocol.literals import cast_numeric_literal


@pytest.mark.parametrize("value,source,target,expected", [
    ("007", "xsd:string", "xsd:integer", Decimal(7)),
    ("  -17  ", "xsd:string", "xsd:integer", Decimal(-17)),
    ("-17.89", "xsd:decimal", "xsd:integer", Decimal(-17)),
    ("1.5", "xsd:string", "xsd:integer", None),
    ("1,500", "xsd:string", "xsd:integer", None),
    ("1e3", "xsd:string", "xsd:decimal", None),
    ("INF", "xsd:double", "xsd:integer", None),
    ("true", "xsd:boolean", "xsd:integer", Decimal(1)),
    ("123", "entity_reference", "xsd:integer", None),
    ("123", "rdf:langString", "xsd:integer", None),
    ("123", "m.printing", "xsd:integer", None),
    ("16777217", "xsd:string", "xsd:float", Decimal(16777216)),
    ("16777217", "xsd:string", "xsd:double", Decimal(16777217)),
])
def test_authored_numeric_constant_parsing(value, source, target, expected):
    assert cast_numeric_literal(value, source, target) == expected
