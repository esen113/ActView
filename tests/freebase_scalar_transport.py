"""RDFLib transport stand-in for engine scalar serialization in unit tests.

This is not Virtuoso's binary format and is never used by production. Real
engine probes separately cover actual serialization and numeric semantics.
"""
import pytest
from rdflib import Literal, URIRef
from rdflib.plugins.sparql.operators import register_custom_function, unregister_custom_function
from rdflib.util import from_n3


@pytest.fixture(autouse=True)
def scalar_transport_functions():
    functions = {
        "serialize": lambda value: Literal(value.n3()),
        "bin2hex": lambda value: Literal(str(value).encode("utf-8").hex()),
        "hex2bin": lambda value: Literal(bytes.fromhex(str(value)).decode("utf-8")),
        "deserialize": lambda value: from_n3(str(value)),
        # RDFLib has complete literals and no RDF_OBJ references; detachment
        # is identity here. Real probes cover actual Virtuoso box detachment.
        "is_rdf_box": lambda value: Literal(1),
        "__rdf_long_of_obj": lambda value: value,
        "rdf_box_data": lambda value, complete: value,
        "rdf_box_type": lambda value: Literal(0),
        "rdf_box_lang": lambda value: Literal(0),
        "rdf_box": lambda value, datatype, language, identifier, complete: value,
    }
    for name, function in functions.items():
        register_custom_function(URIRef("bif:" + name), function)
    yield
    for name, function in functions.items():
        unregister_custom_function(URIRef("bif:" + name), function)
