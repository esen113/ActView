"""Native metadata optimization is offline, complete and fail-closed."""
from types import SimpleNamespace

import pyodbc
import pytest

from tot.agent.fb_graph_funcs import FBGraphFuncs


def backend(responses, messages=()):
    class Cursor:
        def __init__(self):
            self.calls = []
            self.messages = ()
            self.closed = False

        def execute(self, sql, *params):
            self.calls.append((sql, params))
            response = responses[len(self.calls) - 1]
            if isinstance(response, Exception):
                raise response
            self.response = response
            self.messages = messages if len(self.calls) == 2 else ()

        def fetchmany(self, limit):
            return self.response[:limit]

        def close(self):
            self.closed = True

    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    cursor = Cursor()
    graph._conn = SimpleNamespace(cursor=lambda: cursor)
    return graph, cursor


def test_only_distinct_type_metadata_leaves_server_and_engine_resolves_codes():
    graph, cursor = backend([
        [('SELECT O AS "object" FROM engine_compiled_scope',)],
        [(777, 888, ''), (257, 257, 'http://www.w3.org/2001/XMLSchema#date')],
        [(None, 'en')],  # SPARQL 1.0 Virtuoso has unbound DATATYPE for lang literals.
    ])
    values, digest = graph._schema_physical_literal_datatypes("test.field", 20)
    assert values == ['http://www.w3.org/1999/02/22-rdf-syntax-ns#langString',
                      'http://www.w3.org/2001/XMLSchema#date']
    assert len(digest) == 64 and cursor.closed
    compile_sql, (source,) = cursor.calls[0]
    assert compile_sql == 'SELECT sparql_to_sql_text(?)'
    assert 'DEFINE output:valmode "AUTO"' in source
    assert 'fb:test.field' in source and 'FILTER(isLiteral(?object))' in source
    assert 'LIMIT' not in source  # No untyped or later lexical value is omitted.
    profile_sql, params = cursor.calls[1]
    assert 'DISTINCT TOP 21' in profile_sql and 'engine_compiled_scope' in profile_sql
    assert not params and '__ro2sq' not in profile_sql
    assert cursor.calls[2][1] == (777, 888)  # No Python datatype-code mapping.


@pytest.mark.parametrize('response', [[], [(None,)], [('sql', 'unexpected')]])
def test_bad_compiler_response_is_rejected(response):
    graph, cursor = backend([response])
    with pytest.raises(ValueError, match='response_invalid'):
        graph._schema_physical_literal_datatypes('test.field', 20)
    assert cursor.closed


@pytest.mark.parametrize('profiles', [[(None, 257, '')], [(257, 257, None)], [(257,)]])
def test_bad_metadata_profile_is_rejected(profiles):
    graph, cursor = backend([[('sql',)], profiles])
    with pytest.raises(ValueError, match='response_invalid'):
        graph._schema_physical_literal_datatypes('test.field', 20)
    assert cursor.closed


def test_overflow_does_not_interpret_a_partial_type_set():
    graph, cursor = backend([[('sql',)], [(257, 257, 'urn:a'), (257, 257, 'urn:b')]])
    with pytest.raises(ValueError, match='inventory_overflow'):
        graph._schema_physical_literal_datatypes('test.field', 1)
    assert cursor.closed and len(cursor.calls) == 2


@pytest.mark.parametrize('state,exception', [('S1TAT', TimeoutError), ('HYT00', TimeoutError),
                                           ('08001', pyodbc.Error)])
def test_transport_errors_are_not_complete_results(state, exception):
    graph, cursor = backend([[('sql',)], pyodbc.Error(state, 'backend error')])
    with pytest.raises(exception):
        graph._schema_physical_literal_datatypes('test.field', 20)
    assert cursor.closed


def test_incomplete_driver_warning_is_rejected_even_if_rows_are_returned():
    graph, cursor = backend([[('sql',)], [(257, 257, 'urn:a')]], [('S1TAT', 'partial')])
    with pytest.raises(TimeoutError):
        graph._schema_physical_literal_datatypes('test.field', 20)
    assert cursor.closed


def test_unrecognized_driver_warning_is_not_retried_as_a_timeout():
    graph, _ = backend([[('sql',)], []], [('01000', 'unknown warning')])
    with pytest.raises(ValueError, match='driver_warning'):
        graph._schema_physical_literal_datatypes('test.field', 20)


def test_native_type_projection_order_is_deterministic():
    first, _ = backend([[('sql',)], [(4, 8, ''), (3, 7, '')],
                        [('urn:a', '')], [('urn:b', '')]])
    second, _ = backend([[('sql',)], [(3, 7, ''), (4, 8, '')],
                         [('urn:a', '')], [('urn:b', '')]])
    assert first._schema_physical_literal_datatypes('test.field', 20) == (
        second._schema_physical_literal_datatypes('test.field', 20))
