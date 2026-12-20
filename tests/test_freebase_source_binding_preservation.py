"""Source constraints, not relation-name rewrites, own endpoint exclusion."""
import pytest
from rdflib import Namespace

from tests.test_freebase_path_comparison import backend
from tot.planner.sql2linear_pipeline import compile_query


@pytest.mark.parametrize("explicit_inequality,expected", [(True, ["m.a", "m.b"]), (False, ["m.a", "m.b", "m.c"])])
@pytest.mark.parametrize("union_categories", [False, True])
def test_adjoining_two_source_nodes_keep_their_corresponding_witness(backend, explicit_inequality, expected, union_categories):
    ns = Namespace("http://rdf.freebase.com/ns/")
    language = "location.country.official_language"
    first = "location.location.adjoin_s"
    second = "location.adjoining_relationship.adjoins"
    types = {language: "language.human_language", first: "location.adjoining_relationship", second: "location.location"}
    backend.property_range_map.update(types)
    for player, edge in (("m.a", "m.shared"), ("m.b", "m.shared"), ("m.c", "m.solo")):
        backend.rdf_store.add((ns[player], ns[language], ns["m.lang"]))
        backend.rdf_store.add((ns[player], ns[first], ns[edge]))
        backend.rdf_store.add((ns[edge], ns[second], ns[player]))
        backend.rdf_store.add((ns[player], ns["common.topic.notable_types"], ns["m.sea" if player == "m.b" else "m.country"]))
    category_constraint = ("{{ ?x ns:common.topic.notable_types ns:m.country } UNION "
                           "{ ?x ns:common.topic.notable_types ns:m.sea }}") if union_categories else ""
    query = f"""PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?x WHERE {{
          ?c ns:{language} ns:m.lang . ?c ns:{first} ?y . ?y ns:{second} ?x .
          {'FILTER(?x != ?c)' if explicit_inequality else ''}
          {category_constraint}
        }}"""
    out = compile_query(sparql=query, property_range_resolver=types.get)
    assert out.status == "executable", out.validation_issues
    assert not any(step.op == "DIFF" for step in out.L3b_visible_steps)
    assert sum(step.op == "COMPARE" for step in out.L3b_visible_steps) == int(explicit_inequality)
    if explicit_inequality:
        record, = [record for record in out.constraint_records if record["lowering_kind"] == "node_binding_comparison"]
        assert record["status"] == "lowered"
        if union_categories:
            ops = [step.op for step in out.L3b_visible_steps]
            assert ops.index("COMPARE") < ops.index("UNION") < ops.index("INTERSECT")
    handles = {}
    for step in out.L3b_visible_steps:
        if step.op == "RETRIEVE":
            expr = {"op": "ids", "ids": [step.args["mid"]]}
        elif step.op == "HOP":
            expr = {"op": "hop", "src_expr": handles[step.requires[0]]["backend_expr"],
                    "rel": step.args["pred"], "reverse": step.args["direction"] == "rev"}
        elif step.op == "COMPARE":
            result = backend.execute_typed_action("Compare", step.args, input_handles={"by_id": handles})
            assert result["status"] == "ok", result
            expr = result["backend_expr"]
        elif step.op in {"UNION", "INTERSECT"}:
            expr = {"op": step.op.lower(), "inputs": [handles[ref]["backend_expr"] for ref in step.requires]}
        elif step.op == "NODE_FEATURE":
            break
        else:
            pytest.fail(f"Unexpected action in source fixture: {step.op}")
        handles[step.produces] = {"backend_expr": expr, "requires": step.requires, "handle_kind": "entity_set"}
    actual = backend.materialize_backend_expr(expr)
    reference = sorted(str(row[0]).removeprefix(str(ns)) for row in backend.rdf_store.query(query))
    assert actual["members"] == reference == expected
