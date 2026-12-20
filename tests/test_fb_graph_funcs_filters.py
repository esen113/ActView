import re
import sys
import types
import pytest

if "numpy" not in sys.modules:
    sys.modules["numpy"] = types.SimpleNamespace(
        ndarray=object,
        asarray=lambda value, **kwargs: value,
        load=lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("numpy.load unavailable in unit stub")),
    )

from tot.agent.GraphAgent import GraphAgent
from tot.agent.fb_graph_funcs import (
    FBGraphFuncs,
    _SparqlTimeoutError,
    _op_compare,
)
from tests.test_schema_provider_inputs import FreebaseSchemaFixture


def _build_gfunc():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g.enable_filter_icontains_fallback = False
    g._lookup_mid_by_label = lambda label: None
    g._get_node_data = lambda nid: {}
    g._ensure_feature = lambda nid, pred: None
    return g


def _build_graph_agent(gfunc):
    ag = GraphAgent.__new__(GraphAgent)
    ag.gfunc = gfunc
    ag.detector = None
    ag.set_id_hybrid = True
    ag.stage_mgr = None
    ag.SET_PREVIEW_LIMIT = 5
    ag.executed_actions = set()
    ag._last_action_meta = None
    ag._phase = "action"
    ag._last_action_json = ""
    ag._sig2pretty = {}
    ag._label_cache = {}
    ag._label_reverse = {}
    ag._members_of_set = lambda sets_meta, name: list((sets_meta.get(name) or {}).get("members") or [])
    ag._first_ids = lambda members: []
    ag._ensure_filter_attr_exposed = lambda *args, **kwargs: []
    ag._summarize_set_action = (
        lambda fn, args_local, fallback=None, st=None: (fn, None)
    )
    ag._sample_member_lines = lambda members, attr_hint=None: []
    ag._preview_members = lambda members, limit, record_evidence=False: ("", 0)
    ag._render_set_op_member_details = lambda members, **kwargs: []
    ag._compose_observation = lambda st, fallback_lines=None: "\n".join(fallback_lines or [])
    ag._persist_auto_set_meta = lambda st, meta: st.setdefault("_persisted_meta", []).append(dict(meta))

    def _normalize_members(members):
        if members is None:
            return []
        if isinstance(members, list):
            return members
        if isinstance(members, tuple):
            return list(members)
        if isinstance(members, set):
            return list(members)
        return [members]

    ag._normalize_members = _normalize_members
    return ag


def test_complete_intersection_reuses_members_and_preserves_preview_budget(monkeypatch):
    graph = _build_gfunc()
    graph._sparql_rows = lambda query: pytest.fail("complete intersection must not query")
    agent = _build_graph_agent(graph)
    agent._resolve_set_ref_internal = lambda state, ref: ref
    state = {"sets_meta": {key: {
        "handle_kind": "entity_set", "members": ["m.b", "m.a"], "exact_size": 2,
        "members_limited": False, "backend_expr_exec": {"status": "ok"},
        "backend_expr": {"op": "ids", "ids": ["m.b", "m.a"]},
    } for key in ("S0", "S1")}}
    full = agent._execute_backend_expr_setop("Intersect", {}, state, ["S0", "S1"])
    assert full["status"] == "ok" and full["members"] == ["m.a", "m.b"]
    assert not full["members_limited"] and full["debug"]["query_count"] == 0
    assert full["backend_expr"] == {"op": "intersect", "inputs": [
        state["sets_meta"][key]["backend_expr"] for key in ("S0", "S1")]}
    monkeypatch.setenv("FB_BACKEND_EXPR_SAMPLE_LIMIT", "1")
    limited = agent._execute_backend_expr_setop("Intersect", {}, state, ["S0", "S1"])
    assert limited["members"] == ["m.a"] and limited["members_limited"]
    assert limited["backend_expr"] == full["backend_expr"]
    state["sets_meta"]["S0"].update(members=[], exact_size=0, backend_expr={"op": "ids", "ids": []})
    empty = agent._execute_backend_expr_setop("Intersect", {}, state, ["S0", "S1"])
    assert empty["status"] == "empty" and empty["members"] == [] and not empty["members_limited"]


def test_partial_intersection_executes_full_expression_instead_of_preview():
    graph = _build_gfunc()
    queries = []
    graph._sparql_rows = lambda query: queries.append(query) or [("http://rdf.freebase.com/ns/m.b",)]
    graph.set_intersect = lambda *args: pytest.fail("partial input must not intersect previews")
    agent = _build_graph_agent(graph)
    agent._resolve_set_ref_internal = lambda state, ref: ref
    state = {"sets_meta": {
        "S0": {"handle_kind": "entity_set", "members": ["m.a"], "exact_size": None,
               "members_limited": True, "backend_expr": {"op": "ids", "ids": ["m.a", "m.b"]}},
        "S1": {"handle_kind": "entity_set", "members": ["m.b"], "exact_size": 1,
               "members_limited": False, "backend_expr": {"op": "ids", "ids": ["m.b"]}},
    }}
    result = agent._execute_backend_expr_setop("Intersect", {}, state, ["S0", "S1"])
    assert result["status"] == "ok" and result["members"] == ["m.b"]
    assert len(queries) == 1 and "fb:m.a fb:m.b" in queries[0]


def test_nonentity_intersection_retains_original_executor_fallback():
    graph = _build_gfunc()
    calls = []
    graph.execute_setop_expr = lambda *args, **kwargs: calls.append((args, kwargs)) or {
        "status": "unsupported", "reason": "existing_nonentity_behavior", "members": [],
    }
    graph.set_intersect = lambda *args: pytest.fail("nonentity input must retain its backend")
    agent = _build_graph_agent(graph)
    agent._resolve_set_ref_internal = lambda state, ref: ref
    state = {"sets_meta": {key: {"handle_kind": "value_set", "members": ["value"],
                                "backend_expr": {"op": "snapshot", "kind": "value_set", "items": ["value"]}}
                          for key in ("S0", "S1")}}
    result = agent._execute_backend_expr_setop("Intersect", {}, state, ["S0", "S1"])
    assert result["reason"] == "existing_nonentity_behavior" and len(calls) == 1


def test_local_intersection_keeps_ranked_ancestor_witnesses_for_same_path_compare():
    rdf = pytest.importorskip("rdflib")
    store = rdf.Graph()
    ns = rdf.Namespace("http://rdf.freebase.com/ns/")
    for player, event in (("m.a", "m.shared"), ("m.b", "m.shared"), ("m.c", "m.solo")):
        store.add((ns[player], ns["test.play"], ns[event]))
    graph = _build_gfunc()
    graph.reverse_map = {}
    queries = []
    graph._sparql_rows = lambda query: queries.append(query) or [
        tuple(str(cell) for cell in row) for row in store.query(query)]
    agent = _build_graph_agent(graph)
    agent._resolve_set_ref_internal = lambda state, ref: ref
    members = ["m.a", "m.b", "m.c"]
    source = {"op": "ids", "ids": members}
    event = {"op": "hop", "src_expr": source, "rel": "test.play", "reverse": False}
    answer = {"op": "hop", "src_expr": event, "rel": "test.play", "reverse": True}
    ranked = {"op": "topk", "input": answer, "k": 3}
    handles = {key: {"backend_expr": expr, "requires": requires, "handle_kind": "entity_set"}
               for key, expr, requires in (("S0", source, []), ("S1", event, ["S0"]),
                   ("S2", answer, ["S1"]), ("S3", ranked, ["S2"]), ("S4", source, []))}
    for key in ("S3", "S4"):
        handles[key].update(members=members, exact_size=3, members_limited=False,
                            backend_expr_exec={"status": "ok"})
    result = agent._execute_backend_expr_setop("Intersect", {}, {"sets_meta": handles}, ["S3", "S4"])
    assert result["members"] == members and not queries
    assert result["backend_expr"]["inputs"][0] == ranked
    assert result["debug"]["input_expr_ops"] == ["topk", "ids"]
    handles["S5"] = {"backend_expr": result["backend_expr"], "requires": ["S3", "S4"]}
    compared = graph.execute_typed_action("Compare", {
        "from_set": "S5", "mode": "same_path", "op": "!=", "left_path": ["S5"],
        "right_path": ["S5", "S3", "S2", "S1", "S0"],
    }, input_handles={"by_id": handles})
    assert compared["status"] == "ok" and compared["items"] == ["m.a", "m.b"]
    assert len(queries) == 1


class _FailingOdbcCursor:
    def execute(self, _query):
        raise RuntimeError("odbc failed")


class _HttpResponse:
    def __init__(self, *, sql_state="", status=200, payload=None):
        self.status_code = status
        self.headers = {"X-SQL-State": sql_state} if sql_state else {}
        self._payload = payload or {"head": {"vars": []}, "results": {"bindings": []}}

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _HttpClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


def test_temporal_equality_matches_fine_grain_data_to_coarse_query():
    assert _op_compare("2000-01-01 00:00:00", "==", "2000") is True
    assert _op_compare("2000-05", "==", "2000") is True


def test_exact_filter_does_not_implicitly_fallback_to_icontains():
    g = _build_gfunc()
    g._get_node_data = lambda _nid: {"features": {"name": ["New York"]}}

    assert g.filter_value(["m.1"], "name", "==", "York") == set()


def test_icontains_remains_an_explicit_filter_operator():
    g = _build_gfunc()
    g._get_node_data = lambda _nid: {"features": {"name": ["New York"]}}

    assert g.filter_value(["m.1"], "name", "icontains", "York") == {"m.1"}


@pytest.mark.parametrize("route", ["http", "fallback"])
@pytest.mark.parametrize("status,sql_state", [(200, "S1TAT"), (206, "")])
def test_http_disables_anytime_and_rejects_partial_results(route, status, sql_state):
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g._cur = _FailingOdbcCursor()
    g.sparql_url = "http://example.test/sparql"
    g._http_timeout = 7
    g._http_max_retry = 0
    g._http = _HttpClient(_HttpResponse(sql_state=sql_state, status=status))
    g._build_http_session = lambda: g._http
    g._reset_http_session = lambda: None

    try:
        execute = g.sparql_rows_http if route == "http" else g._sparql_rows
        execute("SELECT * WHERE { ?s ?p ?o }")
    except _SparqlTimeoutError:
        pass
    else:
        raise AssertionError("partial Virtuoso result must not be accepted")

    _url, kwargs = g._http.calls[0]
    assert kwargs["data"]["timeout"] == "0"
    assert kwargs["timeout"] == (7, 7)


@pytest.mark.parametrize("route", ["http", "fallback"])
@pytest.mark.parametrize("endpoint,expected_named", [
    ("http://example.test/sparql", None),
    ("http://example.test/sparql?default-graph-uri=urn:public", "urn:tot:retrieval:v1:members"),
    ("http://example.test/sparql?default-graph-uri=urn:public&named-graph-uri=urn:retained", "urn:tot:retrieval:v1:members"),
    ("http://example.test/sparql?named-graph-uri=urn%3Atot%3Aretrieval%3Av1%3Amembers", None),
])
def test_http_private_scope_preserves_protocol_dataset_and_client_deadline(route, endpoint, expected_named):
    from tot.agent.virtuoso_retrieval_membership import MAP_IRI
    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    graph._cur = _FailingOdbcCursor()
    graph.sparql_url = endpoint
    graph._http_timeout = 7
    graph._http_max_retry = 0
    client = _HttpClient(_HttpResponse())
    graph._http = client
    graph._build_http_session = lambda: client
    graph._reset_http_session = lambda: None
    query = f"SELECT ?member WHERE {{ QUAD MAP <{MAP_IRI}> {{ ?s ?p ?member }} }}"
    execute = graph.sparql_rows_http if route == "http" else graph._sparql_rows
    assert execute(query) == []
    assert len(client.calls) == 1
    url, request = client.calls[0]
    assert url == endpoint  # Keep every existing default/named graph constraint.
    assert request["data"].get("named-graph-uri") == expected_named
    assert request["data"]["query"].startswith("DEFINE input:storage ")
    assert request["data"]["timeout"] == "0"
    assert request["timeout"] == (7, 7)


def test_http_public_query_does_not_add_private_dataset_and_rejects_partial_header():
    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    graph.sparql_url = "http://example.test/sparql?default-graph-uri=urn:public"
    graph._http_timeout = 7
    graph._http_max_retry = 0
    client = _HttpClient(_HttpResponse(sql_state="S1TAT"))
    graph._build_http_session = lambda: client
    with pytest.raises(_SparqlTimeoutError):
        graph.sparql_rows_http("SELECT ?s WHERE { ?s ?p ?o }")
    assert "named-graph-uri" not in client.calls[0][1]["data"]


def test_temporal_equality_is_directional():
    assert _op_compare("2000", "==", "2000-01-01 00:00:00") is False
    assert _op_compare("2000", "!=", "2000-01-01 00:00:00") is True


def test_temporal_ordering_uses_interval_semantics():
    assert _op_compare("1947-01-01 00:00:00", ">", "1946") is True
    assert _op_compare("1946-06-01", ">", "1946") is False
    assert _op_compare("1935", "<", "1936") is True
    assert _op_compare("1936", "<", "1936") is False


def test_preferred_name_uses_exact_english_before_regional_variant():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g._node_cache = {}
    g._mid_to_label = {}
    g._label_to_mid = __import__("collections").defaultdict(set)
    g.rel_types = []
    g._node_triple_limit = 100

    def _rows(query):
        if 'FILTER(lang(?o) = "en")' in query:
            return [("The Party Starts Now!",)]
        return [
            (
                "http://rdf.freebase.com/ns/type.object.name",
                "The Party Stars Now!",
            )
        ]

    g._sparql_rows = _rows
    data = g._get_node_data("m.0130cpz4")
    assert data["features"]["name"] == ["The Party Starts Now!"]
    assert g.get_preferred_name("m.0130cpz4") == "The Party Starts Now!"


def test_freebase_inverse_property_is_a_visible_forward_alias():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g._list_pred_limit = 100
    g.reverse_map = {
        "american_football.football_player.position_s": "american_football.football_position.players",
        "american_football.football_position.players": "american_football.football_player.position_s",
    }

    def _rows(query):
        if "?s ?p fb:m.0bgv4g" in query:
            return [("http://rdf.freebase.com/ns/american_football.football_player.position_s",)]
        return []

    g._sparql_rows = _rows

    assert g.list_forward_relations("m.0bgv4g") == [
        "american_football.football_position.players"
    ]


def test_dataset_reverse_map_does_not_erase_freebase_inverse_ontology():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g.reverse_map = {
        "american_football.football_player.position_s": "american_football.football_position.players",
        "american_football.football_position.players": "american_football.football_player.position_s",
    }
    g._forward_rel_cache = {"m.cached": ["old"]}
    g._rel_counts_cache = {"m.cached": {"old": 1}}

    g.set_reverse_map({})

    assert g.reverse_map["american_football.football_player.position_s"] == (
        "american_football.football_position.players"
    )
    assert g._forward_rel_cache == {}
    assert g._rel_counts_cache == {}


def test_freebase_relation_counts_show_executable_inverse_alias():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g._list_pred_limit = 100
    g._rel_counts_cache = {}
    g.rel_types = []
    g.reverse_map = {
        "american_football.football_player.position_s": "american_football.football_position.players",
        "american_football.football_position.players": "american_football.football_player.position_s",
    }
    g._sparql_rows = lambda query: [
        (
            "http://rdf.freebase.com/ns/american_football.football_player.position_s",
            5,
        )
    ]

    assert g.list_relations_with_counts("m.0bgv4g") == {
        "american_football.football_player.position_s": 5,
        "american_football.football_position.players": 5,
    }


def test_backend_expr_catalog_respects_virtuoso_sorted_window_and_caches():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    queries = []
    g._backend_expr_where = lambda expr, var, ctx: (
        "VALUES ?x { fb:m.1 }"
    )
    g._sparql_rows = lambda query: queries.append(query) or [
        ("http://rdf.freebase.com/ns/topic_server.population_number", "field", "forward", "integer"),
        ("http://rdf.freebase.com/ns/type.object.name", "field", "forward", "string"),
        ("http://rdf.freebase.com/ns/people.person.parents", "relation", "forward", ""),
    ]

    expr = {"op": "ids", "ids": ["m.1"]}
    first = g.catalog_inventory_for_backend_expr(expr)
    second = g.catalog_inventory_for_backend_expr(expr)

    assert first == second
    assert first["status"] == "ok" and first["complete"]
    assert first["relations"] == [
            "people.person.parents",
            "topic_server.population_number",
            "type.object.name",
        ]
    assert first["predicate_kinds"] == {
            "people.person.parents": ["relation"],
            "topic_server.population_number": ["field"],
            "type.object.name": ["field"],
    }
    assert first["source"] == "freebase_explicit_members_schema"
    assert first["limited"] is False
    assert first["query_count"] == 1
    assert len(queries) == 1
    assert "LIMIT 10000" in queries[0]
    assert "50001" not in queries[0]
    assert "ORDER BY" not in queries[0]
    assert "isIRI(?__catalog_value)" in queries[0]


def test_backend_expr_catalog_fails_closed_when_backend_limit_is_reached():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g._backend_expr_where = lambda expr, var, ctx: (
        "VALUES ?x { fb:m.1 }"
    )
    g._sparql_rows = lambda query: [
        (f"http://rdf.freebase.com/ns/example.property_{index}", "relation", "forward", "")
        for index in range(10000)
    ]

    result = g.catalog_inventory_for_backend_expr(
        {"op": "ids", "ids": ["m.1"]}
    )

    assert result["status"] == "limited"
    assert result["limited"] is True
    assert result["complete"] is False
    assert len(result["relations"]) == 10000


def test_unknown_freebase_property_exact_filter_matches_literal_or_named_object():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g.property_range_map = {}
    g._backend_expr_output_type = lambda expr: ""

    where = g._backend_expr_where(
        {
            "op": "filter",
            "input": {"op": "ids", "ids": ["m.1"]},
            "attr": "media_common.netflix_title.netflix_genres",
            "filter_op": "==",
            "value": "Drama",
        }
    )

    assert "isLiteral" in where
    assert "fb:type.object.name" in where
    assert "UNION" in where


def test_declared_literal_and_object_ranges_select_one_exact_semantics():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g.property_range_map = {
        "example.literal": "type.text",
        "example.object": "people.person",
    }

    assert g._backend_filter_value_kind("example.literal", "Ada") == "literal"
    assert g._backend_filter_value_kind("example.object", "Ada") == "object"

    g.property_expected_type = lambda attr: "type.enumeration"
    assert g._backend_filter_value_kind("example.enumeration", "17071") == "literal"


def test_freebase_hop_queries_declared_inverse_fallback():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g.reverse_map = {
        "american_football.football_player.position_s": "american_football.football_position.players",
        "american_football.football_position.players": "american_football.football_player.position_s",
    }
    g._hop_limit = 100
    g._role_penetration = False
    g.roles = set()
    g._profile_emit = lambda *args, **kwargs: None
    queries = []

    def _rows(query):
        queries.append(query)
        return [("http://rdf.freebase.com/ns/m.03n69x",)]

    g._sparql_rows = _rows
    result = g.hop_k(
        ["m.0bgv4g"],
        "american_football.football_position.players",
    )

    assert result == {"m.03n69x"}
    assert "?s fb:american_football.football_position.players ?tgt" in queries[0]
    assert "?tgt fb:american_football.football_player.position_s ?s" in queries[0]


def test_backend_hop_expression_queries_declared_inverse_fallback():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g.reverse_map = {
        "american_football.football_player.position_s": "american_football.football_position.players",
        "american_football.football_position.players": "american_football.football_player.position_s",
    }

    where = g._backend_expr_where(
        {
            "op": "hop",
            "src_expr": {"op": "ids", "ids": ["m.0bgv4g"]},
            "rel": "american_football.football_position.players",
            "reverse": False,
        }
    )

    assert "fb:american_football.football_position.players" in where
    assert "fb:american_football.football_player.position_s" in where
    assert "UNION" in where


def test_backend_expr_groups_inverse_hops_inside_nested_intersect_and_diff():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g.reverse_map = {
        "language.human_language.main_country": "location.country.languages_spoken",
        "location.country.languages_spoken": "language.human_language.main_country",
    }

    hop = {
        "op": "hop",
        "src_expr": {"op": "ids", "ids": ["m.country"]},
        "rel": "location.country.languages_spoken",
        "reverse": False,
        "k": 1,
    }
    where = g._backend_expr_where(
        {
            "op": "diff",
            "inputs": [
                {
                    "op": "intersect",
                    "inputs": [
                        {"op": "ids", "ids": ["m.language"]},
                        hop,
                    ],
                },
                hop,
            ],
        }
    )

    grouped = re.findall(r"\{ \{ [^{}]+ \} UNION \{ [^{}]+ \} \}", where)
    assert len(grouped) == 2
    side_var = re.search(r"BIND\(1 AS (\?__be_diff_side_\d+)\)", where).group(1)
    assert where.count("SELECT DISTINCT ?x") == 2
    assert f"BIND(2 AS {side_var})" in where
    assert f"HAVING (MIN({side_var}) = 1 && MAX({side_var}) = 1)" in where
    assert "fb:location.country.languages_spoken" in where
    assert "fb:language.human_language.main_country" in where


def test_freebase_strict_hop_does_not_query_declared_inverse():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g.reverse_map = {
        "people.person.parents": "people.person.children",
        "people.person.children": "people.person.parents",
    }
    g._hop_limit = 100
    g._role_penetration = False
    g.roles = set()
    g._profile_emit = lambda *args, **kwargs: None
    queries = []
    g._sparql_rows = lambda query: queries.append(query) or []

    g.hop_k_strict(["m.child"], "people.person.parents")

    assert "fb:people.person.parents" in queries[0]
    assert "fb:people.person.children" not in queries[0]
    assert "UNION" not in queries[0]


def test_backend_strict_hop_expression_does_not_union_inverse():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g.reverse_map = {
        "people.person.parents": "people.person.children",
        "people.person.children": "people.person.parents",
    }

    where = g._backend_expr_where(
        {
            "op": "hop",
            "src_expr": {"op": "ids", "ids": ["m.child"]},
            "rel": "people.person.parents",
            "reverse": False,
            "strict_direction": True,
        }
    )

    assert "fb:people.person.parents" in where
    assert "fb:people.person.children" not in where
    assert "UNION" not in where


def test_numeric_equality_tolerance_only_absorbs_float_storage_noise():
    tolerance = FBGraphFuncs._backend_numeric_eq_tolerance("14.8")

    assert tolerance >= abs(14.800000190734 - 14.8)
    assert tolerance < abs(14.75 - 14.8)


def test_numeric_boundary_comparisons_treat_float_storage_noise_as_equality():
    g = FBGraphFuncs.__new__(FBGraphFuncs)

    predicates = {
        op: g._backend_numeric_compare_expr("?value", op, "2.2")
        for op in ("<=", ">=", "<", ">")
    }
    tolerance = g._backend_numeric_eq_tolerance("2.2")

    assert predicates["<="].endswith("<= 2.2000022")
    assert predicates[">="].endswith(">= 2.1999978")
    assert predicates["<"].endswith("< 2.1999978")
    assert predicates[">"].endswith("> 2.2000022")
    assert all("isNumeric(?value)" in predicate and "xsd:double" not in predicate for predicate in predicates.values())
    assert tolerance == 2.2e-6


def test_integer_boundary_comparisons_do_not_use_float_relative_tolerance():
    predicate = FBGraphFuncs._backend_numeric_compare_expr(
        "?value", ">", "062994004681"
    )

    assert predicate.endswith("> 62994004681")


def test_numeric_lte_backend_expression_uses_float_noise_tolerance():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g.property_range_map = {"base.exoplanetology.exoplanet.orbital_period": "type.float"}
    where = g._backend_expr_where(
        {
            "op": "filter",
            "input": {"op": "class", "type": "base.exoplanetology.exoplanet"},
            "attr": "base.exoplanetology.exoplanet.orbital_period",
            "filter_op": "<=",
            "value": 2.2,
        }
    )

    assert "isNumeric(" in where
    assert "<= 2.2000022" in where
    assert all(token not in where for token in ("REGEX(", "REPLACE(", "xsd:double(", "STR("))


@pytest.mark.parametrize("op", ["==", "!=", "<", "<=", ">", ">="])
def test_typed_integer_filter_is_exact_native_comparison_for_all_ops(op):
    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    graph.property_range_map = {"people.person.population": "type.int"}
    where = graph._backend_expr_where({
        "op": "filter", "input": {"op": "class", "type": "people.person"},
        "attr": "people.person.population", "filter_op": op, "value": "9007199254740993",
    })
    assert "9007199254740993" in where
    assert "isNumeric(" in where
    assert not any(token in where for token in ("REGEX(", "REPLACE(", "xsd:double(", "STR("))
    if op == "!=":
        assert "FILTER NOT EXISTS" in where


def _bounded_numeric_graph(rows):
    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    graph.property_range_map = {}
    graph.queries = []
    graph._sparql_rows = lambda query: graph.queries.append(query) or rows
    return graph


def test_unknown_numeric_type_uses_bounded_ids_without_global_lexical_cast():
    graph = _bounded_numeric_graph([])
    expression = {
        "op": "filter", "input": {"op": "class", "type": "people.person"},
        "attr": "people.person.population", "filter_op": ">", "value": "1000",
    }
    result = graph.materialize_backend_expr(expression)
    assert result["status"] == "empty" and result["complete"]
    assert not result["members"] and len(graph.queries) == 1
    assert "SELECT DISTINCT ?x" in graph.queries[0] and "LIMIT" in graph.queries[0]
    assert "population" not in graph.queries[0] and "xsd:double(" not in graph.queries[0]


def test_bounded_lexical_numeric_filter_reads_complete_values_and_normalizes_client_side():
    graph = _bounded_numeric_graph([
        ("http://rdf.freebase.com/ns/m.a", "1,200", "http://www.w3.org/2001/XMLSchema#string", 1),
        ("http://rdf.freebase.com/ns/m.b", "20%", "http://www.w3.org/2001/XMLSchema#string", 1),
        ("http://rdf.freebase.com/ns/m.c", "", "", 0),
    ])
    result = graph.materialize_backend_expr({
        "op": "filter", "input": {"op": "ids", "ids": ["m.a", "m.b", "m.c"]},
        "attr": "people.person.population", "filter_op": ">", "value": "1000",
    }, sample_limit=1)
    assert result["complete"] and result["members"] == ["m.a"]
    assert result["backend_expr"] == {"op": "ids", "ids": ["m.a"]}
    assert len(graph.queries) == 1
    assert all(token not in graph.queries[0] for token in ("REGEX(", "REPLACE(", "xsd:double", "ORDER BY"))


def test_explicit_lexical_storage_uses_bounded_path_even_when_ontology_declares_float():
    graph = _bounded_numeric_graph([("m.a", "2.20000004", "string", 1)])
    graph.property_range_map = {"people.person.measure": "type.float"}
    result = graph.materialize_backend_expr({
        "op": "filter", "input": {"op": "ids", "ids": ["m.a"]},
        "attr": "people.person.measure", "filter_op": "<=", "value": "2.2", "numeric_storage": "lexical",
    })
    assert result["complete"] and result["members"] == ["m.a"]


def test_bounded_numeric_inequality_is_anti_match_and_preserves_missing_semantics():
    graph = _bounded_numeric_graph([
        ("m.a", "2.2", "string", 1), ("m.a", "99", "string", 1),
        ("m.b", "", "", 0), ("m.c", "3", "string", 1),
    ])
    result = graph.filter_numeric_candidates(
        ["m.a", "m.b", "m.c"], member_ids_complete=True, attr="measure", op="!=", value="2.2",
    )
    assert result["complete"] and result["members"] == ["m.b", "m.c"]


@pytest.mark.parametrize("complete,limit,reason", [
    (False, 3, "numeric_filter_candidates_incomplete"),
    (True, 1, "numeric_filter_candidate_budget_exceeded"),
])
def test_bounded_numeric_refuses_partial_or_oversized_candidates_before_reading(complete, limit, reason):
    graph = _bounded_numeric_graph([])
    result = graph.filter_numeric_candidates(
        ["m.a", "m.b"], member_ids_complete=complete, attr="measure", op=">", value="2.2", candidate_limit=limit,
    )
    assert result["status"] == "incomplete" and result["reason"] == reason
    assert not result["complete"] and result["members"] == [] and result["members_limited"]
    assert graph.queries == []


def test_bounded_numeric_discards_all_partial_rows_on_budget_exceeded():
    graph = _bounded_numeric_graph([("m.a", "10", "string", 1), ("m.a", "20", "string", 1)])
    result = graph.filter_numeric_candidates(
        ["m.a"], member_ids_complete=True, attr="measure", op=">", value="2.2", value_row_limit=1,
    )
    assert result["status"] == "incomplete" and result["reason"] == "numeric_filter_value_budget_exceeded"
    assert not result["complete"] and result["members"] == []
    assert "LIMIT 2" in graph.queries[0]


def test_bounded_feature_reader_distinguishes_complete_empty_from_missing_rows():
    graph = _bounded_numeric_graph([("m.a", "", "", 0)])
    receipt = graph.read_feature_values({"op": "ids", "ids": ["m.a"]}, "measure", member_ids_complete=True)
    assert receipt["status"] == "empty" and receipt["complete"] and receipt["values"] == []
    graph = _bounded_numeric_graph([])
    receipt = graph.read_feature_values({"op": "ids", "ids": ["m.a"]}, "measure", member_ids_complete=True)
    assert not receipt["complete"] and receipt["reason"] == "feature_read_member_coverage_incomplete"


def test_bounded_numeric_positive_missing_policy_does_not_treat_invalid_literal_as_missing():
    graph = _bounded_numeric_graph([
        ("m.a", "", "", 0), ("m.b", "not numeric", "string", 1), ("m.c", "3", "string", 1),
    ])
    result = graph.filter_numeric_candidates(
        ["m.a", "m.b", "m.c"], member_ids_complete=True, attr="measure", op=">", value="2.2", missing_policy="include",
    )
    assert result["complete"] and result["members"] == ["m.a", "m.c"]


def test_bounded_feature_reader_preserves_public_name_language_policy():
    graph = _bounded_numeric_graph([("m.a", "Alice", "string", 1)])
    graph.read_feature_values({"op": "ids", "ids": ["m.a"]}, "name", member_ids_complete=True)
    assert "fb:type.object.name" in graph.queries[0]
    assert "LANGMATCHES(LANG(?__feature_raw), 'en')" in graph.queries[0]


def test_bounded_feature_reader_does_not_guess_text_for_missing_datatype():
    graph = _bounded_numeric_graph([("m.a", "unknown", None, 1)])
    result = graph.read_feature_values({"op": "ids", "ids": ["m.a"]}, "name", member_ids_complete=True)
    assert not result["complete"] and result["values"] == []
    assert result["reason"] == "feature_read_datatype_missing"


def test_bounded_feature_reader_executes_known_language_plain_and_numeric_datatypes():
    rdf = pytest.importorskip("rdflib")
    store = rdf.Graph()
    ns = rdf.Namespace("http://rdf.freebase.com/ns/")
    for literal in (rdf.Literal("English", lang="en"), rdf.Literal("Other", lang="fr"), rdf.Literal("Plain")):
        store.add((ns["m.a"], ns["type.object.name"], literal))
    store.add((ns["m.a"], ns["test.entity.measure"], rdf.Literal(42)))
    graph = _bounded_numeric_graph([])

    def select(query):
        graph.queries.append(query)
        return list(store.query(query))

    graph._sparql_rows = select
    expr = {"op": "ids", "ids": ["m.a"]}
    result = graph.read_feature_values(expr, "name", member_ids_complete=True)
    assert result["complete"]
    assert {value["value"] for value in result["values"]} == {"English", "Plain"}
    assert {value["datatype"] for value in result["values"]} == {str(rdf.RDF.langString), str(rdf.XSD.string)}
    numeric = graph.read_feature_values(expr, "test.entity.measure", member_ids_complete=True)
    assert numeric["complete"] and numeric["values"] == [{"value": "42", "datatype": str(rdf.XSD.integer)}]


def test_resource_filter_capability_uses_generic_existing_equality_compiler():
    graph = _bounded_numeric_graph([])
    graph.property_range_map = {"example.person.favorite_place": "location.location"}
    expression = {
        "op": "filter", "input": {"op": "ids", "ids": ["m.person"]},
        "attr": "example.person.favorite_place", "filter_op": "==", "value": "m.place",
    }
    where = graph._backend_expr_where(expression)
    assert "?x fb:example.person.favorite_place fb:m.place" in where
    assert "STR(" not in where and graph.queries == []
    expression["filter_op"] = "!="
    assert "FILTER NOT EXISTS" in graph._backend_expr_where(expression)
    expression["filter_op"] = "<"
    with pytest.raises(ValueError, match="object_filter_op_unsupported"):
        graph._backend_expr_where(expression)


@pytest.mark.parametrize("value", ["example.schema_type", "ns:example.schema_type",
    "http://rdf.freebase.com/ns/example.schema_type", "m.place"])
def test_typed_resource_filters_do_not_fall_back_to_name_queries(value):
    graph = _build_gfunc()
    expression = {"op": "filter", "input": {"op": "ids", "ids": ["m.a"]},
        "attr": "type.object.type", "filter_op": "==", "value": value, "value_type": "entity_reference"}
    query = graph._backend_expr_where(expression)
    assert "fb:type.object.type fb:" in query
    assert "type.object.name" not in query
    expression["filter_op"] = "!="
    assert "FILTER NOT EXISTS" in graph._backend_expr_where(expression)


def test_resource_type_does_not_reinterpret_untyped_names_or_invalid_references():
    graph = _build_gfunc()
    expression = {"op": "filter", "input": {"op": "ids", "ids": ["m.a"]},
        "attr": "type.object.type", "filter_op": "==", "value": "example.schema_type"}
    assert "type.object.name" in graph._backend_expr_where(expression)
    expression.update(value="not a resource", value_type="entity_reference")
    with pytest.raises(ValueError, match="invalid Freebase resource"):
        graph._backend_expr_where(expression)


@pytest.mark.parametrize("alias", ["type.object.name", "fb:type.object.name", "ns:type.object.name"])
@pytest.mark.parametrize("rows", [
    [("m.a", "Alice", "string", 1)],
    [("m.a", "", "", 0)],
])
def test_bounded_name_canonical_and_alias_have_identical_query_and_receipt(alias, rows):
    graph = _bounded_numeric_graph(rows)
    scope = {"op": "ids", "ids": ["m.a"]}
    named = graph.read_feature_values(scope, "name", member_ids_complete=True)
    aliased = graph.read_feature_values(scope, alias, member_ids_complete=True)
    assert graph.queries[0] == graph.queries[1]
    assert "LANG(?__feature_raw) = ''" in graph.queries[1]
    assert "LANGMATCHES(LANG(?__feature_raw), 'en')" in graph.queries[1]
    assert named == aliased
    assert aliased["complete"] is True


def test_numeric_tolerance_is_not_changed_by_runner_environment(monkeypatch):
    before = FBGraphFuncs._backend_numeric_compare_expr("?v", "<=", "2.2", "type.float")
    monkeypatch.setenv("FB_BACKEND_EXPR_NUMERIC_EQ_TOL", "999")
    assert FBGraphFuncs._backend_numeric_compare_expr("?v", "<=", "2.2", "type.float") == before


def test_compose_class_filter_and_intersect_preserves_full_expression_without_queries():
    graph = _bounded_numeric_graph([])
    graph.property_range_map = {"people.person.height": "type.float"}
    class_result = graph.compose_setop_expr("ClassSet", {"type": "people.person"}, [])
    assert class_result["status"] == "deferred"
    filtered = graph.compose_setop_expr(
        "Filter", {"attr": "people.person.height", "op": ">", "value": "1.8"}, [class_result["backend_expr"]],
    )
    assert filtered["status"] == "deferred"
    intersection = graph.compose_setop_expr("Intersect", {}, [filtered["backend_expr"], {"op": "ids", "ids": ["m.anchor"]}])
    assert intersection["status"] == "deferred"
    where = graph._backend_expr_where(intersection["backend_expr"])
    assert "fb:type.object.type fb:people.person" in where
    assert "fb:people.person.height" in where and "fb:m.anchor" in where
    assert "LIMIT" not in where and graph.queries == []


def test_compose_filter_rejects_unresolved_lexical_or_dynamic_bounds_without_query():
    graph = _bounded_numeric_graph([])
    source = {"op": "class", "type": "people.person"}
    result = graph.compose_setop_expr("Filter", {"attr": "measure", "op": ">", "value": 1}, [source])
    assert result["status"] == "unsupported" and result["reason"] == "numeric_filter_requires_bounded_candidates"
    result = graph.compose_setop_expr("Filter", {"attr": "overlap", "dynamic_bounds": {}}, [source])
    assert result["status"] == "unsupported" and result["reason"] == "overlap_value_invalid"
    assert graph.queries == []


def test_date_topk_uses_datetime_cast_and_single_global_aggregate():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g.reverse_map = {}
    where = g._backend_expr_where(
        {
            "op": "topk",
            "input": {
                "op": "orderby",
                "input": {"op": "class", "type": "sports.sports_league_season"},
                "attr": "time.event.start_date",
                "dir": "DESC",
                "value_type": "type.datetime",
            },
            "k": 1,
            "include_ties": True,
        }
    )

    assert "xsd:dateTime" in where
    assert where.count("GROUP BY") == 0
    assert "MAX(" in where


def test_tied_topk_materialization_recovers_typed_date_and_returns_all_ties():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g.reverse_map = {}
    g._profile_emit = lambda *args, **kwargs: None
    queries = []

    def _rows(query):
        queries.append(query)
        if " AS ?best" in query:
            return [("2014-01-01 00:00:00",)]
        if " AS ?lex" in query:
            return [
                (
                    "2014-01-01-08:00",
                    "http://www.w3.org/2001/XMLSchema#date",
                    "2014-01-01T00:00:00-08:00",
                )
            ]
        return [
            ("http://rdf.freebase.com/ns/m.a",),
            ("http://rdf.freebase.com/ns/m.b",),
        ]

    g._sparql_rows = _rows
    result = g.materialize_backend_expr(
        {
            "op": "topk",
            "input": {
                "op": "orderby",
                "input": {"op": "ids", "ids": ["m.a", "m.b", "m.c"]},
                "attr": "people.deceased_person.date_of_burial",
                "dir": "DESC",
                "value_type": "type.datetime",
            },
            "k": 1,
            "include_ties": True,
        },
        sample_limit=10,
    )

    assert result["status"] == "ok"
    assert result["members"] == ["m.a", "m.b"]
    assert result["members_limited"] is False
    assert len(queries) == 3
    assert "SELECT (STR(?__be_extreme_raw_1) AS ?lex)" in queries[0]
    assert "MIN(xsd:dateTime" not in queries[0]
    assert "MAX(xsd:dateTime" not in queries[0]
    assert "ORDER BY DESC(xsd:dateTime(?__be_extreme_raw_1)) LIMIT 1" in queries[0]
    assert "DATATYPE(?__be_extreme_raw_1) IN" in queries[0]
    assert 'REGEX(STR(?__be_extreme_raw_1), "^-?0+($|-)")' in queries[0]
    assert 'VALUES ?raw_owner { fb:m.a fb:m.b fb:m.c }' in queries[1]
    assert 'STRSTARTS(STR(?indexed_raw), "2014-")' in queries[1]
    assert "STRSTARTS(STR(xsd:dateTime(?indexed_raw))" not in queries[1]
    assert "ORDER BY" not in queries[1]
    assert 'VALUES (?__be_member_lex_2 ?__be_member_dtype_3)' in queries[2]
    assert '("2014-01-01-08:00" <http://www.w3.org/2001/XMLSchema#date>)' in queries[2]
    assert 'STR(?__be_member_raw_1) = ?__be_member_lex_2' in queries[2]
    assert 'DATATYPE(?__be_member_raw_1) = ?__be_member_dtype_3' in queries[2]
    assert "ORDER BY ASC(STR(?x))" in queries[2]


def test_unordered_backend_materialization_has_stable_member_order():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g._profile_emit = lambda *args, **kwargs: None
    queries = []

    def _rows(query):
        queries.append(query)
        return [
            ("http://rdf.freebase.com/ns/m.b",),
            ("http://rdf.freebase.com/ns/m.a",),
        ]

    g._sparql_rows = _rows
    result = g.materialize_backend_expr(
        {"op": "ids", "ids": ["m.b", "m.a"]},
        sample_limit=10,
    )

    assert result["members"] == ["m.a", "m.b"]
    assert "ORDER BY ASC(STR(?x))" in queries[0]


def test_ordered_backend_materialization_uses_member_id_tie_breaker():
    g = FBGraphFuncs.__new__(FBGraphFuncs)
    g._profile_emit = lambda *args, **kwargs: None
    queries = []

    def _rows(query):
        queries.append(query)
        return [
            ("http://rdf.freebase.com/ns/m.b",),
            ("http://rdf.freebase.com/ns/m.a",),
        ]

    g._sparql_rows = _rows
    result = g.materialize_backend_expr(
        {
            "op": "orderby",
            "input": {"op": "ids", "ids": ["m.b", "m.a"]},
            "attr": "spaceflight.satellite.launch_mass_kg",
            "dir": "DESC",
            "value_type": "type.float",
        },
        sample_limit=10,
    )

    assert result["members"] == ["m.b", "m.a"]
    assert "ORDER BY ASC(?__be_ord_missing_" in queries[0]
    assert "ASC(STR(?x))" in queries[0]


def test_backend_date_local_prefix_normalizes_odbc_datetime_without_timezone():
    assert FBGraphFuncs._backend_date_local_prefix("2014-01-01 00:00:00") == "2014-01-01T00:00:00"
    assert (
        FBGraphFuncs._backend_date_local_prefix('"2014-01-01T00:00:00-08:00"^^xsd:dateTime')
        == "2014-01-01T00:00:00"
    )
    assert FBGraphFuncs._backend_date_local_prefix("-377-01-01T00:00:00-08:00") == "-377-01-01T00:00:00"


def test_backend_date_lexical_year_prefix_preserves_bce_sign():
    assert FBGraphFuncs._backend_date_lexical_year_prefix("2014-01-01 00:00:00") == "2014-"
    assert FBGraphFuncs._backend_date_lexical_year_prefix("-0044-03-15T00:00:00Z") == "-0044-"
    assert FBGraphFuncs._backend_date_lexical_year_prefix("-377-08:00") == "-377-"


def test_backend_date_cast_guard_rejects_year_zero_before_virtuoso_cast():
    guard = FBGraphFuncs._backend_date_cast_guard("?raw")

    assert "DATATYPE(?raw) IN" in guard
    assert "xsd:gYearMonth" in guard
    assert 'REGEX(STR(?raw), "^-?0+($|-)")' in guard


def test_compose_orderby_expr_defers_materialization():
    g = FBGraphFuncs.__new__(FBGraphFuncs)

    result = g.compose_orderby_expr(
        {"op": "class", "type": "people.deceased_person"},
        attr="people.deceased_person.date_of_burial",
        direction="DESC",
        value_type="type.datetime",
    )

    assert result["status"] == "deferred"
    assert result["members"] == []
    assert result["backend_expr"] == {
        "op": "orderby",
        "input": {"op": "class", "type": "people.deceased_person"},
        "attr": "people.deceased_person.date_of_burial",
        "dir": "DESC",
        "value_type": "type.datetime",
        "datatype_source": "public_action",
    }


def test_compose_orderby_uses_public_property_range_without_plan_metadata():
    g = _build_gfunc()
    g.property_range_map = {
        "spaceflight.orbital_parameters.inclination": "type.float",
    }

    result = g.compose_orderby_expr(
        {"op": "class", "type": "spaceflight.orbital_parameters"},
        attr="spaceflight.orbital_parameters.inclination",
        direction="DESC",
    )

    assert result["status"] == "deferred"
    assert result["backend_expr"]["value_type"] == "type.float"
    assert result["backend_expr"]["datatype_source"] == "public_property_range"
    assert result["debug"]["datatype_source"] == "public_property_range"


def test_topk_reuses_complete_orderby_members_as_exact_values_input():
    agent = GraphAgent.__new__(GraphAgent)
    agent._resolve_set_ref_internal = lambda state, ref: ref
    state = {
        "sets_meta": {
            "S0": {
                "members": ["m.a", "m.b"],
                "size": 2,
                "members_limited": False,
                "backend_expr": {
                    "op": "orderby",
                    "input": {"op": "class", "type": "people.deceased_person"},
                    "attr": "people.deceased_person.date_of_burial",
                    "dir": "DESC",
                },
            }
        }
    }

    expr, debug = agent._backend_expr_for_set_or_members(
        state,
        "S0",
        prefer_materialized_order_input=True,
    )

    assert expr["op"] == "orderby"
    assert expr["input"] == {"op": "ids", "ids": ["m.a", "m.b"]}
    assert debug["source"] == "backend_expr_materialized_order_input"


def test_topk_does_not_reuse_truncated_orderby_members():
    agent = GraphAgent.__new__(GraphAgent)
    agent._resolve_set_ref_internal = lambda state, ref: ref
    original_input = {"op": "class", "type": "people.deceased_person"}
    state = {
        "sets_meta": {
            "S0": {
                "members": ["m.a", "m.b"],
                "size": 3,
                "members_limited": True,
                "backend_expr": {
                    "op": "orderby",
                    "input": original_input,
                    "attr": "people.deceased_person.date_of_burial",
                    "dir": "DESC",
                },
            }
        }
    }

    expr, debug = agent._backend_expr_for_set_or_members(
        state,
        "S0",
        prefer_materialized_order_input=True,
    )

    assert expr["input"] == original_input
    assert debug["source"] == "backend_expr"


def test_grailqa_downstream_action_reuses_exact_materialized_topk_members():
    agent = GraphAgent.__new__(GraphAgent)
    agent.planner_source = "grailqa_graph_query"
    agent._resolve_set_ref_internal = lambda state, ref: ref
    state = {
        "sets_meta": {
            "S0": {
                "members": ["m.a"],
                "size": 1,
                "members_limited": False,
                "backend_expr_exec": {"status": "ok"},
                "backend_expr": {
                    "op": "topk",
                    "input": {"op": "orderby", "input": {"op": "class", "type": "people.deceased_person"}},
                    "k": 1,
                    "include_ties": True,
                },
            }
        }
    }

    expr, debug = agent._backend_expr_for_set_or_members(state, "S0")

    assert expr == {"op": "ids", "ids": ["m.a"]}
    assert debug["source"] == "backend_expr_exact_materialized_ids"


def test_grailqa_does_not_reuse_unproven_materialized_members():
    agent = GraphAgent.__new__(GraphAgent)
    agent.planner_source = "grailqa_graph_query"
    agent._resolve_set_ref_internal = lambda state, ref: ref
    original = {"op": "topk", "input": {"op": "class", "type": "people.deceased_person"}, "k": 1}
    state = {
        "sets_meta": {
            "S0": {
                "members": ["m.a"],
                "size": 1,
                "members_limited": False,
                "backend_expr_exec": {"status": "deferred"},
                "backend_expr": original,
            }
        }
    }

    expr, debug = agent._backend_expr_for_set_or_members(state, "S0")

    assert expr == original
    assert debug["source"] == "backend_expr"


def test_grailqa_keeps_exact_intersect_as_algebraic_expression():
    agent = GraphAgent.__new__(GraphAgent)
    agent.planner_source = "grailqa_graph_query"
    agent._resolve_set_ref_internal = lambda state, ref: ref
    original = {
        "op": "intersect",
        "inputs": [
            {"op": "class", "type": "law.court_jurisdiction_area"},
            {"op": "class", "type": "location.location"},
        ],
    }
    state = {
        "sets_meta": {
            "S0": {
                "members": ["m.a", "m.b"],
                "size": 2,
                "members_limited": False,
                "backend_expr_exec": {"status": "ok"},
                "backend_expr": original,
            }
        }
    }

    expr, debug = agent._backend_expr_for_set_or_members(state, "S0")

    assert expr == original
    assert debug["source"] == "backend_expr"


def _build_schema_surface_gfunc(*, domains, ranges, aggregate=None):
    """Real structural type inference with the shared bounded schema fixture."""
    graph = _build_gfunc()
    fixture = FreebaseSchemaFixture(aggregate)
    graph.property_domain_map = domains
    graph.property_range_map = ranges
    graph.roles = set(domains) | set(ranges)
    graph.type_parents = {}
    graph.reverse_map = {}
    graph.catalog_inventory_for_backend_expr = fixture.catalog_inventory_for_backend_expr
    graph.schema_inventory_queries = fixture.queries
    graph.list_relations = fixture.list_relations
    graph.list_features = fixture.list_features
    graph.get_feature = fixture.get_feature
    graph.materialize_backend_expr = lambda *args, **kwargs: pytest.fail(
        "schema disclosure must not materialize a backend expression"
    )
    return graph


def test_grailqa_bounded_exact_typed_set_augments_member_inventory():
    agent = GraphAgent.__new__(GraphAgent)
    agent._resolve_set_ref_internal = lambda state, ref: ref
    agent.gfunc = _build_schema_surface_gfunc(
        domains={
            "people.deceased_person.date_of_burial": "people.deceased_person",
            "people.deceased_person.place_of_death": "people.deceased_person",
            "book.newspaper.owner": "book.newspaper",
        },
        ranges={
            "people.deceased_person.date_of_burial": "type.datetime",
            "people.deceased_person.place_of_death": "location.location",
            "book.newspaper.owner": "people.person",
        },
        aggregate={
            "status": "ok",
            "predicate_kinds": {"book.newspaper.owner": ["relation"]},
        },
    )
    state = {
        "sets_meta": {
            "S0": {
                "members": ["m.a", "m.b"],
                "size": 2,
                "members_limited": False,
                "backend_expr": {
                    "op": "hop",
                    "src_expr": {"op": "class", "type": "law.court_jurisdiction_area"},
                    "rel": "people.deceased_person.place_of_death",
                    "reverse": True,
                },
            }
        }
    }

    surface = agent._ensure_set_relation_surface(state, "S0")

    assert surface["state_machine"] == "schema_disclosure_v2"
    assert set(surface["visible_rels"]) == {
        "people.deceased_person.place_of_death",
        "book.newspaper.owner",
    }
    # The reverse hop's domain supplies candidates; its literal date is a field,
    # not an extra relation-menu owner or a feature-value read.
    assert "people.deceased_person.date_of_burial" in surface["schema_frontier"]["visible_entry_ids"]
    assert surface["debug"]["inventory_mode"] == (
        "type_lineage_candidates+complete_members_directional"
    )
    assert surface["debug"]["inventory_complete"] is True
    assert surface["debug"]["inventory_omitted_count"] == 0
    assert agent.gfunc.schema_inventory_queries == [{"op": "ids", "ids": ["m.a", "m.b"]}]


@pytest.mark.parametrize(
    "members_limited,aggregate_limited,expected_complete",
    [(False, False, True), (True, False, False), (False, True, False)],
)
def test_bounded_exact_set_uses_only_complete_member_inventory(
    members_limited, aggregate_limited, expected_complete,
):
    agent = GraphAgent.__new__(GraphAgent)
    agent._resolve_set_ref_internal = lambda state, ref: ref
    position_type = "government.government_position_held"
    candidate_relations = {
        position_type + ".legislative_sessions",
        position_type + ".district_represented",
    }
    observed_relations = {
        position_type + ".jurisdiction_of_office",
        position_type + ".office_holder",
    }
    hop_relation = "government.political_appointer.appointees"
    agent.gfunc = _build_schema_surface_gfunc(
        domains={
            **{relation: position_type for relation in candidate_relations | observed_relations},
            hop_relation: "government.political_appointer",
        },
        ranges={
            **{relation: "type.object" for relation in candidate_relations | observed_relations},
            hop_relation: position_type,
        },
        aggregate={
            "status": "ok", "limited": aggregate_limited,
            "predicate_kinds": {relation: ["relation"] for relation in observed_relations},
        },
    )
    state = {
        "sets_meta": {
            "S1": {
                "members": ["m.position"],
                "size": 1,
                "members_limited": members_limited,
                "backend_expr": {
                    "op": "hop",
                    "src_expr": {"op": "ids", "ids": ["m.body"]},
                    "rel": hop_relation,
                    "reverse": False,
                },
            }
        }
    }

    surface = agent._ensure_set_relation_surface(state, "S1")

    # The hop's range contributes candidates (including its reverse binding).
    # Only a complete aggregate over complete members can prove completeness.
    assert set(surface["visible_rels"]) == candidate_relations | observed_relations | {hop_relation}
    assert surface["debug"]["inventory_complete"] is expected_complete
    expected_mode = (
        "member_schema_limited" if aggregate_limited else
        "partial_members_additive" if members_limited else "complete_members_directional"
    )
    assert surface["debug"]["inventory_mode"] == "type_lineage_candidates+" + expected_mode
    assert surface["debug"]["inventory_omitted_count"] == 0
    assert agent.gfunc.schema_inventory_queries == [{"op": "ids", "ids": ["m.position"]}]


@pytest.mark.parametrize("preview_members", [[], ["m.a", "m.b"]])
def test_grailqa_large_typed_set_skips_member_inventory(preview_members):
    agent = GraphAgent.__new__(GraphAgent)
    agent._resolve_set_ref_internal = lambda state, ref: ref
    agent.gfunc = _build_schema_surface_gfunc(
        domains={
            "people.deceased_person.date_of_burial": "people.deceased_person",
            "people.deceased_person.place_of_death": "people.deceased_person",
        },
        ranges={
            "people.deceased_person.date_of_burial": "type.datetime",
            "people.deceased_person.place_of_death": "location.location",
        },
    )
    state = {
        "sets_meta": {
            "S0": {
                "members": preview_members,
                "size": 10000,
                "members_limited": True,
                "materialization_status": "deferred",
                "backend_expr": {"op": "class", "type": "people.deceased_person"},
            }
        }
    }

    surface = agent._ensure_set_relation_surface(state, "S0")

    assert surface["visible_rels"] == ["people.deceased_person.place_of_death"]
    assert "people.deceased_person.date_of_burial" in surface["schema_frontier"]["visible_entry_ids"]
    assert surface["debug"]["inventory_complete"] is False
    assert surface["debug"]["inventory_mode"] == "type_lineage_candidates" + (
        "+partial_members_additive" if preview_members else ""
    )
    # No full expression or N-member probes: at most the already-stored preview
    # contributes positive schema evidence, never a complete large-set claim.
    assert agent.gfunc.schema_inventory_queries == (
        [{"op": "ids", "ids": preview_members}] if preview_members else []
    )


def test_backend_expr_relation_inventory_uses_hop_output_type():
    g = _build_gfunc()
    g.property_domain_map = {
        "measurement_unit.dated_money_value.currency": "measurement_unit.dated_money_value",
        "location.country.gdp_nominal_per_capita": "location.country",
    }
    g.property_range_map = {
        "measurement_unit.dated_money_value.currency": "finance.currency",
        "location.country.gdp_nominal_per_capita": "measurement_unit.dated_money_value",
    }
    g.properties_by_domain = {
        "measurement_unit.dated_money_value": ["measurement_unit.dated_money_value.currency"],
    }
    g.properties_by_range = {
        "measurement_unit.dated_money_value": ["location.country.gdp_nominal_per_capita"],
    }

    expr = {
        "op": "hop",
        "src_expr": {"op": "ids", "ids": ["m.09nqf"]},
        "rel": "measurement_unit.dated_money_value.currency",
        "reverse": True,
    }
    inventory = g.relation_surface_inventory_for_backend_expr(expr)

    assert inventory["output_type"] == "measurement_unit.dated_money_value"
    assert inventory["relations"] == [
        "measurement_unit.dated_money_value.currency",
        "location.country.gdp_nominal_per_capita",
    ]
    assert inventory["forward_relation_count"] == 1
    assert inventory["reverse_relation_count"] == 1
    assert inventory["augment_member_inventory"] is True


def test_backend_expr_relation_inventory_inherits_parent_type_properties():
    g = _build_gfunc()
    g.property_domain_map = {
        "architecture.skyscraper.height_with_antenna_spire_meters": "architecture.skyscraper",
        "architecture.structure.closed": "architecture.structure",
    }
    g.property_range_map = {}
    g.properties_by_domain = {
        "architecture.skyscraper": ["architecture.skyscraper.height_with_antenna_spire_meters"],
        "architecture.structure": ["architecture.structure.closed"],
    }
    g.properties_by_range = {}
    g.type_parents = {
        "architecture.skyscraper": ["architecture.building"],
        "architecture.building": ["architecture.structure"],
        "architecture.structure": ["common.topic"],
        "common.topic": ["architecture.skyscraper"],
    }

    inventory = g.relation_surface_inventory_for_backend_expr(
        {"op": "class", "type": "architecture.skyscraper"}
    )

    assert inventory["schema_type_lineage"] == [
        "architecture.skyscraper",
        "architecture.building",
        "architecture.structure",
        "common.topic",
    ]
    assert inventory["relations"] == [
        "architecture.skyscraper.height_with_antenna_spire_meters",
        "architecture.structure.closed",
    ]
    assert inventory["inherited_type_count"] == 3
    assert inventory["augment_member_inventory"] is False


def test_backend_expr_output_type_survives_filter_and_set_operations():
    g = _build_gfunc()
    g.property_domain_map = {"people.person.parents": "people.person"}
    g.property_range_map = {"people.person.parents": "people.person"}
    typed = {
        "op": "hop",
        "src_expr": {"op": "ids", "ids": ["m.parent"]},
        "rel": "people.person.parents",
        "reverse": False,
    }
    filtered = {"op": "filter", "input": typed, "attr": "type.object.name", "value": "Ada"}

    assert g._backend_expr_output_type(filtered) == "people.person"
    assert g._backend_expr_output_type({"op": "diff", "inputs": [filtered, {"op": "ids", "ids": ["m.x"]}]}) == "people.person"
    assert g._backend_expr_output_type({"op": "union", "inputs": [typed, filtered]}) == "people.person"
    assert g._backend_expr_output_type({"op": "union", "inputs": [typed, {"op": "ids", "ids": ["m.x"]}]}) is None


def test_backend_expr_intersection_keeps_most_specific_compatible_type():
    g = _build_gfunc()
    g.type_parents = {
        "computer.computer_emulator": ["computer.software"],
        "computer.software": ["common.topic"],
    }

    expr = {
        "op": "intersect",
        "inputs": [
            {"op": "class", "type": "computer.computer_emulator"},
            {
                "op": "hop",
                "src_expr": {"op": "ids", "ids": ["m.java"]},
                "rel": "computer.software.languages_used",
                "reverse": True,
            },
        ],
    }
    g.property_domain_map = {
        "computer.software.languages_used": "computer.software"
    }
    g.property_range_map = {}

    assert g._backend_expr_output_type(expr) == "computer.computer_emulator"


def test_backend_expr_intersection_rejects_unrelated_known_types():
    g = _build_gfunc()
    g.type_parents = {
        "computer.software": ["common.topic"],
        "people.person": ["common.topic"],
    }

    expr = {
        "op": "intersect",
        "inputs": [
            {"op": "class", "type": "computer.software"},
            {"op": "class", "type": "people.person"},
        ],
    }

    assert g._backend_expr_output_type(expr) is None


def test_backend_expr_relation_inventory_falls_back_when_type_is_unknown():
    g = _build_gfunc()
    g.property_domain_map = {}
    g.property_range_map = {}
    g.properties_by_domain = {}
    g.properties_by_range = {}

    inventory = g.relation_surface_inventory_for_backend_expr({"op": "ids", "ids": ["m.x"]})

    assert inventory["relations"] == []
    assert inventory["reason"] == "output_type_unknown"


def test_filter_value_matches_cwq_year_against_datetime_feature():
    g = _build_gfunc()
    recs = [
        {
            "to": "m.081g6c",
            "mid_features": {"sports.pro_athlete.career_start": "2000-01-01 00:00:00"},
        },
        {
            "to": "m.0c7xjb",
            "mid_features": {"sports.pro_athlete.career_start": None},
        },
    ]
    kept = g.filter_value(recs, "sports.pro_athlete.career_start", "==", "2000")
    assert [rec["to"] for rec in kept] == ["m.081g6c"]


def test_filter_value_matches_bce_gyear_with_timezone():
    g = _build_gfunc()
    recs = [
        {
            "to": "m.piyassili",
            "mid_features": {"people.deceased_person.date_of_death": "-1314-08:00"},
        },
        {
            "to": "m.other",
            "mid_features": {"people.deceased_person.date_of_death": "-1313-08:00"},
        },
    ]

    kept = g.filter_value(recs, "people.deceased_person.date_of_death", "==", -1314)

    assert [rec["to"] for rec in kept] == ["m.piyassili"]


def test_backend_expr_filter_treats_negative_year_on_date_attr_as_temporal():
    g = _build_gfunc()
    expr = {
        "op": "filter",
        "attr": "people.deceased_person.date_of_death",
        "filter_op": "==",
        "value": -1314,
        "input": {"op": "class", "type": "people.deceased_person"},
    }

    where = g._backend_expr_where(expr)

    assert 'STRSTARTS(STR(?__be_val_1), "-1314")' in where
    assert "xsd:double" not in where


def test_backend_expr_filter_honors_declared_gyear_on_non_date_named_attr():
    g = _build_gfunc()
    expr = {
        "op": "filter",
        "attr": "law.constitutional_amendment.proposed_on",
        "filter_op": "==",
        "value": 1923,
        "value_type": "type.datetime",
        "input": {"op": "class", "type": "law.constitutional_amendment"},
    }

    where = g._backend_expr_where(expr)

    assert 'STRSTARTS(STR(?__be_val_1), "1923")' in where
    assert "xsd:double" not in where


def test_backend_expr_gyearmonth_equality_uses_calendar_interval():
    g = _build_gfunc()
    where = g._backend_expr_where(
        {
            "op": "filter",
            "attr": "projects.project.start_date",
            "filter_op": "==",
            "value": "1989-01",
            "value_type": "type.datetime",
            "input": {"op": "class", "type": "projects.project"},
        }
    )

    assert 'STRSTARTS(STR(?__be_val_1), "1989-01")' in where
    assert "xsd:dateTime" not in where


def test_backend_expr_date_equality_preserves_rdf_timezone_lexical_forms():
    g = _build_gfunc()
    where = g._backend_expr_where(
        {
            "op": "filter",
            "attr": "people.deceased_person.date_of_death",
            "filter_op": "==",
            "value": "1989-08-04",
            "value_type": "type.datetime",
            "input": {"op": "class", "type": "people.deceased_person"},
        }
    )

    assert 'STRSTARTS(STR(?__be_val_1), "1989-08-04")' in where
    assert "xsd:dateTime(?__be_val_1)" not in where


def test_backend_temporal_interval_bounds_roll_december_into_next_year():
    assert FBGraphFuncs._backend_temporal_interval_bounds("1999-12") == (
        "1999-12-01T00:00:00Z",
        "2000-01-01T00:00:00Z",
    )


def test_backend_expr_filter_compares_negative_years_chronologically():
    g = _build_gfunc()
    expr = {
        "op": "filter",
        "attr": "people.deceased_person.date_of_death",
        "filter_op": ">=",
        "value": -1314,
        "input": {"op": "class", "type": "people.deceased_person"},
    }

    where = g._backend_expr_where(expr)

    assert "xsd:integer(REPLACE" in where
    assert ">= -1314" in where
    assert "xsd:double" not in where


def test_backend_expr_null_safe_filter_keeps_missing_literal_values():
    g = _build_gfunc()
    expr = {
        "op": "filter",
        "attr": "music.album.release_date",
        "filter_op": ">=",
        "value": "2012-01-01",
        "missing_policy": "include",
        "input": {"op": "class", "type": "music.album"},
    }

    where = g._backend_expr_where(expr)

    assert "OPTIONAL {" in where
    assert "FILTER(!BOUND(?__be_val_1) ||" in where
    assert (
        'SUBSTR(STR(?__be_val_1), 1, 10) >= "2012-01-01"'
        in where
    )


def test_backend_expr_overlap_preserves_open_interval_default():
    g = _build_gfunc()
    base = {
        "op": "filter",
        "attr": "overlap",
        "value": ["employment.from", "employment.to", "2012-01-01", "2012-01-01"],
        "input": {"op": "ids", "ids": ["m.role"]},
    }

    open_where = g._backend_expr_where(base)
    closed_where = g._backend_expr_where({**base, "missing_policy": "exclude"})

    assert "OPTIONAL {" in open_where
    assert "!BOUND(" in open_where
    assert "OPTIONAL {" not in closed_where
    assert "!BOUND(" not in closed_where


def test_backend_expr_scalar_filter_remains_strict_by_default():
    g = _build_gfunc()
    g.property_range_map = {"location.statistical_region.population": "type.int"}
    where = g._backend_expr_where(
        {
            "op": "filter",
            "attr": "location.statistical_region.population",
            "filter_op": ">",
            "value": 691518,
            "input": {"op": "ids", "ids": ["m.city"]},
        }
    )

    assert "OPTIONAL {" not in where
    assert "!BOUND(" not in where


def test_backend_expr_date_comparison_uses_public_calendar_precision():
    g = _build_gfunc()
    expr = {
        "op": "filter",
        "attr": "film.film_regional_release_date.release_date",
        "filter_op": "<",
        "value": "1999-08-24",
        "value_type": "type.datetime",
        "input": {"op": "ids", "ids": ["m.release"]},
    }

    where = g._backend_expr_where(expr)

    assert 'SUBSTR(STR(?__be_val_1), 1, 10) < "1999-08-24"' in where
    assert "xsd:dateTime(?__be_val_1)" not in where


def test_backend_expr_treats_explicit_schema_value_as_freebase_resource():
    g = _build_gfunc()
    expr = {
        "op": "filter",
        "attr": "kg.object_profile.prominent_type",
        "filter_op": "==",
        "value": "ns:location.country",
        "input": {"op": "class", "type": "people.person"},
    }

    where = g._backend_expr_where(expr)

    assert "?x fb:kg.object_profile.prominent_type fb:location.country ." in where
    assert "type.object.name" not in where


def test_backend_expr_keeps_plain_dotted_object_value_as_label():
    g = _build_gfunc()
    expr = {
        "op": "filter",
        "attr": "kg.object_profile.prominent_type",
        "filter_op": "==",
        "value": "location.country",
        "input": {"op": "class", "type": "people.person"},
    }

    where = g._backend_expr_where(expr)

    assert "type.object.name" in where
    assert "fb:location.country" not in where


def test_exec_dynamic_filter_materializes_empty_set_instead_of_no_effect():
    g = _build_gfunc()
    # The public runtime now requires the authoritative backend result; record
    # samples are not an execution fallback after a backend failure.
    g._sparql_rows = lambda query: []
    ag = _build_graph_agent(g)
    st = {
        "sets_meta": {
            "S7": {
                "members": [
                    {
                        "to": "m.081g6c",
                        "mid_features": {"sports.pro_athlete.career_start": "2000-01-01 00:00:00"},
                    }
                ]
            }
        }
    }
    obs, done, answer, count, progress, _ = ag._exec_dynamic(
        "Filter",
        {"from_set": "S7", "attr": "sports.pro_athlete.career_start", "op": "==", "value": "1999"},
        st,
        "sig:filter-empty",
        {"name": "Filter", "args": {}},
    )
    assert done is False
    assert answer is None
    assert count == 0
    assert progress is False
    assert "Members (0): ∅" in obs
    assert st.get("last_err_code") is None
    assert "sig:filter-empty" in ag.executed_actions
    assert st["_persisted_meta"][0]["members"] == []


def test_exec_dynamic_topk_fails_closed_when_ordered_backend_fails():
    g = _build_gfunc()
    ag = _build_graph_agent(g)
    ag.set_id_remap = False
    ag._execute_backend_expr_setop = lambda *args, **kwargs: {
        "status": "failed",
        "members": [],
        "reason": "backend_timeout",
    }
    st = {
        "sets_meta": {
            "S7": {
                "members": ["m.unsorted_first", "m.actual_minimum"],
                "backend_expr": {
                    "op": "orderby",
                    "input": {"op": "class", "type": "architecture.architecture_firm"},
                    "attr": "organization.organization.date_founded",
                    "dir": "ASC",
                    "value_type": "type.datetime",
                },
            }
        }
    }

    obs, done, answer, count, progress, _ = ag._exec_dynamic(
        "TopK",
        {"from_set": "S7", "k": 1, "include_ties": True},
        st,
        "sig:topk-backend-failed",
        {"name": "TopK", "args": {}},
    )

    assert obs == "ERROR: topk_backend_failed: backend_timeout"
    assert done is False
    assert answer is None
    assert count == 0
    assert progress is False
    assert st["last_err_code"] == "topk_backend_failed"
    assert "_persisted_meta" not in st


def test_exec_dynamic_filter_preserves_overlap_value_shape():
    g = _build_gfunc()
    queries = []

    def _filter(items, attr, op, value):
        pytest.fail("a backend result must not fall back to the legacy Filter handler")

    g.Filter = _filter
    g._sparql_rows = lambda query: queries.append(query) or []
    ag = _build_graph_agent(g)
    st = {"sets_meta": {"S4": {"members": ["m.pos"]}}}

    obs, done, answer, count, progress, _ = ag._exec_dynamic(
        "Filter",
        {
            "from_set": "S4",
            "attr": "overlap",
            "op": "",
            "value": [
                "american_football.football_historical_coach_position.from",
                "american_football.football_historical_coach_position.to",
                "1996-01-01",
                "1996-12-31",
            ],
        },
        st,
        "sig:filter-overlap",
        {"name": "Filter", "args": {}},
    )

    assert done is False
    assert answer is None
    assert count == 0
    assert progress is False
    actual = st["_persisted_meta"][0]["actual"]
    assert actual["attr"] == "overlap"
    assert actual["value"] == [
        "american_football.football_historical_coach_position.from",
        "american_football.football_historical_coach_position.to",
        "1996-01-01",
        "1996-12-31",
    ]
    assert len(queries) == 1
    assert "fb:american_football.football_historical_coach_position.from" in queries[0]
    assert '"1996-12-31"' in queries[0]
    assert "Members (0): ∅" in obs


def test_dynamic_overlap_bounds_remain_public_references_without_private_reads():
    g = _build_gfunc()
    g.get_feature = lambda *args: pytest.fail("GraphAgent must not privately read reference dates")
    ag = _build_graph_agent(g)

    resolved = ag._resolve_abstract_overlap_value(
        ("position.from", "position.to", "reference_interval", "reference_interval"),
        {
            "anchor_id": "m.081pw",
            "start_attr": "time.event.start_date",
            "end_attr": "time.event.end_date",
        },
    )

    assert resolved == ("position.from", "position.to", "reference_interval", "reference_interval")
    assert ag._dynamic_interval_reference_expr({"anchor_id": "m.081pw"}, {}) == {
        "op": "ids", "ids": ["m.081pw"],
    }


def test_interval_overlap_can_preserve_strict_sparql_comparisons():
    g = _build_gfunc()
    recs = [
        {"to": "m.touch_end", "mid_features": {"position.from": "1945-09-02", "position.to": "1950-01-01"}},
        {"to": "m.touch_start", "mid_features": {"position.from": "1930-01-01", "position.to": "1939-09-01"}},
        {"to": "m.overlap", "mid_features": {"position.from": "1939-01-01", "position.to": "1940-01-01"}},
    ]

    inclusive = g.filter_interval_overlap(
        recs, "position.from", "position.to", "1939-09-01", "1945-09-02"
    )
    strict = g.filter_interval_overlap(
        recs,
        "position.from",
        "position.to",
        "1939-09-01",
        "1945-09-02",
        "<",
        ">",
    )

    assert {rec["to"] for rec in inclusive} == {"m.touch_end", "m.touch_start", "m.overlap"}
    assert [rec["to"] for rec in strict] == ["m.overlap"]


def test_unknown_numeric_filter_materializes_complete_compound_candidates_only():
    graph = _bounded_numeric_graph([])
    ns = "http://rdf.freebase.com/ns/"
    queries = []
    def query(text):
        queries.append(text)
        if "SELECT DISTINCT ?x" in text:
            return [(ns + "m.a",), (ns + "m.b",)]
        return [(ns + "m.a", "1200", "http://www.w3.org/2001/XMLSchema#string", 1),
                (ns + "m.b", "20", "http://www.w3.org/2001/XMLSchema#string", 1)]
    graph._sparql_rows = query
    expr = {"op": "filter", "input": {"op": "intersect", "inputs": [
        {"op": "class", "type": "test.item"}, {"op": "ids", "ids": ["m.a", "m.b"]}]},
        "attr": "test.item.amount", "filter_op": ">", "value": "1000"}
    result = graph.materialize_backend_expr(expr)
    assert result["complete"] and result["members"] == ["m.a"]
    assert len(queries) == 2
    ids = graph.materialize_backend_expr(dict(expr, input={"op": "ids", "ids": ["m.a", "m.b"]}))
    assert ids["members"] == result["members"]
    graph._feature_read_candidate_limit = 1
    queries.clear()
    result = graph.materialize_backend_expr(expr)
    assert result["complete"] is False and result["members"] == []
    assert result["reason"] == "candidate_materialization_budget_exceeded"
    assert len(queries) == 1


def test_http_rows_cells_and_odbc_fallback_preserve_unbound_column_positions():
    cell = {"type": "literal", "datatype": "http://www.w3.org/2001/XMLSchema#integer", "value": "1"}
    payload = {"head": {"vars": ["first", "middle", "last"]},
               "results": {"bindings": [{"first": cell, "last": {"type": "literal", "value": "end"}}, {}]}}
    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    graph._sparql_result_http = lambda _query: payload
    assert graph.sparql_rows_http("query") == [("1", None, "end"), (None, None, None)]
    assert graph.sparql_cells_http("query") == [(cell, None, {"type": "literal", "value": "end"}), (None, None, None)]
    graph._cur = _FailingOdbcCursor()
    graph._http = _HttpClient(_HttpResponse(payload=payload))
    graph.sparql_url = "http://example.test/sparql"
    graph._http_timeout = 7
    graph._http_max_retry = 0
    graph._reset_http_session = lambda: None
    assert graph._sparql_rows("query") == [("1", None, "end"), (None, None, None)]
