"""Actual final tool against a public index and isolated Virtuoso RDF data.

This is a generated Freebase-shaped fixture, not a full Freebase benchmark.
Search, GraphAgentEnv, tree disclosure, graph operations are real.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_retrieve_tree_runtime import NoInference, _disclose, _last_set, _success
from tests.test_retrieve_tree_virtuoso import backend  # Reuse the actual SQL/store fixture.
from tot.agent.GraphAgent import GraphAgent
from tot.agent.catalog_provider import schema_taxonomy_for_backend
from tot.agent.entity_retrieval import build_index_from_source
from tot.agent.fb_graph_funcs import FBGraphFuncs, NS
from tot.agent.virtuoso_retrieval_membership import MEMBER_TABLE, RESULT_TABLE
from tot.env.graph_agent_env import GraphAgentEnv
from tot.prompts.graph_prompts import graph_agent_prompt_zeroshot
from tot.protocol.catalog import SCHEMA_DIRECT_DISPLAY_THRESHOLD, SchemaView
from tot.runtime_contract import RUNTIME_ENV_KEYS


pytestmark = pytest.mark.skipif(os.getenv("TOT_TEST_VIRTUOSO") != "1", reason="requires an isolated test Virtuoso endpoint")


def test_final_freebase_tool_preserves_ten_thousand_candidates_tree(backend, tmp_path, monkeypatch):
    graph, _, _, _, _ = backend
    for key in RUNTIME_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TOT_STARTING_POINT_POLICY", "retrieve_tree")
    monkeypatch.setenv("TOT_QUIET_RUN", "1")
    monkeypatch.setenv("TOT_FINAL_GUESS_ON_BUDGET", "0")
    suffix = uuid.uuid4().hex
    graph_uri = "urn:tot:retrieve-tree:final-tool-test:" + suffix
    members = tuple(f"m.rt_e2e_{suffix}_{index:05d}" for index in range(10_000))
    target = "m.rt_e2e_" + suffix + "_target"
    query, target_label = "Qenara Shared Scope", "Nimbus Resolved Target"
    gt = members[-1]
    relation = "people.person.children"
    taxonomy = schema_taxonomy_for_backend(graph)
    relations = tuple(entry.public_id for entry in taxonomy.entries
                      if entry.public_id.startswith("people.person.") and entry.supports("hop")
                      and "entity_set" in entry.scope_kinds and "forward" in entry.directions)
    assert relation in relations and len(relations) > SCHEMA_DIRECT_DISPLAY_THRESHOLD
    source = tmp_path / "public-entities.jsonl"
    with source.open("w", encoding="utf-8") as stream:
        for member in members:
            stream.write(json.dumps({"public_id": member, "label": query}) + "\n")
        stream.write(json.dumps({"public_id": target, "label": target_label}) + "\n")
    index_dir = tmp_path / "index"
    index_manifest = build_index_from_source(source, index_dir, kind="public_entity_jsonl")
    args = SimpleNamespace(
        kg_backend="freebase_sparql", dataset="WebQSP", path=str(tmp_path), index_dir=str(index_dir),
        freebase_odbc_host=os.getenv("FREEBASE_SQL_HOST", "localhost"),
        freebase_odbc_port=os.getenv("FREEBASE_SQL_PORT", "1111"),
        freebase_sparql_url=os.getenv("TOT_TEST_VIRTUOSO_HTTP", "http://127.0.0.1:8890/sparql"),
        max_steps=100, stage_budget=100, context_compress_window=0,
        relation_filter_mode="off", allow_duplicate_thought=True,
    )
    created, refs = [], set()
    report = {"fixture": "generated isolated Freebase-shaped RDF graph; not full Freebase",
              "candidate_count": len(members), "index_digest": index_manifest["index_digest"],
              "passed": False}
    report_path = Path("/tmp/tot-retrieve-tree-validation/fb-tool-report.json")

    def create_env():
        model = NoInference()
        agent = GraphAgent(model, args, graph_agent_prompt_zeroshot)
        created.append(agent)
        environment = GraphAgentEnv(agent, dataset=[])
        environment.reset(question="Which child does Qenara Shared Scope have?", answer=target_label,
                          qid="freebase-final-tool-scope")
        return environment

    try:
        # Only this fixture's named graph is written or cleared.
        for start in range(0, len(members), 250):
            triples = " ".join(f'<{NS}{member}> <{NS}type.object.name> {json.dumps(query)} .'
                               for member in members[start:start + 250])
            graph._cur.execute(f"SPARQL INSERT DATA {{ GRAPH <{graph_uri}> {{ {triples} }} }}")
        triples = " ".join(f"<{NS}{gt}> <{NS}{key}> <{NS}{target}> ." for key in relations)
        graph._cur.execute(f'SPARQL INSERT DATA {{ GRAPH <{graph_uri}> {{ {triples} '
                           f'<{NS}{target}> <{NS}type.object.name> {json.dumps(target_label)} . }} }}')
        env = create_env()
        started = time.perf_counter()
        _success(env, "RetrieveNode", query=query)
        report["retrieve_env_step_s"] = time.perf_counter() - started
        internal, display, meta = _last_set(env)
        assert meta["backend_expr"]["op"] == "retrieval_ref"
        refs.add(meta["backend_expr"]["ref"])
        report["expression_bytes"] = len(json.dumps(meta["backend_expr"]))
        assert meta["exact_size"] == len(members)
        assert meta["retrieval_receipt"]["candidate_count"] == len(members)
        assert gt not in meta["members"] and len(meta["members"]) < len(members)
        report["preview_size"] = len(meta["members"])
        proof = env.agent.gfunc.backend_expr_membership(meta["backend_expr"], [gt])
        assert proof["complete"] and proof["matched_ids"] == [gt]
        view = SchemaView.from_dict(env.agent._current.state["schema_navigation"]["entity_set:" + internal]["view"])
        observed = {binding.entry_id for binding in view.bindings if binding.availability != "empty"}
        assert view.inventory_complete and relation in observed
        report.update(gt_beyond_preview=True, unique_gt_relation_in_complete_tree=True,
                      inventory_binding_count=len(view.bindings), inventory_complete=view.inventory_complete)
        _success(env, "Count", from_set=display)
        assert env.agent._current.state["last_count_value"] == len(members)
        report["complete_count"] = env.agent._current.state["last_count_value"]
        hop = {"name": "ForwardHop", "args": {"from_set": display, "rel": relation, "k": 1}}
        expansions = _disclose(env, hop)
        assert expansions, "the fixture must exercise public Expand actions"
        _success(env, hop["name"], **hop["args"])
        hop_meta = _last_set(env)[2]
        hopped = env.agent.gfunc.materialize_backend_expr(hop_meta["backend_expr"], sample_limit=2)
        assert hopped["status"] == "ok" and not hopped["members_limited"] and hopped["members"] == [target]
        report["expand_actions"] = expansions
        report["hop_result_count"] = 1
        report["passed"] = True
        assert all(not agent.llm.calls for agent in created)
    except Exception as exc:
        report["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        graph._cur.execute(f"SPARQL CLEAR GRAPH <{graph_uri}>")
        cursor = graph._conn.cursor()
        # Recover refs even when the final tool failed after registration but
        # before publishing its set. Bounds contain this fixture's random ID.
        prefix = NS + "m.rt_e2e_" + suffix + "_"
        cursor.execute(f"SELECT DISTINCT RESULT_ID FROM {MEMBER_TABLE} WHERE MEMBER_URI >= ? AND MEMBER_URI < ?",
                       prefix, prefix[:-1] + "`")
        refs.update(str(row[0]) for row in cursor.fetchall())
        for ref in refs:
            cursor.execute(f"DELETE FROM {MEMBER_TABLE} WHERE RESULT_ID = ?", ref)
            cursor.execute(f"DELETE FROM {RESULT_TABLE} WHERE RESULT_ID = ?", ref)
        cursor.close()
        for agent in created:
            agent.entity_retrieval.close()
        report["fixture_graph_cleared"] = True
        report_path.parent.mkdir(exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
