"""Public text and authority must agree for data, typed values and schema."""
import copy

import pytest

from tests.test_schema_graphagent_v2 import agent_state, _commit_observation, _authorization
from tot.protocol.evidence import EvidenceFrontierBuilder, ObservationRecord
from tot.protocol.prompt_contract import ObservationPresentationPolicy
from tot.protocol.results import result_contract


POLICY = ObservationPresentationPolicy(effective="compact_v1")


@pytest.fixture
def compact_agent(agent_state):
    agent, state = agent_state
    agent.observation_presentation = POLICY
    agent._label_cache = {}
    agent.g_evidence = {}
    state["last_set_id"] = "Ssmall"
    return agent, state


@pytest.mark.parametrize("count", [0, 1, 8, 9, 500])
def test_result_member_publication_is_complete_or_hidden(count):
    items = [f"entity.{i}" for i in range(count)]
    original = {"kind": "entity_set", "items": items, "exact_size": count,
                "size_exact": True, "limited": False, "status": "ok"}
    publication = result_contract.publication(display_id="S0", result=original, policy=POLICY)
    text = "\n".join(publication["lines"])
    if count <= 8:
        assert [row["id"] for row in publication["shown_members"]] == items
        assert all(item in text for item in items)
    else:
        assert not publication["shown_members"] and not publication["record"].get("preview_items")
        assert all(item not in text for item in items)
        explicit = result_contract.publication(display_id="S0", result=original, policy=POLICY, explicit_members=True)
        assert [row["id"] for row in explicit["shown_members"]] == items
    assert original["items"] == items and len(items) == count


def test_complete_values_use_returned_snapshot_preserving_units_order_and_duplicates():
    items = [{"value": i // 2, "type": "quantity", "unit": "metre" if i % 2 else "centimetre"} for i in range(500)]
    result = {"kind": "value_set", "items": items[:3], "exact_size": 500,
              "size_exact": True, "limited": True, "status": "ok",
              "backend_expr": {"op": "snapshot", "kind": "value_set", "items": items}}
    before = copy.deepcopy(result)
    publication = result_contract.publication(display_id="S0", result=result, policy=POLICY)
    assert publication["record"]["preview_items"] == items
    assert "Values: complete | count=500" in publication["lines"]
    assert result == before
    # Partial transport without a complete snapshot cannot attest a full read.
    result.pop("backend_expr")
    partial = result_contract.publication(display_id="S0", result=result, policy=POLICY)
    assert "Values: incomplete | count=3" in partial["lines"]
    assert len(partial["record"]["preview_items"]) == 3


@pytest.mark.parametrize("kind,value", [("scalar", 0), ("boolean", False), ("scalar", "long-value-" * 1000)])
def test_atomic_values_are_not_truncated_or_confused_with_empty(kind, value):
    result = {"kind": kind, "value": value, "items": [], "exact_size": 0,
              "size_exact": True, "limited": False, "status": "ok"}
    publication = result_contract.publication(display_id="S0", result=result, policy=POLICY)
    assert publication["record"]["value"] == value
    assert "feature_reads" not in publication["record"]
    assert "Relations" not in "\n".join(publication["lines"])
    if isinstance(value, str):
        assert value in "\n".join(publication["lines"])


def test_only_proven_complete_empty_value_projection_gets_empty_answer_receipt():
    result = {"kind": "value_set", "items": [], "exact_size": 0,
              "size_exact": True, "limited": False, "status": "empty"}
    good = result_contract.publication(display_id="S0", result=result, policy=POLICY)
    assert good["record"]["feature_reads"]["value"]["complete"]
    for patch in ({"kind": "entity_set"}, {"status": "failed"}, {"size_exact": False},
                  {"limited": True}, {"value": ""}):
        other = result_contract.publication(display_id="S0", result={**result, **patch}, policy=POLICY)
        assert "feature_reads" not in other["record"]


def test_runtime_hides_legacy_member_previews_from_text_and_evidence(compact_agent):
    agent, state = compact_agent
    meta = state["sets_meta"]["Ssmall"]
    meta.update(members=[f"entity.{i}" for i in range(500)], size=500, exact_size=500,
                samples=["SECRET PREVIEW entity.499"], op="hop", summary="ForwardHop(S0, rel.r0)")
    agent._evidence_touch_node("entity.499")
    agent._evidence_record_set_members("Ssmall", ["entity.499"])
    output = agent._compose_observation(state, fallback_lines=["legacy result entity.499"])
    assert "entity.499" not in output and "SECRET PREVIEW" not in output
    pending = agent._pending_step_evidence
    assert not pending["shown_nodes"]
    assert pending["shown_sets"]["Ssmall"]["visible_member_ids"] == []
    assert ObservationRecord.render_blocks(pending["presentation_blocks"]) == output
    evidence = EvidenceFrontierBuilder.from_observation_records(
        entries=[{"observation_id": "O1", **pending}], question=agent.question,
    )
    assert "entity.499" not in evidence.entities
    assert len(agent.gfunc.inventory_calls) == 1
    assert len(meta["members"]) == 500


@pytest.mark.parametrize("count", [1, 500, 2000])
def test_runtime_sample_count_is_a_lower_bound_without_cardinality_proof(compact_agent, count):
    agent, state = compact_agent
    meta = state["sets_meta"]["Ssmall"]
    expr = {"op": "class", "type": "test.complete_population"}
    meta.update(op="hop", members=[f"m.sample{i}" for i in range(count)], size=count,
                members_limited=True, backend_expr=expr,
                backend_expr_exec={"status": "ok", "members_limited": True})
    meta.pop("exact_size", None)
    meta.pop("size_exact", None)
    output = agent._compose_observation(state)
    assert f"size=>={count}" in output and f"size={count} (exact)" not in output
    assert "Execution: complete" in output
    assert "Members: hidden; operations use the complete execution scope." in output
    assert not agent._pending_step_evidence["shown_nodes"]
    downstream, _ = agent._backend_expr_for_set_or_members(state, "Ssmall")
    assert downstream == expr and downstream.get("op") != "ids"
    assert meta["members_limited"] and len(meta["members"]) == count


@pytest.mark.parametrize("operand", [0, False, "entity.target", ["field.start", "field.end", "2020", "2021"]])
def test_filter_operand_is_not_the_result_value(compact_agent, operand):
    agent, state = compact_agent
    meta = state["sets_meta"]["Ssmall"]
    meta.update(op="filter", value=operand, members=["entity.a"], size=1)
    output = agent._compose_observation(state)
    assert "kind=entity_set" in output and "Schema scope: Ssmall entities" in output
    assert "\nValue:" not in output
    assert agent._pending_step_evidence["typed_results"][0]["kind"] == "entity_set"


def test_legacy_count_has_scalar_result_kind():
    assert result_contract.kind_for_set_meta({"op": "count", "value": 0}) == "scalar"


def test_auxiliary_label_cache_cannot_change_publication(compact_agent):
    agent, state = compact_agent
    state["sets_meta"]["Ssmall"].update(members=["entity.a"], size=1)
    cold = agent._compose_observation(state)
    agent._label_cache["entity.a"] = "UNPUBLISHED PLANNER LABEL"
    warm = agent._compose_observation(state)
    assert cold == warm
    assert "UNPUBLISHED" not in warm
    assert "\nSchema scope:" in warm
    agent.g_evidence["entity.a"] = {"name": "Returned name"}
    public = agent._compose_observation(state)
    assert 'label="Returned name"\nSchema scope:' in public


def test_immutable_backend_identity_is_independent_of_auxiliary_cache(compact_agent):
    from tot.agent.kqapro_graph_funcs import KQAProGraphFuncs
    agent, _ = compact_agent
    backend = KQAProGraphFuncs(kb_data={
        "concepts": {"Q1": {"name": "Club", "instanceOf": []}},
        "entities": {"Q2": {"name": "Example club", "instanceOf": ["Q1"],
                              "attributes": [], "relations": []}}})
    agent.gfunc = backend
    def forbidden(*args, **kwargs):
        pytest.fail("identity rendering must not hydrate nodes or scan features")
    backend._get_node_data = forbidden
    backend.get_feature = forbidden
    before = agent._compact_identity_metadata("Q2")
    agent._label_cache["Q2"] = "PLANNER CACHE LABEL"
    assert agent._compact_identity_metadata("Q2") == before == {
        "id": "Q2", "label": "Example club", "node_type": ["Q1"]}


def test_block_separator_survives_refresh_and_retirement():
    blocks = [{"text": "result"}, {"prefix": "\n", "text": "schema"},
              {"prefix": "\n", "text": "control"}]
    assert ObservationRecord.render_blocks(blocks) == "result\nschema\ncontrol"
    blocks[1]["text"] = "refreshed schema"
    assert ObservationRecord.render_blocks(blocks) == "result\nrefreshed schema\ncontrol"
    blocks[1]["text"] = ""
    assert ObservationRecord.render_blocks(blocks) == "result\ncontrol"


@pytest.mark.parametrize("kind", ["fact_set", "binding_table"])
@pytest.mark.parametrize("count", [0, 1, 500])
def test_fact_and_binding_results_keep_columns_and_witness_associations(kind, count):
    rows = [{"subject": f"entity.{i}", "fact": f"fact.{i}",
             "value": {"value": i, "unit": "metre"}} for i in range(count)]
    columns = [{"name": "subject", "type": "entity"}, {"name": "fact", "type": "fact"},
               {"name": "value", "type": "quantity", "unit": "metre"}]
    original = {"kind": kind, "items": rows[:3], "exact_size": count,
                "size_exact": True, "limited": count > 3, "status": "ok",
                "schema": columns, "frontier": {"columns": [c["name"] for c in columns]},
                "backend_expr": {"op": "snapshot", "kind": kind, "items": rows}}
    before = copy.deepcopy(original)
    public = result_contract.publication(display_id="S0", result=original, policy=POLICY,
                                         source_text="MatchFact(from_set=S1)")
    assert original == before
    assert public["record"]["schema"] == columns
    assert public["record"]["frontier"] == original["frontier"]
    assert not public["shown_members"]  # row witnesses are not entity membership
    if count <= POLICY.member_limit:
        assert public["record"]["preview_items"] == rows
    else:
        assert "preview_items" not in public["record"]
        assert not any("entity.499" in line for line in public["lines"])
        assert len(original["backend_expr"]["items"]) == 500


def test_runtime_discloses_explicit_selected_members_without_per_member_schema(compact_agent):
    agent, state = compact_agent
    meta = state["sets_meta"]["Ssmall"]
    members = [f"entity.{i:03}" for i in range(500)]
    meta.update(members=members, size=500, exact_size=500, op="select_set_buckets",
                selected_bucket_ids=["tb_00"], parent_set="S0")
    output = agent._compose_observation(state)
    assert all(member in output for member in members)
    assert agent._pending_step_evidence["shown_sets"]["Ssmall"]["visible_member_ids"] == members
    assert output.count("Schema scope: Ssmall entities") == 1
    assert len(agent.gfunc.inventory_calls) == 1


def test_entity_and_matching_fact_schema_keep_separate_scopes(compact_agent):
    agent, state = compact_agent
    state["sets_meta"]["Ssmall"]["item_facts"] = {"entity.a": ["fact.1"]}
    text = agent._compose_observation(state)
    assert "Schema scope: Ssmall entities" in text and "Schema scope: Ssmall facts" in text
    assert "qual.year" in text and "Features [facts; qualifiers]" in text
    record = agent._pending_step_evidence["shown_sets"]["Ssmall"]
    assert {payload["scope"]["kind"] for payload in record["schema_frontiers"]} == {"entity_set", "fact_set"}
    assert len(agent.gfunc.inventory_calls) == 2


def test_expand_raw_delta_effective_snapshot_and_restore_share_one_authority(compact_agent):
    agent, state = compact_agent
    state["last_set_id"] = "S0"
    initial_text = agent._compose_observation(state)
    initial = _commit_observation(agent, state, initial_text)
    initial["raw"] = initial_text
    actions = [
        {"name": "Expand", "args": {"from_set": "S0", "category_ids": ["field.metrics"]}},
        {"name": "Expand", "args": {"from_set": "S0", "category_ids": ["field.metrics.p02"]}},
    ]
    first_raw = None
    for step, action in enumerate(actions, 2):
        agent._step_no = step
        agent._evidence_reset_for_step(step)
        raw = agent._handle_expand_action(action, state)[0]
        record = _commit_observation(agent, state, raw, action)
        record["raw"] = raw
        agent._post_action_relation_expand_compress(action, state)
        assert record["raw"] == raw
        if step == 2:
            first_raw = raw
            saved_state, saved_runtime = copy.deepcopy(state), agent._snapshot_expand_runtime_state()
        else:
            assert "field.f0" not in raw and "field.f2" in raw
            assert "field.f0" in record["text"] and "field.f2" in record["text"]
    for field in ("field.f0", "field.f2"):
        assert _authorization(agent, state, {"name": "NodeFeature", "args": {"from_set": "S0", "attr": field}}).allowed
    assert not _authorization(agent, state, {"name": "NodeFeature", "args": {"from_set": "S0", "attr": "field.f4"}}).allowed
    assert initial["raw"] == initial_text and "field.f2" not in initial_text
    active = [entry for entry in agent._obs_entries if not entry.get("compressed")]
    schema_copies = sum("Schema scope: S0 entities" in entry["text"] for entry in active)
    assert schema_copies == 1
    state.clear()
    state.update(saved_state)
    agent._restore_expand_runtime_state(saved_runtime)
    assert not _authorization(agent, state, {"name": "NodeFeature", "args": {"from_set": "S0", "attr": "field.f2"}}).allowed
    assert any(entry["raw"] == first_raw for entry in agent._obs_entries)


def test_schema_failure_does_not_publish_half_a_dual_scope(compact_agent, monkeypatch):
    agent, state = compact_agent
    state["sets_meta"]["Ssmall"]["item_facts"] = {"entity.a": ["fact.1"]}
    original = agent._record_schema_surface
    def fail_second(surface, **kwargs):
        if surface["scope"]["kind"] == "fact_set":
            raise ValueError("fixture_schema_failure:hidden-future-field")
        original(surface, **kwargs)
    monkeypatch.setattr(agent, "_record_schema_surface", fail_second)
    text = agent._compose_observation(state)
    assert "Schema unavailable: fixture_schema_failure" in text
    assert "hidden-future-field" not in text and "field.f0" not in text
    assert "schema_frontier" not in agent._pending_step_evidence["shown_sets"]["Ssmall"]


def test_expanding_one_scope_retires_only_its_copy_in_dual_scope_result(compact_agent):
    agent, state = compact_agent
    state["last_set_id"] = "S0"
    state["sets_meta"]["S0"]["item_facts"] = {"entity.a": ["fact.1"]}
    original = agent._compose_observation(state)
    initial = _commit_observation(agent, state, original)
    agent._step_no = 2
    agent._evidence_reset_for_step(2)
    action = {"name":"Expand", "args":{"from_set":"S0", "category_ids":["field.metrics"]}}
    raw = agent._handle_expand_action(action, state)[0]
    latest = _commit_observation(agent, state, raw, action)
    agent._post_action_relation_expand_compress(action, state)
    assert "Schema scope: S0 entities" not in initial["text"]
    assert "Schema scope: S0 facts" in initial["text"]
    assert "entity.a" in initial["text"] and "qual.year" in initial["text"]
    assert "Schema scope: S0 entities" in latest["text"]
    assert _authorization(agent, state, {"name":"NodeFeature", "args":{"from_set":"S0", "attr":"field.f0"}}).allowed
    fact_payload = initial["shown_sets"]["S0"]["schema_frontier"]
    assert fact_payload["scope"]["kind"] == "fact_set"
    assert initial["shown_sets"]["S0"]["visible_member_ids"] == ["entity.a"]


def test_expandseq_partial_refresh_keeps_other_scope_once(compact_agent):
    agent, state = compact_agent
    for set_id in ("S0", "S1"):
        state["last_set_id"] = set_id
        _commit_observation(agent, state, agent._compose_observation(state))
        agent._step_no += 1
        agent._evidence_reset_for_step(agent._step_no)
    action = {"name":"ExpandSeq", "args":{"steps":[
        {"from_set":sid, "category_ids":["field.metrics"]} for sid in ("S0", "S1")]}}
    raw = agent._handle_expand_seq_action(action, state)[0]
    assert not state.get("last_err_code")
    first = _commit_observation(agent, state, raw, action)
    agent._post_action_relation_expand_compress(action, state)
    agent._step_no += 1
    agent._evidence_reset_for_step(agent._step_no)
    follow = {"name":"Expand", "args":{"from_set":"S0", "category_ids":["field.metrics.p02"]}}
    raw = agent._handle_expand_action(follow, state)[0]
    _commit_observation(agent, state, raw, follow)
    agent._post_action_relation_expand_compress(follow, state)
    assert "Schema scope: S1 entities" in first["text"]
    assert "Schema scope: S0 entities" not in first["text"]
    current = "\n".join(r["text"] for r in agent._obs_entries if not r.get("compressed"))
    assert current.count("Schema scope: S0 entities") == 1
    assert current.count("Schema scope: S1 entities") == 1


def test_fixed_catalog_entry_keeps_real_roots_without_a_second_inventory(compact_agent):
    from tot.protocol.catalog import SchemaScope
    from tot.protocol.schema_display import render_schema_frontier
    agent, state = compact_agent
    surface = agent._schema_surface(state, SchemaScope("catalog", "classes"))
    payload = surface["schema_frontier"]
    text = "\n".join(render_schema_frontier(payload, catalog_entry=True))
    assert "Catalog entry: catalog:classes" in text
    assert "Schema scope:" not in text and "Inventory:" not in text
    assert all(identifier in text for identifier in payload["visible_category_ids"])
    legacy = {**payload, "presentation_style":"legacy"}
    assert render_schema_frontier(legacy, catalog_entry=True) == render_schema_frontier(legacy)


def test_catalog_can_open_another_branch_after_consuming_a_class(compact_agent):
    from tot.protocol.catalog import SchemaScope
    from tot.protocol.schema_display import render_schema_frontier
    agent, state = compact_agent
    surface = agent._schema_surface(state, SchemaScope("catalog", "classes"))
    agent._record_schema_surface(surface)
    _commit_observation(agent, state, "\n".join(render_schema_frontier(surface["schema_frontier"])))
    for step, category in ((2, "classes"), (3, "classes.people")):
        agent._step_no = step
        agent._evidence_reset_for_step(step)
        action = {"name":"Expand", "args":{"catalog_scope":"classes", "category_ids":[category]}}
        raw = agent._handle_expand_action(action, state)[0]
        assert not state.get("last_err_code")
        _commit_observation(agent, state, raw, action)
        agent._post_action_relation_expand_compress(action, state)
    consume = {"name":"ClassSet", "args":{"type":"class.c0"}}
    assert _authorization(agent, state, consume).allowed
    agent._step_no = 4
    agent._post_action_relation_expand_compress(consume, state)
    next_branch = {"name":"Expand", "args":{"catalog_scope":"classes", "category_ids":["classes.places"]}}
    assert _authorization(agent, state, next_branch).allowed


def test_opening_empty_paths_keeps_small_positive_menu_in_one_current_scope(compact_agent):
    from tot.protocol.catalog import SchemaInventory, SchemaBinding
    agent, state = compact_agent
    original_inventory = agent.gfunc.schema_inventory
    def inventory(**kwargs):
        if kwargs["scope"].kind == "fact_set":
            return original_inventory(**kwargs)
        entries = tuple(agent.gfunc.taxonomy.entry(f"rel.r{i}") for i in range(3))
        bindings = (SchemaBinding("rel.r0", ("hop",), direction="forward"),
                    SchemaBinding("rel.r0", ("hop",), direction="reverse", availability="empty"),
                    *(SchemaBinding(f"rel.r{i}", ("hop",), direction="forward", availability="empty") for i in (1,2)))
        return SchemaInventory(kwargs["scope"], entries, bindings, complete=True, mode="fixed_snapshot")
    agent.gfunc.schema_inventory = inventory
    state["last_set_id"] = "S0"
    state["sets_meta"]["S0"]["item_facts"] = {"entity.a":["fact.1"]}
    initial = _commit_observation(agent, state, agent._compose_observation(state))
    agent._step_no = 2
    agent._evidence_reset_for_step(2)
    action = {"name":"Expand", "args":{"from_set":"S0", "category_ids":["relation"]}}
    raw = agent._handle_expand_action(action, state)[0]
    assert not state.get("last_err_code")
    latest = _commit_observation(agent, state, raw, action)
    agent._post_action_relation_expand_compress(action, state)
    assert "Schema scope: S0 entities" not in initial["text"]
    assert "Schema scope: S0 facts" in initial["text"]
    assert "rel.r0" in latest["text"]
    assert "reverse: hop | proven_empty" in latest["text"]
    assert _authorization(agent, state, {"name":"ForwardHop", "args":{"from_set":"S0", "rel":"rel.r0"}}).allowed
    assert not _authorization(agent, state, {"name":"ForwardHop", "args":{"from_set":"S0", "rel":"rel.r1"}}).allowed
