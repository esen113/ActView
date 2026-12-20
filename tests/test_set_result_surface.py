"""Automatic set results disclose schema once; explicit browsing is separate."""

import pytest

from tests.test_schema_deferred_execution_v2 import _fixture, _run


@pytest.mark.parametrize("operation", ["Union", "Intersect", "Diff", "TopK"])
@pytest.mark.parametrize("members", [[], ["m.output"]])
def test_registered_set_result_does_not_disclose_member_schema(operation, members):
    agent, state, graph = _fixture(rows=[(mid,) for mid in members])
    for sid, mid in [("S0", "m.a"), ("S1", "m.b")]:
        source_members = list(members) if operation == "Intersect" else [mid]
        state["sets_meta"][sid] = {
            "members": source_members, "backend_expr": {"op": "ids", "ids": source_members},
        }
    agent._last_large_set_gate = lambda state: (None, None, None)
    agent._should_estimate_set_detail_gate = lambda *args: True

    def forbidden(*args, **kwargs):
        pytest.fail("automatic set result must not estimate/render member menus")

    agent._render_set_op_member_details = forbidden
    agent._estimate_member_detail_render_cost_for_members = forbidden
    calls = []

    def compose(state, fallback_lines=None):
        calls.append((state["last_set_id"], fallback_lines))
        return "one set surface"

    agent._compose_observation = compose
    args = {"from_set": "S0", "k": 1} if operation == "TopK" else {"sets": ["S0", "S1"]}
    result = _run(agent, state, operation, **args)
    assert result[0] == "one set surface"
    assert len(calls) == 1
    meta = state["sets_meta"][state["last_set_id"]]
    assert meta["members"] == meta["actual"]["members"] == members
    assert meta["backend_expr"]
    assert not state.get("last_err_code")
