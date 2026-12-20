"""A registered Hop result is browsed through one set-scoped schema surface."""

import pytest

from tests.test_hop_performance_diagnostics import _fixture, _run


@pytest.mark.parametrize("batch_status", ["ok", "unsupported", "empty"])
@pytest.mark.parametrize("strict", [False, True])
def test_registered_hop_uses_set_renderer_without_member_schema_disclosure(batch_status, strict):
    agent, state, graph, _ = _fixture(batch_status=batch_status, strict=strict)
    agent._last_large_set_gate = lambda state: (None, None, None)
    agent._should_estimate_set_detail_gate = lambda *args: True

    def forbidden(*args, **kwargs):
        pytest.fail("set Hop must not enumerate or publish per-member schema")

    agent._render_relation_display_for_set = forbidden
    rendered = []

    def compose(st, **kwargs):
        rendered.append((st["last_set_id"], kwargs.get("fallback_lines", [])))
        return "set-scoped result"

    agent._compose_observation = compose
    observation, done, answer, *_ = _run(agent, state)

    assert observation == "set-scoped result" and not done and answer is None
    assert len(rendered) == 1 and rendered[0][0] == "Sresult"
    assert "Hop summary" in "\n".join(rendered[0][1])
    assert "Union:" not in rendered[0][1]
    result = state["sets_meta"]["Sresult"]
    expected = [] if batch_status == "empty" else (["m.a", "m.b"] if batch_status == "ok" else ["m.a", "m.shared", "m.b"])
    assert result["members"] == expected
    assert result["actual"]["members"] == expected
    assert result["backend_expr"]["src_expr"] == {"op": "class", "type": "test.node"}
    assert not state.get("last_err_code")
