import copy

from tot.agent.stage_detector import StageDetectorSteps, attest_meta


class StubAgent:
    def __init__(
        self,
        *,
        strict_write: bool = True,
        strict_hop: bool = True,
        strict_nf: bool = False,
    ):
        self.strict_write = strict_write
        self.strict_hop = strict_hop
        self.strict_nf = strict_nf

    def _safe_node_type(self, node_id):
        mapping = {"n1": "gene", "n2": "disease", "n3": "gene", "n9": "gene"}
        return mapping.get(node_id, "gene")


class ProbeBackend:
    def __init__(self, result=True):
        self.result = bool(result)
        self.calls = []

    def probe_backend_expr(self, expr):
        self.calls.append(copy.deepcopy(expr))
        return self.result


def make_state():
    return {"sets_meta": {}, "retrieved_anchors": {}}


def test_hop_attestation_enforced_with_strict_write():
    step = {
        "uid": "H1",
        "kind": "hop",
        "produces": "H1_out",
        "hop": {"rel": "relA", "reverse": False},
    }
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.reset_runtime()
    state = make_state()

    assert det.reached_milestone(state) is False

    # Wrong owner should be rejected even if metadata present.
    bad_meta = {
        "by_step": "OTHER",
        "members": ["n2"],
        "actual": {
            "kind": "hop",
            "src_ids": ["n1"],
            "rel": "relA",
            "reverse": False,
            "members": ["n2"],
        },
    }
    state["sets_meta"]["H1_out"] = bad_meta
    assert det.reached_milestone(state) is False

    # Correct attested metadata passes.
    good_meta = copy.deepcopy(bad_meta)
    good_meta["by_step"] = "H1"
    attest_meta(step, good_meta, state["sets_meta"], det.agent)
    state["sets_meta"]["H1_out"] = good_meta
    assert det.reached_milestone(state) is True

    # Tampering with members without updating proof must fail.
    tampered = copy.deepcopy(good_meta)
    tampered["members"] = ["n3"]
    state["sets_meta"]["H1_out"] = tampered
    assert det.reached_milestone(state) is False


def test_count_requires_value_under_strict():
    step = {"uid": "C1", "kind": "count", "produces": "C1_out"}
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.reset_runtime()
    state = make_state()

    meta = {"by_step": "C1", "value": 3, "actual": {"kind": "count", "value": 3}}
    attest_meta(step, meta, state["sets_meta"], det.agent)
    state["sets_meta"]["C1_out"] = meta
    assert det.reached_milestone(state) is True

    missing_value = {"by_step": "C1", "actual": {"kind": "count"}}
    attest_meta(step, missing_value, state["sets_meta"], det.agent)
    state["sets_meta"]["C1_out"] = missing_value
    assert det.reached_milestone(state) is False


def test_tie_preserving_topk_allows_more_than_k_members():
    source = {
        "members": ["m.a", "m.b", "m.c"],
        "backend_expr": {"op": "orderby", "input": {"op": "ids", "ids": ["m.a", "m.b", "m.c"]}},
    }
    step = {
        "uid": "T1",
        "kind": "topk",
        "requires": ["S0"],
        "produces": "S1",
        "topk": {"from_set": "S0", "k": 1, "include_ties": True},
    }
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.reset_runtime()
    state = make_state()
    state["sets_meta"]["S0"] = source
    meta = {
        "by_step": "T1",
        "members": ["m.a", "m.b"],
        "backend_expr": {
            "op": "topk",
            "input": source["backend_expr"],
            "k": 1,
            "include_ties": True,
        },
        "actual": {
            "kind": "topk",
            "from_set": "S0",
            "k": 1,
            "include_ties": True,
            "members": ["m.a", "m.b"],
        },
    }
    attest_meta(step, meta, state["sets_meta"], det.agent)
    state["sets_meta"]["S1"] = meta

    assert det.reached_milestone(state) is True


def test_unknown_kind_requires_effect_when_strict():
    step = {"uid": "X1", "kind": "custom", "produces": "X_out"}
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.reset_runtime()
    state = make_state()

    empty_meta = {"by_step": "X1", "actual": {"kind": "custom"}}
    attest_meta(step, empty_meta, state["sets_meta"], det.agent)
    state["sets_meta"]["X_out"] = empty_meta
    assert det.reached_milestone(state) is False

    non_empty = {
        "by_step": "X1",
        "members": ["n9"],
        "actual": {"kind": "custom", "members": ["n9"]},
    }
    attest_meta(step, non_empty, state["sets_meta"], det.agent)
    state["sets_meta"]["X_out"] = non_empty
    assert det.reached_milestone(state) is True


def test_union_requires_exact_members():
    base_plan = [
        {
            "uid": "U1",
            "kind": "union",
            "produces": "U_OUT",
            "requires": ["S1", "S2"],
            "union": {"sets": ["S1", "S2"]},
        }
    ]
    det = StageDetectorSteps(base_plan, log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.reset_runtime()
    state = make_state()
    state["sets_meta"]["S1"] = {"members": ["a", "b"]}
    state["sets_meta"]["S2"] = {"members": ["b", "c"]}

    bad_meta = {
        "by_step": "U1",
        "members": ["a"],
        "actual": {"kind": "union", "members": ["a"], "sets": ["S1", "S2"]},
    }
    state["sets_meta"]["U_OUT"] = bad_meta
    assert det.reached_milestone(state) is False

    good_meta = {
        "by_step": "U1",
        "members": ["a", "b", "c"],
        "actual": {"kind": "union", "members": ["a", "b", "c"], "sets": ["S1", "S2"]},
    }
    attest_meta(base_plan[0], good_meta, state["sets_meta"], det.agent)
    state["sets_meta"]["U_OUT"] = good_meta
    assert det.reached_milestone(state) is True


def test_filter_backend_expr_still_requires_matching_from_set_and_input_expr():
    step = {
        "uid": "F1",
        "kind": "filter",
        "produces": "F_OUT",
        "filter": {"from_set": "S1", "attr": "type.object.name", "op": "==", "value": "Alice"},
    }
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.agent.gfunc = ProbeBackend(result=True)
    det.reset_runtime()
    state = make_state()
    state["sets_meta"]["S1"] = {"members": [], "backend_expr": {"op": "ids", "ids": ["m.1"]}}
    state["sets_meta"]["S2"] = {"members": [], "backend_expr": {"op": "ids", "ids": ["m.2"]}}

    wrong_meta = {
        "by_step": "F1",
        "members": ["m.2"],
        "backend_expr": {
            "op": "filter",
            "input": {"op": "ids", "ids": ["m.2"]},
            "attr": "type.object.name",
            "filter_op": "==",
            "value": "Alice",
        },
        "actual": {
            "kind": "filter",
            "from_set": "S2",
            "attr": "type.object.name",
            "op": "==",
            "value": "Alice",
            "members": ["m.2"],
        },
    }
    attest_meta(step, wrong_meta, state["sets_meta"], det.agent)
    state["sets_meta"]["F_OUT"] = wrong_meta
    assert det.reached_milestone(state) is False

    good_meta = copy.deepcopy(wrong_meta)
    good_meta["members"] = []
    good_meta["backend_expr"]["input"] = {"op": "ids", "ids": ["m.1"]}
    good_meta["actual"]["from_set"] = "S1"
    good_meta["actual"]["members"] = []
    attest_meta(step, good_meta, state["sets_meta"], det.agent)
    state["sets_meta"]["F_OUT"] = good_meta
    assert det.reached_milestone(state) is True


def test_filter_backend_expr_accepts_ids_fallback_for_matching_members_only():
    step = {
        "uid": "F_IDS",
        "kind": "filter",
        "produces": "F_OUT",
        "filter": {"from_set": "S1", "attr": "overlap", "op": "", "value": ["a", "b", "c", "d"]},
    }
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.agent.gfunc = ProbeBackend(result=True)
    det.reset_runtime()
    state = make_state()
    state["sets_meta"]["S1"] = {"members": ["m.1", "m.2"]}

    meta = {
        "by_step": "F_IDS",
        "members": ["m.1"],
        "backend_expr": {
            "op": "filter",
            "input": {"op": "ids", "ids": ["m.1", "m.2"], "fallback_of": "S1"},
            "attr": "overlap",
            "filter_op": "",
            "value": ["a", "b", "c", "d"],
        },
        "backend_expr_exec": {"status": "ok"},
        "actual": {
            "kind": "filter",
            "from_set": "S1",
            "attr": "overlap",
            "op": "",
            "value": ["a", "b", "c", "d"],
            "members": ["m.1"],
        },
    }
    attest_meta(step, meta, state["sets_meta"], det.agent)
    state["sets_meta"]["F_OUT"] = meta
    assert det.reached_milestone(state) is True

    wrong_ids = copy.deepcopy(meta)
    wrong_ids["backend_expr"]["input"]["ids"] = ["m.2", "m.1"]
    attest_meta(step, wrong_ids, state["sets_meta"], det.agent)
    state["sets_meta"]["F_OUT"] = wrong_ids
    assert det.reached_milestone(state) is False


def test_topk_accepts_materialized_orderby_input_for_exact_current_members():
    step = {
        "uid": "T_MATERIALIZED",
        "kind": "topk",
        "produces": "T_OUT",
        "topk": {"from_set": "S1", "k": 1, "include_ties": True},
    }
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.agent.gfunc = ProbeBackend(result=True)
    det.reset_runtime()
    state = make_state()
    state["sets_meta"]["S1"] = {
        "members": ["m.1", "m.2"],
        "backend_expr": {
            "op": "orderby",
            "attr": "people.person.date_of_birth",
            "dir": "ASC",
            "input": {"op": "class", "type": "people.person"},
        },
    }
    meta = {
        "by_step": "T_MATERIALIZED",
        "members": ["m.1"],
        "backend_expr": {
            "op": "topk",
            "k": 1,
            "input": {
                "op": "orderby",
                "attr": "people.person.date_of_birth",
                "dir": "ASC",
                "input": {"op": "ids", "ids": ["m.1", "m.2"]},
            },
        },
        "backend_expr_exec": {"status": "ok"},
        "actual": {
            "kind": "topk",
            "from_set": "S1",
            "k": 1,
            "include_ties": True,
            "members": ["m.1"],
        },
    }
    attest_meta(step, meta, state["sets_meta"], det.agent)
    state["sets_meta"]["T_OUT"] = meta
    assert det.reached_milestone(state) is True

    wrong_attr = copy.deepcopy(meta)
    wrong_attr["backend_expr"]["input"]["attr"] = "people.person.date_of_death"
    attest_meta(step, wrong_attr, state["sets_meta"], det.agent)
    state["sets_meta"]["T_OUT"] = wrong_attr
    assert det.reached_milestone(state) is False

    wrong_ids = copy.deepcopy(meta)
    wrong_ids["backend_expr"]["input"]["input"]["ids"] = ["m.2", "m.1"]
    attest_meta(step, wrong_ids, state["sets_meta"], det.agent)
    state["sets_meta"]["T_OUT"] = wrong_ids
    assert det.reached_milestone(state) is False

    failed = copy.deepcopy(meta)
    failed["backend_expr_exec"]["status"] = "failed"
    attest_meta(step, failed, state["sets_meta"], det.agent)
    state["sets_meta"]["F_OUT"] = failed
    assert det.reached_milestone(state) is False


def test_filter_backend_expr_accepts_auto_set_ids_view_as_from_set():
    step = {
        "uid": "F_AUTO",
        "kind": "filter",
        "produces": "F_OUT",
        "filter": {"from_set": "S1", "attr": "metric.number", "op": "==", "value": "10"},
    }
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.agent.gfunc = ProbeBackend(result=True)
    det.reset_runtime()
    state = make_state()
    state["sets_meta"]["S1"] = {"members": ["m.1", "m.2", "m.3"]}
    state["sets_meta"]["__auto_set_0"] = {
        "members": ["m.1", "m.2"],
        "requires": ["S1"],
        "parent_set": "S1",
        "backend_expr": {"op": "ids", "ids": ["m.1", "m.2"], "fallback_of": "S1"},
    }

    meta = {
        "by_step": "F_AUTO",
        "members": ["m.2"],
        "backend_expr": {
            "op": "filter",
            "input": {"op": "ids", "ids": ["m.1", "m.2"], "fallback_of": "S1"},
            "attr": "metric.number",
            "filter_op": "==",
            "value": "10",
        },
        "backend_expr_exec": {"status": "ok"},
        "actual": {
            "kind": "filter",
            "from_set": "__auto_set_0",
            "attr": "metric.number",
            "op": "==",
            "value": "10",
            "members": ["m.2"],
        },
    }
    attest_meta(step, meta, state["sets_meta"], det.agent)
    state["sets_meta"]["F_OUT"] = meta
    assert det.reached_milestone(state) is True

    bad_view = copy.deepcopy(meta)
    bad_view["backend_expr"]["input"]["ids"] = ["m.1", "m.3"]
    attest_meta(step, bad_view, state["sets_meta"], det.agent)
    state["sets_meta"]["F_OUT"] = bad_view
    assert det.reached_milestone(state) is False


def test_helper_relation_filter_backend_expr_uses_helper_provenance():
    step = {
        "uid": "F_HELPER",
        "kind": "filter",
        "produces": "F_OUT",
        "requires": ["S2"],
        "filter": {"from_set": "S2", "attr": "id", "op": "==", "value": "ns:m.marriage"},
        "helpers": [
            {
                "op": "relation_filter",
                "relation": "people.marriage.type_of_union",
                "direction": "fwd",
                "value": "ns:m.marriage",
                "helper_from": "S1",
                "helper_to": "S3_helper",
            }
        ],
    }
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.reset_runtime()
    state = make_state()
    state["sets_meta"]["S1"] = {
        "members": ["m.marriage_cvt", "m.other_cvt"],
        "backend_expr": {"op": "ids", "ids": ["m.marriage_cvt", "m.other_cvt"]},
    }
    state["sets_meta"]["S2"] = {
        "members": ["m.marriage"],
        "backend_expr": {
            "op": "hop",
            "src_expr": {"op": "ids", "ids": ["m.marriage_cvt", "m.other_cvt"]},
            "rel": "people.marriage.type_of_union",
            "reverse": False,
            "k": 1,
        },
    }

    meta = {
        "by_step": "F_HELPER",
        "members": ["m.marriage_cvt"],
        "backend_expr": {
            "op": "helper_relation_filter",
            "plan_from_set": "S2",
            "owner_set": "S1",
            "owner_input": {"op": "ids", "ids": ["m.marriage_cvt", "m.other_cvt"]},
            "relation": "people.marriage.type_of_union",
            "direction": "fwd",
            "value": "m.marriage",
            "output_expr": {"op": "ids", "ids": ["m.marriage_cvt"], "fallback_of": "S2"},
        },
        "actual": {
            "kind": "filter",
            "from_set": "S2",
            "attr": "id",
            "op": "==",
            "value": "m.marriage",
            "members": ["m.marriage_cvt"],
            "helper_override": True,
            "helper_steps": copy.deepcopy(step["helpers"]),
        },
    }
    attest_meta(step, meta, state["sets_meta"], det.agent)
    state["sets_meta"]["F_OUT"] = meta
    assert det.reached_milestone(state) is True

    owner_actual_from = copy.deepcopy(meta)
    owner_actual_from["actual"]["from_set"] = "S1"
    attest_meta(step, owner_actual_from, state["sets_meta"], det.agent)
    state["sets_meta"]["F_OUT"] = owner_actual_from
    assert det.reached_milestone(state) is True

    state["sets_meta"]["__auto_set_0"] = {
        "members": ["m.marriage_cvt", "m.other_cvt"],
        "requires": ["S1"],
        "parent_set": "S1",
        "backend_expr": {
            "op": "ids",
            "ids": ["m.marriage_cvt", "m.other_cvt"],
            "fallback_of": "S1",
        },
    }
    auto_owner = copy.deepcopy(meta)
    auto_owner["backend_expr"]["plan_from_set"] = "__auto_set_0"
    auto_owner["backend_expr"]["owner_set"] = "__auto_set_0"
    auto_owner["backend_expr"]["owner_input"] = {
        "op": "ids",
        "ids": ["m.marriage_cvt", "m.other_cvt"],
        "fallback_of": "S1",
    }
    auto_owner["actual"]["from_set"] = "__auto_set_0"
    attest_meta(step, auto_owner, state["sets_meta"], det.agent)
    state["sets_meta"]["F_OUT"] = auto_owner
    assert det.reached_milestone(state) is True

    wrong_actual_from = copy.deepcopy(meta)
    wrong_actual_from["actual"]["from_set"] = "S9"
    attest_meta(step, wrong_actual_from, state["sets_meta"], det.agent)
    state["sets_meta"]["F_OUT"] = wrong_actual_from
    assert det.reached_milestone(state) is False

    wrong_relation = copy.deepcopy(meta)
    wrong_relation["backend_expr"]["relation"] = "people.marriage.spouse"
    attest_meta(step, wrong_relation, state["sets_meta"], det.agent)
    state["sets_meta"]["F_OUT"] = wrong_relation
    assert det.reached_milestone(state) is False

    wrong_owner = copy.deepcopy(meta)
    wrong_owner["backend_expr"]["owner_set"] = "S2"
    attest_meta(step, wrong_owner, state["sets_meta"], det.agent)
    state["sets_meta"]["F_OUT"] = wrong_owner
    assert det.reached_milestone(state) is False

    wrong_output = copy.deepcopy(meta)
    wrong_output["backend_expr"]["output_expr"]["ids"] = ["m.other_cvt"]
    attest_meta(step, wrong_output, state["sets_meta"], det.agent)
    state["sets_meta"]["F_OUT"] = wrong_output
    assert det.reached_milestone(state) is False


def test_intersect_backend_expr_inputs_must_match_required_sets():
    step = {
        "uid": "I1",
        "kind": "intersect",
        "produces": "I_OUT",
        "requires": ["S1", "S2"],
        "intersect": {"sets": ["S1", "S2"]},
    }
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.agent.gfunc = ProbeBackend(result=True)
    det.reset_runtime()
    state = make_state()
    state["sets_meta"]["S1"] = {"members": [], "backend_expr": {"op": "ids", "ids": ["m.1"]}}
    state["sets_meta"]["S2"] = {"members": [], "backend_expr": {"op": "ids", "ids": ["m.2"]}}

    bad_meta = {
        "by_step": "I1",
        "members": ["m.x"],
        "backend_expr": {
            "op": "intersect",
            "inputs": [{"op": "ids", "ids": ["m.2"]}, {"op": "ids", "ids": ["m.1"]}],
        },
        "actual": {"kind": "intersect", "sets": ["S1", "S2"], "members": ["m.x"]},
    }
    attest_meta(step, bad_meta, state["sets_meta"], det.agent)
    state["sets_meta"]["I_OUT"] = bad_meta
    assert det.reached_milestone(state) is False

    good_meta = copy.deepcopy(bad_meta)
    good_meta["backend_expr"]["inputs"] = [{"op": "ids", "ids": ["m.1"]}, {"op": "ids", "ids": ["m.2"]}]
    attest_meta(step, good_meta, state["sets_meta"], det.agent)
    state["sets_meta"]["I_OUT"] = good_meta
    assert det.reached_milestone(state) is True


def test_intersect_backend_expr_accepts_ids_fallback_per_required_set():
    step = {
        "uid": "I_IDS",
        "kind": "intersect",
        "produces": "I_OUT",
        "requires": ["S1", "S2"],
        "intersect": {"sets": ["S1", "S2"]},
    }
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.agent.gfunc = ProbeBackend(result=True)
    det.reset_runtime()
    state = make_state()
    state["sets_meta"]["S1"] = {"members": ["m.1", "m.2"]}
    state["sets_meta"]["S2"] = {"members": ["m.2", "m.3"]}

    meta = {
        "by_step": "I_IDS",
        "members": ["m.2"],
        "backend_expr": {
            "op": "intersect",
            "inputs": [
                {"op": "ids", "ids": ["m.1", "m.2"], "fallback_of": "S1"},
                {"op": "ids", "ids": ["m.2", "m.3"], "fallback_of": "S2"},
            ],
        },
        "backend_expr_exec": {"status": "ok"},
        "actual": {"kind": "intersect", "sets": ["S1", "S2"], "members": ["m.2"]},
    }
    attest_meta(step, meta, state["sets_meta"], det.agent)
    state["sets_meta"]["I_OUT"] = meta
    assert det.reached_milestone(state) is True

    swapped = copy.deepcopy(meta)
    swapped["backend_expr"]["inputs"] = list(reversed(swapped["backend_expr"]["inputs"]))
    attest_meta(step, swapped, state["sets_meta"], det.agent)
    state["sets_meta"]["I_OUT"] = swapped
    assert det.reached_milestone(state) is False


def test_missing_proof_rejected_under_strict_write():
    step = {
        "uid": "H2",
        "kind": "hop",
        "produces": "H2_out",
        "hop": {"rel": "relA", "reverse": False},
    }
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.reset_runtime()
    state = make_state()
    meta_without_proof = {
        "by_step": "H2",
        "members": ["n2"],
        "actual": {
            "kind": "hop",
            "src_ids": ["n1"],
            "rel": "relA",
            "reverse": False,
            "members": ["n2"],
        },
    }
    state["sets_meta"]["H2_out"] = meta_without_proof
    assert det.reached_milestone(state) is False


def test_retrieve_auto_attaches_meta_and_proof():
    step = {
        "uid": "R1",
        "kind": "retrieve",
        "produces": "R_out",
        "retrieve": {"anchor_id": "A123"},
    }
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent(strict_nf=False)
    det.reset_runtime()
    state = make_state()
    state["retrieved_anchors"]["A123"] = True

    assert det.reached_milestone(state) is True
    meta = state["sets_meta"].get("R_out")
    assert meta is not None
    assert meta.get("by_step") == "R1"
    assert meta.get("proof"), "retrieve step should generate proof"
    actual = meta.get("actual") or {}
    assert actual.get("members") == ["A123"]
    assert actual.get("ids") == ["A123"]


def _typed_meta(step, *, args, members=None, value_marker=None, status="ok"):
    kind = str(step["kind"])
    meta = {
        "by_step": step["uid"],
        "members": list(members or []),
        "exact_size": len(members or []),
        "backend_expr": {
            "op": "snapshot",
            "kind": "entity_set",
            "items": list(members or []),
        },
        "backend_expr_exec": {
            "attempted": True,
            "status": status,
        },
        "actual": {
            "kind": kind,
            "args": copy.deepcopy(args),
            **copy.deepcopy(args),
            "members": list(members or []),
        },
    }
    if value_marker is not None:
        meta["value"] = value_marker
        meta["actual"]["value"] = value_marker
    return meta


def test_matchfact_attestation_checks_schema_direction_and_source():
    step = {
        "uid": "K1",
        "kind": "matchfact",
        "produces": "S1",
        "requires": ["S0"],
        "matchfact": {
            "from_set": "S0",
            "scope": "relation",
            "key": "rel:director",
            "direction": "forward",
            "output": "other",
        },
    }
    state = make_state()
    state["sets_meta"]["S0"] = {
        "members": ["Q1"],
        "backend_expr": {"op": "snapshot", "kind": "entity_set", "items": ["Q1"]},
    }
    good_args = copy.deepcopy(step["matchfact"])
    good = _typed_meta(step, args=good_args, members=["Q2"])
    ok, reason, _ = attest_meta(step, good, state["sets_meta"], StubAgent())
    assert ok is True
    assert reason == ""

    wrong_key = _typed_meta(
        step,
        args={**good_args, "key": "rel:cast member"},
        members=["Q3"],
    )
    ok, reason, _ = attest_meta(step, wrong_key, state["sets_meta"], StubAgent())
    assert ok is False
    assert reason == "key_mismatch"

    wrong_direction = _typed_meta(
        step,
        args={**good_args, "direction": "backward"},
        members=["Q3"],
    )
    ok, reason, _ = attest_meta(
        step, wrong_direction, state["sets_meta"], StubAgent()
    )
    assert ok is False
    assert reason == "direction_mismatch"


def test_typed_exact_empty_is_an_attested_execution():
    step = {
        "uid": "K_EMPTY",
        "kind": "matchfact",
        "produces": "S1",
        "requires": ["S0"],
        "matchfact": {
            "from_set": "S0",
            "scope": "attribute",
            "key": "attr:publication date",
            "value": "1998-04-09",
            "op": "=",
            "output": "fact",
        },
    }
    state = make_state()
    state["sets_meta"]["S0"] = {
        "members": ["Q1"],
        "backend_expr": {"op": "snapshot", "kind": "entity_set", "items": ["Q1"]},
    }
    meta = _typed_meta(step, args=step["matchfact"], status="empty")
    meta["exact_size"] = 0
    ok, reason, proof = attest_meta(step, meta, state["sets_meta"], StubAgent())
    assert ok is True
    assert reason == ""
    assert proof


def test_backend_attested_empty_filter_and_intersect_complete_kqapro_branches():
    class EmptyAlignmentGraph:
        empty_results_are_valid_alignment = True

    agent = StubAgent()
    agent.gfunc = EmptyAlignmentGraph()
    state = make_state()
    state["sets_meta"]["S0"] = {
        "members": ["Q1"],
        "backend_expr": {"op": "snapshot", "kind": "entity_set", "items": ["Q1"]},
    }

    filter_step = {
        "uid": "F_EMPTY",
        "kind": "filter",
        "produces": "S1",
        "requires": ["S0"],
        "filter": {
            "from_set": "S0",
            "attr": "pred:instance_of",
            "op": "==",
            "value": "actor",
        },
    }
    filter_meta = {
        "by_step": "F_EMPTY",
        "members": [],
        "backend_expr": {
            "op": "filter",
            "input": state["sets_meta"]["S0"]["backend_expr"],
            "attr": "pred:instance_of",
            "operator": "==",
            "value": "actor",
        },
        "backend_expr_exec": {
            "attempted": True,
            "status": "empty",
            "members_count": 0,
        },
        "actual": {
            "kind": "filter",
            "from_set": "S0",
            "attr": "pred:instance_of",
            "op": "==",
            "value": "actor",
            "src_ids": ["Q1"],
            "members": [],
        },
    }
    ok, reason, proof = attest_meta(
        filter_step, filter_meta, state["sets_meta"], agent
    )
    assert ok is True
    assert reason == ""
    assert proof
    filter_meta["proof"] = proof
    state["sets_meta"]["S1"] = filter_meta

    state["sets_meta"]["S2"] = {
        "members": ["Q2"],
        "backend_expr": {"op": "snapshot", "kind": "entity_set", "items": ["Q2"]},
    }
    intersect_step = {
        "uid": "I_EMPTY",
        "kind": "intersect",
        "produces": "S3",
        "requires": ["S1", "S2"],
        "intersect": {"sets": ["S1", "S2"]},
    }
    intersect_meta = {
        "by_step": "I_EMPTY",
        "members": [],
        "backend_expr": {
            "op": "intersect",
            "inputs": [
                state["sets_meta"]["S1"]["backend_expr"],
                state["sets_meta"]["S2"]["backend_expr"],
            ],
        },
        "backend_expr_exec": {
            "attempted": True,
            "status": "empty",
            "members_count": 0,
        },
        "actual": {
            "kind": "intersect",
            "sets": ["S1", "S2"],
            "members": [],
        },
    }
    ok, reason, proof = attest_meta(
        intersect_step, intersect_meta, state["sets_meta"], agent
    )
    assert ok is True
    assert reason == ""
    assert proof


def test_project_and_aggregate_attestation_check_semantic_args():
    project_step = {
        "uid": "P1",
        "kind": "project",
        "produces": "S0",
        "requires": [],
        "project": {"source": "named_entities", "name": "France"},
    }
    wrong_project = _typed_meta(
        project_step,
        args={"source": "named_entities", "name": "Germany"},
        members=["Q183"],
    )
    ok, reason, _ = attest_meta(project_step, wrong_project, {}, StubAgent())
    assert ok is False
    assert reason == "name_mismatch"

    aggregate_step = {
        "uid": "A1",
        "kind": "aggregate",
        "produces": "S1",
        "requires": ["S0"],
        "aggregate": {"from_set": "S0", "op": "count"},
    }
    state = {
        "S0": {
            "members": ["Q1", "Q2"],
            "backend_expr": {
                "op": "snapshot",
                "kind": "entity_set",
                "items": ["Q1", "Q2"],
            },
        }
    }
    wrong_aggregate = _typed_meta(
        aggregate_step,
        args={"from_set": "S0", "op": "sum"},
        value_marker=2,
    )
    ok, reason, _ = attest_meta(
        aggregate_step, wrong_aggregate, state, StubAgent()
    )
    assert ok is False
    assert reason == "op_mismatch"


def test_typed_execution_proof_ignores_presentation_summary():
    step = {
        "uid": "P_STABLE",
        "kind": "project",
        "produces": "S0",
        "requires": [],
        "project": {"source": "named_entities", "name": "Washington, D.C."},
    }
    meta = _typed_meta(
        step,
        args=step["project"],
        members=["Q61"],
    )

    first_ok, first_reason, first_proof = attest_meta(
        step, meta, {}, StubAgent()
    )
    meta["actual"]["summary"] = "Project"
    second_ok, second_reason, second_proof = attest_meta(
        step, meta, {}, StubAgent()
    )

    assert first_ok is True
    assert second_ok is True
    assert first_reason == second_reason == ""
    assert first_proof == second_proof


def test_filter_execution_proof_ignores_large_set_view_policy():
    step = {
        "uid": "F_LARGE",
        "kind": "filter",
        "produces": "S1",
        "requires": ["S0"],
        "filter": {
            "from_set": "S0",
            "attr": "pred:instance_of",
            "op": "==",
            "value": "human",
        },
    }
    state = make_state()
    members = [f"Q{i}" for i in range(74)]
    state["sets_meta"]["S0"] = {
        "members": members,
        "backend_expr": {
            "op": "snapshot",
            "kind": "entity_set",
            "items": members,
        },
    }
    meta = {
        "by_step": "F_LARGE",
        "members": members,
        "backend_expr": {
            "op": "filter",
            "input": state["sets_meta"]["S0"]["backend_expr"],
            "attr": "pred:instance_of",
            "operator": "==",
            "value": "human",
        },
        "actual": {
            "kind": "filter",
            "from_set": "S0",
            "attr": "pred:instance_of",
            "op": "==",
            "value": "human",
            "src_ids": members,
            "members": members,
        },
    }
    ok, reason, proof = attest_meta(step, meta, state["sets_meta"], StubAgent())
    assert ok is True
    assert reason == ""
    assert proof
    state["sets_meta"]["S1"] = meta

    # These fields are computed after persistence and later changed by
    # SetView. They describe prompt policy, not the executed Filter.
    meta["actual"].update(
        {
            "large_set_gate": True,
            "large_set_gate_reason": "member_count",
            "detail_estimated_chars": 12000,
            "detail_rich_node_count": 74,
        }
    )
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.reset_runtime()

    assert det.reached_milestone(state) is True
