from tot.planner.sql2linear_pipeline import compile_query, parse_sparql


def _steps(query: str):
    return compile_query(sparql=query).L3b_visible_steps


def test_union_shared_tail_is_hoisted_once_and_keeps_common_source_local():
    query = """
    PREFIX ns: <http://rdf.freebase.com/ns/>
    SELECT DISTINCT ?x
    WHERE {
      FILTER (?x != ns:m.0d05w3)
      {
        ns:m.0d05w3 ns:location.statistical_region.places_exported_to ?y .
        ?y ns:location.imports_and_exports.exported_to ?x .
      }
      UNION
      {
        ns:m.0d05w3 ns:location.statistical_region.places_imported_from ?y .
        ?y ns:location.imports_and_exports.imported_from ?x .
      }
      ?x ns:location.country.capital ns:m.04d_m .
    }
    """

    steps = _steps(query)
    ops = [step.op for step in steps]

    assert ops == [
        "RETRIEVE",
        "HOP",
        "HOP",
        "HOP",
        "HOP",
        "UNION",
        "RETRIEVE",
        "HOP",
        "INTERSECT",
        "DIFF",
        "NODE_FEATURE",
    ]
    capital_hops = [
        step for step in steps
        if step.op == "HOP"
        and step.args.get("pred") == "location.country.capital"
        and step.args.get("direction") == "rev"
    ]
    assert len(capital_hops) == 1
    assert steps[5].args["sets"] == ["S2", "S4"]
    assert steps[8].args["sets"] == ["S5", "S7"]



def test_union_prefix_dependency_falls_back_to_branch_local_lowering():
    query = """
    PREFIX ns: <http://rdf.freebase.com/ns/>
    SELECT DISTINCT ?x
    WHERE {
      ns:m.123 ns:foo.shared ?z .
      { ?z ns:foo.left ?x . }
      UNION
      { ?z ns:foo.right ?x . }
      ?x ns:foo.tail ns:m.999 .
    }
    """

    steps = _steps(query)
    ops = [step.op for step in steps]

    assert ops == [
        "RETRIEVE",
        "HOP",
        "HOP",
        "HOP",
        "UNION",
        "RETRIEVE",
        "HOP",
        "INTERSECT",
        "NODE_FEATURE",
    ]
    preds = [step.args.get("pred") for step in steps if step.op == "HOP"]
    assert preds.count("foo.shared") == 1
    assert "foo.left" in preds
    assert "foo.right" in preds


def test_transparent_grouped_union_preserves_shared_prefix_and_tail():
    query = """
    PREFIX ns: <http://rdf.freebase.com/ns/>
    SELECT DISTINCT ?x
    WHERE {
      ns:m.series ns:sports.sports_championship.events ?x .
      {
        { ?x ns:sports.sports_championship_event.runner_up ns:m.team . }
        UNION
        { ?x ns:sports.sports_championship_event.champion ns:m.team . }
      }
      ?x ns:time.event.start_date ?d .
    }
    """

    ast = parse_sparql(query)

    assert len(ast.unions) == 2
    assert ast.union_prefix is not None
    assert ast.union_prefix.triples == [
        ("ns:m.series", "sports.sports_championship.events", "?x")
    ]
    assert ast.union_tail is not None
    assert ast.union_tail.triples == [
        ("?x", "time.event.start_date", "?d")
    ]

    output = compile_query(sparql=query)
    assert any(step.op == "UNION" for step in output.L3b_visible_steps)



def test_generic_cse_removes_duplicate_visible_subexpressions():
    query = """
    SELECT DISTINCT ?x WHERE {
      ns:m.02mjmr ns:people.person.education ?edu .
      ns:m.02mjmr ns:people.person.education ?edu .
      ?edu ns:education.education.institution ?x .
    }
    """

    steps = _steps(query)
    assert [step.op for step in steps] == ["RETRIEVE", "HOP", "HOP", "NODE_FEATURE"]


def test_union_does_not_project_heterogeneous_branch_values():
    query = """
    PREFIX ns: <http://rdf.freebase.com/ns/>
    SELECT DISTINCT ?x
    WHERE {
      { ns:m.03s9v ns:base.argumentmaps.innovator.original_ideas ?x . }
      UNION
      { ns:m.03s9v ns:law.inventor.inventions ?x . }
      ?x ns:law.invention.inventor ns:m.03s9v .
    }
    """

    steps = _steps(query)
    preds = [step.args.get("pred") for step in steps if step.op == "HOP"]

    assert "base.argumentmaps.original_idea.discovered_during_event" not in preds
    assert preds.count("law.inventor.inventions") == 1
    produced = [step.produces for step in steps if step.produces]
    assert len(produced) == len(set(produced))
    assert [step.op for step in steps] == [
        "RETRIEVE",
        "HOP",
        "HOP",
        "UNION",
        "INTERSECT",
        "NODE_FEATURE",
    ]


def _expr_relations(expr):
    if not isinstance(expr, dict):
        return set()
    relations = {str(expr.get("rel"))} if expr.get("rel") else set()
    for key in ("src_expr", "input"):
        relations.update(_expr_relations(expr.get(key)))
    for child in expr.get("inputs") or []:
        relations.update(_expr_relations(child))
    return relations


def test_backend_proven_empty_union_branch_is_pruned_and_audited():
    query = """
    SELECT DISTINCT ?x WHERE {
      { ns:m.anchor ns:foo.left ?x . }
      UNION
      { ns:m.anchor ns:foo.right ?x . }
    }
    """

    def materialize(expr, sample_limit=1):
        relations = _expr_relations(expr)
        if "foo.left" in relations:
            return {"status": "empty", "members": [], "backend_expr": expr}
        return {"status": "ok", "members": ["m.result"], "backend_expr": expr}

    output = compile_query(
        sparql=query,
        backend_expr_materializer=materialize,
        backend_snapshot_hash="snapshot-123",
    )

    assert output.status == "executable"
    assert [step.op for step in output.L3b_visible_steps] == [
        "RETRIEVE",
        "HOP",
        "NODE_FEATURE",
    ]
    assert output.L3b_visible_steps[1].args["pred"] == "foo.right"
    assert output.source_coverage == 1.0
    left_record = next(
        record for record in output.source_clause_records if record["predicate"] == "foo.left"
    )
    assert left_record["status"] == "backend_proven_empty"
    proof = output.simplification_records[0]
    assert proof["decision"] == "collapsed_to_single_input"
    assert proof["backend_snapshot_hash"] == "snapshot-123"
    assert proof["empty_input_aliases"]


def test_union_branch_is_not_pruned_on_unsupported_or_failed_probe():
    query = """
    SELECT DISTINCT ?x WHERE {
      { ns:m.anchor ns:foo.left ?x . }
      UNION
      { ns:m.anchor ns:foo.right ?x . }
    }
    """
    baseline = compile_query(sparql=query)

    for status in ("unsupported", "failed"):
        output = compile_query(
            sparql=query,
            backend_expr_materializer=lambda expr, sample_limit=1, status=status: {
                "status": status,
                "members": [],
                "backend_expr": expr,
            },
        )
        assert any(step.op == "UNION" for step in output.L3b_visible_steps)
        assert output.simplification_records[0]["decision"] == "unchanged"
        assert output.plan_text == baseline.plan_text


def test_backend_union_prover_is_prompt_neutral_without_a_union():
    query = """
    SELECT DISTINCT ?x WHERE {
      ns:m.anchor ns:foo.left ?x .
    }
    """
    baseline = compile_query(sparql=query)
    with_prover = compile_query(
        sparql=query,
        backend_expr_materializer=lambda expr, sample_limit=1: {
            "status": "empty",
            "members": [],
            "backend_expr": expr,
        },
        backend_snapshot_hash="snapshot-123",
    )

    assert with_prover.plan_text == baseline.plan_text
    assert with_prover.L3b_visible_steps == baseline.L3b_visible_steps
    assert with_prover.simplification_records == []


def test_all_empty_union_is_retained_as_an_explicit_empty_denotation():
    query = """
    SELECT DISTINCT ?x WHERE {
      { ns:m.anchor ns:foo.left ?x . }
      UNION
      { ns:m.anchor ns:foo.right ?x . }
    }
    """
    output = compile_query(
        sparql=query,
        backend_expr_materializer=lambda expr, sample_limit=1: {
            "status": "empty",
            "members": [],
            "backend_expr": expr,
        },
    )

    assert any(step.op == "UNION" for step in output.L3b_visible_steps)
    assert output.simplification_records[0]["decision"] == "retained_all_empty"
