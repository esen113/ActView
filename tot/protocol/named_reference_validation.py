"""Offline acceptance of name predicates; never part of runtime resolution.

The oracle ID is used to reject non-equivalent training labels, never to pick
a name match, repair its result, or supply a public Observation.
"""
from copy import deepcopy
from typing import Mapping


def validate_scoped_filter_equivalence(backend, action: Mapping, source_id: str, source_expr: Mapping) -> dict:
    receipt = {"contract": "scoped_name_filter_equivalence_v1", "complete": False,
               "equivalent": False, "reason": "named_filter_equivalence_incomplete"}
    if not source_expr:
        return receipt
    try:
        named_args = deepcopy(dict(action["args"]))
        exact_args = {**named_args, "value": source_id, "value_type": "entity_reference"}
        results = [backend.execute_setop_expr("Filter", args, [source_expr], sample_limit=1)
                   for args in (named_args, exact_args)]
        if any(result.get("status") not in {"ok", "empty"} or not result.get("backend_expr")
               for result in results):
            return receipt
        exprs = [result["backend_expr"] for result in results]
        snapshot = getattr(backend, "complete_result_snapshot", None)
        if callable(snapshot):
            exprs = [snapshot(expr) for expr in exprs]
        # Frozen fact backends return complete snapshots even when the public
        # member preview is limited. Compare fact provenance too: equal entity
        # sets with different edge witnesses need not give equal qualifiers.
        if all(expr.get("op") == "snapshot" for expr in exprs):
            def denotation(expr):
                items = set(expr.get("items") or ())
                return (expr.get("kind"), items,
                        {key: set(value) for key, value in (expr.get("item_facts") or {}).items()
                         if key in items and value})
            equal = denotation(exprs[0]) == denotation(exprs[1])
            receipt.update(complete=True, equivalent=equal, basis="complete_members_and_facts")
        elif all(result.get("members_limited") is False for result in results):
            receipt.update(complete=True, equivalent=set(results[0]["members"]) == set(results[1]["members"]),
                           basis="complete_members")
        else:
            # Both directed differences are counted over executable FULL input
            # expressions; a matching one-item preview is never a proof.
            counts = [backend.count_backend_expr({"op": "diff", "inputs": pair})
                      for pair in (exprs, list(reversed(exprs)))]
            if any(row.get("status") != "ok" or type(row.get("value")) is not int
                   or row["value"] < 0 for row in counts):
                return receipt
            receipt.update(complete=True, equivalent=all(row["value"] == 0 for row in counts),
                           basis="full_symmetric_difference", difference_counts=[row["value"] for row in counts])
        receipt["reason"] = "" if receipt["equivalent"] else "named_filter_result_not_equivalent"
    except Exception as exc:
        # Offline diagnostics stay outside the model input. Transport failures
        # cannot convert into either an empty result or an equality certificate.
        receipt["error_type"] = type(exc).__name__
    return receipt
