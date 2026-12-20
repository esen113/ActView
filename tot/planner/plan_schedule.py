"""Conservative scheduling of immutable PlanIR nodes for a linear history.

This owner only permutes nodes. Action lowering, schema prerequisites and
authorization remain with their existing owners; a schedule is not a proof
that a plan fits the public window after real Expand actions are inserted.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Sequence

from tot.planner.plan_actions import (
    PlanExecutionView, plan_action_adapter, plan_step_set_references,
)
from tot.protocol.actions import action_registry
from tot.protocol.intents import FeatureReference
from tot.protocol.planning import PlanBundle


SCHEDULE_VERSION = "schema_branch_order_v1"


def _dependencies(steps: Sequence[Mapping[str, Any]]):
    producers = {}
    uids = set()
    for index, step in enumerate(steps):
        uid, output = step.get("uid"), step.get("produces")
        if not uid or uid in uids or not isinstance(output, str) or not output:
            raise ValueError("invalid_node_identity")
        if output in producers:
            raise ValueError("multiple_output_writers")
        uids.add(uid)
        producers[output] = index

    dependencies, schema_parents = [], []
    # Inspect semantic descriptors without fetching labels, values or members.
    view = PlanExecutionView(has_backend_expr=lambda _: True, has_complete_set=lambda _: True)
    for index, step in enumerate(steps):
        _, refs = plan_step_set_references(step)
        refs = list(dict.fromkeys([*(step.get("requires") or ()), *refs]))
        if any(ref not in producers for ref in refs):
            raise ValueError("unknown_dependency")
        parents = tuple(producers[ref] for ref in refs)
        if any(parent >= index for parent in parents):
            raise ValueError("non_topological_input")
        dependencies.append(parents)

        materialized = plan_action_adapter.materialize(step, view)
        if materialized is None:
            raise ValueError("unsupported_action_descriptor")
        intent = materialized.semantic_intent
        descriptor = materialized.planner_action or (intent.schema_action() if intent else None)
        if descriptor is None:
            raise ValueError("missing_action_descriptor")
        requirements = list(action_registry.schema_requirements_for(descriptor))
        source = intent.value_source if intent else None
        if isinstance(source, FeatureReference) and source.from_set:
            # A deferred value read needs its own public schema as well as the
            # target Filter's schema. Do not treat it as a handle-only parent.
            requirements.extend(action_registry.schema_requirements_for({
                "name": "NodeFeature", "args": {"from_set": source.from_set, "attr": source.attr},
            }))
        scopes = {producers[r.scope_id] for r in requirements if r.scope_id in producers}
        if not scopes.issubset(parents):
            raise ValueError("schema_dependency_missing")
        schema_parents.append(scopes)
    return dependencies, schema_parents


def schedule_plan_steps(steps: Sequence[Mapping[str, Any]]) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Return a stable permutation or the unchanged input with a reason.

    Finish independent branches before their handle-only joins. When a node
    also needs a parent's schema, produce that parent last. Preserve operand
    order among equally ranked parents (especially answer minus exclusions).

    Reject the entire proposal if any schema edge acquires a new intervening
    node. This stronger-than-distance guard protects shared prefixes and does
    not assume that one PlanIR node is one public action.
    """
    original = tuple(range(len(steps)))
    try:
        dependencies, schema_parents = _dependencies(steps)
    except (ValueError, TypeError, KeyError) as exc:
        return original, {"status": "unchanged", "reason": "dependency_analysis_failed", "detail": str(exc)}

    consumed = {parent for parents in dependencies for parent in parents}
    order, seen = [], set()
    # Iterative DFS avoids adding a recursion limit to otherwise valid plans.
    for sink in original:
        if sink in consumed:
            continue
        stack = [(sink, False)]
        while stack:
            index, expanded = stack.pop()
            if index in seen:
                continue
            if expanded:
                seen.add(index)
                order.append(index)
                continue
            stack.append((index, True))
            parents = sorted(dependencies[index], key=lambda p: p in schema_parents[index])
            stack.extend((parent, False) for parent in reversed(parents))

    proposed = tuple(order)
    if proposed == original:
        return original, {"status": "unchanged", "reason": "already_branch_local"}
    positions = {node: position for position, node in enumerate(proposed)}
    if (sorted(proposed) != list(original) or proposed[-1] != original[-1]
            or any(positions[p] >= positions[i] for i, parents in enumerate(dependencies) for p in parents)):
        return original, {"status": "unchanged", "reason": "invalid_proposed_dataflow"}

    regressions, removed = [], 0
    for child, parents in enumerate(schema_parents):
        for parent in sorted(parents):
            before = set(range(parent + 1, child))
            after = set(proposed[positions[parent] + 1:positions[child]])
            added = after - before
            if added:
                regressions.append({"producer_uid": steps[parent]["uid"], "consumer_uid": steps[child]["uid"],
                                    "added_intervening_uids": [steps[i]["uid"] for i in sorted(added)]})
            removed += len(before - after)
    if regressions:
        return original, {"status": "unchanged", "reason": "would_extend_schema_lifetime", "blocked_edges": regressions}
    if not removed:
        return original, {"status": "unchanged", "reason": "no_schema_locality_gain"}
    return proposed, {"status": "reordered", "reason": "branch_local_schema_consumption",
                      "removed_intervening_nodes": removed}


def schedule_plan_bundle(bundle: PlanBundle) -> PlanBundle:
    """Schedule the canonical execution view, retaining the source compiler view.

    Compiler pipeline/native text stay intact for source-query diagnostics.
    Only ``bundle.linear`` is an execution schedule. Metadata is offline and
    never supplies schema evidence, action arguments or hints to the model.
    """
    if not bundle.executable or not bundle.linear:
        return bundle
    previous = bundle.extensions.get("execution_schedule")
    if (isinstance(previous, Mapping) and previous.get("version") == SCHEDULE_VERSION
            and previous.get("scheduled_uids") == [step.get("uid") for step in bundle.linear]):
        return bundle
    order, diagnostics = schedule_plan_steps(bundle.linear)
    linear = tuple(bundle.linear[index] for index in order)
    metadata = {"version": SCHEDULE_VERSION, "scope": "bundle.linear", **diagnostics,
                "compiler_uids": [step.get("uid") for step in bundle.linear],
                "scheduled_uids": [step.get("uid") for step in linear]}
    return replace(bundle, linear=linear, extensions={**bundle.extensions, "execution_schedule": metadata})
