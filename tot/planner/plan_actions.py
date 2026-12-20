from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from tot.protocol.actions import ActionSchemaError, action_registry
from tot.protocol.identity import (
    named_references_enabled, unique_public_selection, public_class_selection_proof,
    normalize_resource_name, question_identity_mentions,
)
from tot.protocol.intents import (
    ClassReference,
    IdentityReference,
    FeatureReference,
    FilterIntent,
    ObservationLiteral,
    PublicLiteral,
    SemanticActionIntent,
    UnsupportedGoldOnly,
    coerce_value_source,
)


def _identity(value: Any) -> Any:
    return value


def _empty_members(_set_ref: Any) -> Sequence[Any]:
    return ()


def _false(_set_ref: Any) -> bool:
    return False


def _text(value: Any) -> str:
    return str(value or "").strip()


def retrieval_root_steps(plan_steps: Sequence[Mapping[str, Any]]):
    """The source entity roots shared by alignment and offline consumers."""
    for position, step in enumerate(plan_steps):
        kind = _text(step.get("kind")).lower()
        project = step.get("project") or {}
        if kind == "retrieve" or (kind == "project" and isinstance(project, Mapping)
                                   and project.get("source") == "named_entities"):
            yield position, step


class RetrievalPlanAdaptationError(ValueError):
    """A source guard cannot safely migrate to candidate-set retrieval."""


def adapt_plan_for_retrieval(
    plan_steps: Sequence[Mapping[str, Any]],
    constraint_records: Sequence[Mapping[str, Any]],
    *,
    starting_point_policy: str,
) -> List[Dict[str, Any]]:
    """Preserve source answer guards when singleton roots become candidates.

    Only compiler-attested entity-anchor inequality constraints are eligible.
    The source PlanIR, UIDs and output bindings stay unchanged; consumers
    execute this copy through the existing same-path Compare action.
    """
    steps = copy.deepcopy(list(plan_steps))
    if starting_point_policy != "retrieve_tree":
        return steps
    guards = [record for record in constraint_records
              if record.get("lowering_kind") == "answer_anchor_inequality"]
    if not guards:
        return steps
    by_alias = {_text(step.get("produces")): step for step in steps if step.get("produces")}
    by_uid = {str(step.get("uid")): step for step in steps}

    def binding_paths(source: str, anchor: str) -> List[List[str]]:
        found: List[List[str]] = []
        pending = [[source]]
        while pending:
            path = pending.pop()
            alias = path[-1]
            if alias == anchor:
                found.append(path)
                continue
            step = by_alias.get(alias)
            if step is None:
                continue
            kind = _text(step.get("kind")).lower()
            requires = list(step.get("requires") or ())
            if kind == "intersect":
                children = (step.get("intersect") or {}).get("sets") or requires
            elif kind in {"hop", "filter", "compare", "project", "sort", "orderby", "order_by"}:
                # Only the positive input carries joint witnesses. A Union
                # does not prove that a particular anchor occurs on each row.
                children = requires[:1]
            else:
                children = []
            pending.extend(path + [child] for child in children if child not in path)
        if len(found) not in {1, 2} or len({tuple(path) for path in found}) != len(found):
            raise RetrievalPlanAdaptationError("retrieval_anchor_binding_unavailable_or_ambiguous")
        return found

    def prove_positive_scope(source: str) -> None:
        pending, visited = [source], set()
        while pending:
            alias = pending.pop()
            if alias in visited:
                continue
            visited.add(alias)
            node = by_alias.get(alias) or {}
            kind = _text(node.get("kind")).lower()
            requires = list(node.get("requires") or ())
            if kind in {"retrieve", "classset"} and not requires:
                continue
            if kind not in {"hop", "filter", "intersect"}:
                raise RetrievalPlanAdaptationError("retrieval_anchor_binding_unavailable_or_ambiguous")
            _, references = plan_step_set_references(node)
            config = node.get("filter") or {}
            if (references != requires or (kind != "intersect" and len(references) != 1)
                    or config.get("dynamic_bounds") or config.get("value_from")):
                raise RetrievalPlanAdaptationError("retrieval_anchor_binding_unavailable_or_ambiguous")
            pending.extend(references)

    def unused_identifier(base: str, existing: Mapping[str, Any]) -> str:
        while base in existing:
            base += "_"
        return base

    grouped: Dict[str, List[Mapping[str, Any]]] = {}
    for record in guards:
        uid = _text(record.get("lowered_plan_step"))
        if record.get("status") != "lowered" or not uid:
            raise RetrievalPlanAdaptationError("retrieval_anchor_guard_source_unbound")
        grouped.setdefault(uid, []).append(record)
    for uid, records in grouped.items():
        step = by_uid.get(uid)
        if step is None or step.get("kind") != "diff":
            raise RetrievalPlanAdaptationError("retrieval_anchor_guard_source_step_mismatch")
        sets = list((step.get("diff") or {}).get("sets") or step.get("requires") or ())
        if len(sets) != 2 or len({_text(record.get("value")) for record in records}) != 1:
            raise RetrievalPlanAdaptationError("retrieval_anchor_guard_requires_single_root")
        anchor_step = by_alias.get(sets[1]) or {}
        anchor_id = _text((anchor_step.get("retrieve") or {}).get("anchor_id")).removeprefix("ns:")
        if (anchor_step.get("kind") != "retrieve"
                or any(_text(record.get("value")).removeprefix("ns:") != anchor_id
                       or record.get("owner_var") != step.get("bound_var") for record in records)):
            raise RetrievalPlanAdaptationError("retrieval_anchor_guard_source_root_mismatch")
        paths = binding_paths(sets[0], sets[1])
        path = paths[0]
        source = sets[0]
        if len(paths) == 2:
            # Both occurrences must denote the same chosen root, not two
            # independent members of its widened retrieval set. Keep this
            # equality in the next Compare's expression and witness path.
            prove_positive_scope(source)
            joint_alias = unused_identifier(str(step["produces"]) + "_anchor_binding", by_alias)
            joint_uid = unused_identifier(uid + "_anchor_binding", by_uid)
            joint = {"uid": joint_uid, "kind": "compare", "produces": joint_alias,
                     "produces_type": step.get("produces_type"), "bound_var": step.get("bound_var"),
                     "requires": list(dict.fromkeys([*paths[0], *paths[1]])),
                     "compare": {"from_set": source, "mode": "same_path", "op": "==",
                                 "left_path": paths[0], "right_path": paths[1]}}
            steps.insert(steps.index(step), joint)
            by_alias[joint_alias], by_uid[joint_uid] = joint, joint
            source, path = joint_alias, [joint_alias, *path]
        step.pop("diff", None)
        step.update({"kind": "compare", "requires": list(dict.fromkeys(path)),
                     "compare": {"from_set": source, "mode": "same_path", "op": "!=",
                                 "left_path": [source], "right_path": path}})
    return steps


def plan_step_satisfaction(step: Mapping[str, Any], state: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Recognize an already-executed semantic output by exact runtime receipt.

    A class declaration may bind more than one plan output in one runtime
    action. Both offline consumers may reuse such an output, but matching the
    class alone is insufficient. No benchmark, oracle value, or backend query
    participates in this read-only proof. Other semantic kinds return no proof.
    """
    if _text(step.get("kind")).lower() not in {"classset", "class_set", "class"}:
        return None
    uid = step.get("uid")
    produces = _text(step.get("produces"))
    if uid is None or not str(uid).strip() or not produces:
        return None
    meta = (state.get("sets_meta") or {}).get(produces)
    if not isinstance(meta, Mapping) or meta.get("by_step") != uid:
        return None
    spec = step.get("classset") or step.get("class_set") or step.get("class") or {}
    if not isinstance(spec, Mapping):
        return None
    expected = _text(spec.get("type") or step.get("type"))
    actual = meta.get("actual") if isinstance(meta.get("actual"), Mapping) else {}
    actual_type = _text(actual.get("type") or meta.get("type"))
    expression = meta.get("backend_expr")
    if (not expected or actual_type != expected or not isinstance(expression, Mapping)
            or _text(expression.get("op")).lower() != "class"
            or _text(expression.get("type")) != expected):
        return None
    return {"step_uid": uid, "produces": produces, "backend_expr": copy.deepcopy(dict(expression)),
            "reason": "exact_plan_output_already_materialized"}


@dataclass(frozen=True)
class PlanActionMaterialization:
    """One offline PlanIR-step materialization result.

    ``planner_action`` may carry presentation-only metadata. Deferred semantics
    have no public action until the shared grounding planner resolves their
    explicit value source; ``wire_action`` never exposes a placeholder.
    """

    planner_action: Optional[Mapping[str, Any]]
    semantic_intent: Optional[FilterIntent | SemanticActionIntent] = None

    @property
    def wire_action(self) -> Dict[str, Any]:
        if self.planner_action is None:
            raise ValueError("semantic_action_materialization_deferred")
        return action_registry.wire_copy(self.planner_action)

    def action_options(self, view: "PlanExecutionView"):
        """Source representations; authorization and equivalence stay in grounding."""
        action = self.wire_action if self.planner_action is not None else None
        if (action and action["name"] == "Filter"
                and action["args"].get("value_type") == "entity_name"
                and isinstance(self.semantic_intent, FilterIntent)
                and isinstance(self.semantic_intent.value_source, IdentityReference)
                and view.starting_point_policy == "retrieve_tree"
                and view.resource_reference_mode == "named_v2"):
            source = self.semantic_intent.value_source
            original = copy.deepcopy(action)
            original["args"].update(value=source.public_id, value_type="entity_reference")
            # The source ID is usable only if the shared authorizer already
            # finds that exact identity in public evidence.
            yield original, FilterIntent.from_action(
                original, value_source=IdentityReference(source.public_id),
            ), {}
        yield action, self.semantic_intent, {}
        if not action or action["name"] not in {"ForwardHop", "ReverseHop"}:
            return
        args = action["args"]
        inverse = view.inverse_relation(str(args.get("rel") or ""))
        if not inverse or inverse == args.get("rel"):
            return
        alternate = {"name": "ForwardHop" if action["name"] == "ReverseHop" else "ReverseHop",
                     "args": {**copy.deepcopy(args), "rel": inverse}}
        yield alternate, None, {"kind": "declared_logical_inverse", "reference_action": action,
                                "equivalent_action": alternate}


def _resolve_value_source(source: Any, view: "PlanExecutionView") -> Any:
    """Remap only semantic source identities, never inspect feature values."""
    source = coerce_value_source(source)
    payload = source.to_dict()
    if isinstance(source, FeatureReference):
        if source.from_set:
            payload["from_set"] = view.display_set(view.resolve_ref(source.from_set))
        elif source.id:
            payload["id"] = view.normalize_entity(source.id)
        else:
            payload["ids"] = [view.normalize_entity(value) for value in source.ids]
    elif isinstance(source, ObservationLiteral):
        payload["scope_id"] = (
            view.display_set(view.resolve_ref(source.scope_id))
            if source.scope_kind == "set"
            else view.normalize_entity(source.scope_id)
        )
    return coerce_value_source(payload)


@dataclass
class PlanExecutionView:
    """Explicit state projection used to materialize a PlanIR step.

    The adapter owns PlanIR/action semantics, not denotation execution or
    prediction. Callbacks expose existing state only; this module never
    imports an agent, SFT generator, or backend implementation.
    """

    resolve_ref: Callable[[Any], Any] = _identity
    resolve_member_ref: Callable[[Any], Any] = _identity
    display_set: Callable[[Any], Any] = _identity
    members: Callable[[Any], Sequence[Any]] = _empty_members
    has_backend_expr: Callable[[Any], bool] = _false
    has_complete_set: Callable[[Any], bool] = _false
    normalize_entity: Callable[[Any], str] = lambda value: _text(value)
    label_for: Callable[[Any], str] = lambda _value: ""
    filter_value_for_wire: Callable[[Any, Any, Mapping[str, Any]], Any] = (
        lambda value, _attr, _step: value
    )
    resource_reference_mode: str = "id"
    question: str = ""
    identity_queries: Mapping[str, Any] = field(default_factory=dict)
    provided_class_selection: Callable[[str], bool] = _false
    retrieve_use_mid: bool = True
    starting_point_policy: str = "provided_roots_v1"
    retrieval_queries: Optional[Mapping[str, str]] = None

    def named_reference_is_disclosed(self, name: str, kind: str, identifier: str) -> bool:
        if kind == "classes" and self.provided_class_selection(identifier):
            return True
        if self.resource_reference_mode == "named_v2":
            if kind == "classes":
                return bool(public_class_selection_proof(self.identity_queries, identifier, name=name))
            return unique_public_selection(self.identity_queries, name, kind, identifier)
        return any(query.get("name") == name and query.get("kind") == kind
                   and any(row.get("public_id") == identifier for row in query.get("candidates") or ())
                   for query in self.identity_queries.values())
    allow_backend_only_node_feature: bool = False
    inverse_relation: Callable[[str], Optional[str]] = lambda _relation: None
    typed_action_names: Set[str] = field(
        default_factory=lambda: set(action_registry.names_for_capability("typed_actions"))
    )


def plan_step_set_references(
    step: Mapping[str, Any],
    *,
    resolve_ref: Callable[[Any], Any] = _identity,
    typed_action_names: Optional[Iterable[str]] = None,
) -> Tuple[str, List[str]]:
    """Return direct set references consumed by one normalized PlanIR step."""

    kind = _text(step.get("kind")).lower()
    refs: List[str] = []

    def append_ref(value: Any) -> None:
        resolved = resolve_ref(value)
        if isinstance(resolved, str) and resolved:
            refs.append(resolved)

    requires = list(step.get("requires") or ())
    fallback = requires[-1] if requires else None
    if kind == "hop":
        cfg = step.get("hop") or {}
        append_ref(cfg.get("bind_from") or cfg.get("from_set") or (fallback if "src" not in cfg else None))
    elif kind == "filter":
        cfg = step.get("filter") or {}
        append_ref(cfg.get("from_set") or fallback)
        source = cfg.get("value_source") or (cfg.get("value_sources") or {}).get("args.value")
        if source:
            source = coerce_value_source(source)
            if isinstance(source, FeatureReference) and source.from_set:
                append_ref(source.from_set)
        bounds = cfg.get("dynamic_bounds") or {}
        if isinstance(bounds, Mapping) and bounds.get("reference_set"):
            append_ref(bounds["reference_set"])
    elif kind in {"sort", "orderby", "order_by"}:
        cfg = step.get("sort") or step.get("orderby") or step.get("order_by") or step.get("order") or {}
        append_ref(cfg.get("from_set") or fallback)
    elif kind == "topk":
        cfg = step.get("topk") or {}
        append_ref(cfg.get("from_set") or fallback)
    elif kind in {"union", "intersect", "diff"}:
        raw_sets = (step.get(kind) or {}).get("sets") or requires
        if not isinstance(raw_sets, (list, tuple)):
            raw_sets = [raw_sets]
        for value in raw_sets:
            append_ref(value)
    elif kind in {"node_feature", "node_feature_scan"}:
        cfg = step.get("node_feature_scan") or step.get("node_feature") or {}
        append_ref(cfg.get("from_set") or cfg.get("id") or fallback)
    elif kind == "count":
        cfg = step.get("count") or {}
        append_ref(cfg.get("from_set") or fallback)
    else:
        names = set(typed_action_names or action_registry.names_for_capability("typed_actions"))
        by_kind = {name.lower(): name for name in names}
        canonical_name = by_kind.get(kind)
        cfg = step.get(kind) or {}
        if canonical_name and isinstance(cfg, Mapping):
            wire_cfg = {key: value for key, value in cfg.items() if key != "value_sources"}
            for reference in action_registry.set_references(canonical_name, wire_cfg):
                append_ref(reference.value)
            for raw_source in (cfg.get("value_sources") or {}).values():
                source = coerce_value_source(raw_source)
                if isinstance(source, FeatureReference) and source.from_set:
                    append_ref(source.from_set)
    return kind, refs


def remap_plan_step_references(
    step: Mapping[str, Any],
    *,
    resolve_ref: Callable[[Any], Any] = _identity,
    resolve_member_ref: Optional[Callable[[Any], Any]] = None,
    remap_outputs: bool = False,
) -> Dict[str, Any]:
    """Bind a PlanIR step without rewriting literals or schema identifiers."""
    out = copy.deepcopy(dict(step))
    kind = _text(out.get("kind")).lower()
    out["requires"] = [resolve_ref(ref) for ref in out.get("requires") or ()]
    if remap_outputs and out.get("produces"):
        out["produces"] = resolve_ref(out["produces"])
    member_ref = resolve_member_ref or resolve_ref
    typed = {name.lower(): name for name in action_registry.names_for_capability("typed_actions")}
    if kind in typed:
        cfg = out.get(kind) or {}
        sources = cfg.get("value_sources")
        cfg = action_registry.remap_set_references(
            typed[kind], {key: value for key, value in cfg.items() if key != "value_sources"}, resolve_ref,
        )
        if sources is not None:
            cfg["value_sources"] = sources
        out[kind] = cfg
    else:
        config_keys = {
            "hop": ("hop",), "filter": ("filter",),
            "sort": ("sort", "orderby", "order_by", "order"),
            "orderby": ("orderby", "sort", "order_by", "order"),
            "order_by": ("order_by", "sort", "orderby", "order"),
            "topk": ("topk",), "count": ("count",),
            "node_feature": ("node_feature", "node_feature_scan"),
            "node_feature_scan": ("node_feature_scan", "node_feature"),
            "union": ("union",), "intersect": ("intersect",), "diff": ("diff",),
        }
        config_key = next((key for key in config_keys.get(kind, ()) if isinstance(out.get(key), Mapping)), "")
        cfg = out.get(config_key) if config_key else None
        if isinstance(cfg, dict):
            for key in ("from_set", "bind_from", "id"):
                if key in cfg:
                    cfg[key] = member_ref(cfg[key])
            if "sets" in cfg:
                cfg["sets"] = [resolve_ref(ref) for ref in cfg["sets"] or ()]
            bounds = cfg.get("dynamic_bounds")
            if isinstance(bounds, dict) and bounds.get("reference_set"):
                bounds["reference_set"] = resolve_ref(bounds["reference_set"])
    if isinstance(cfg, dict):
        view = PlanExecutionView(resolve_ref=resolve_ref)
        if cfg.get("value_source"):
            cfg["value_source"] = _resolve_value_source(cfg["value_source"], view).to_dict()
        if cfg.get("value_sources"):
            cfg["value_sources"] = {
                path: _resolve_value_source(source, view).to_dict()
                for path, source in cfg["value_sources"].items()
            }
    return out


def plan_set_view_mode(
    plan_steps: Sequence[Mapping[str, Any]],
    current_idx: Optional[int],
    set_name: str,
    *,
    resolve_ref: Callable[[Any], Any] = _identity,
    typed_action_names: Optional[Iterable[str]] = None,
) -> str:
    """Choose whether a large set needs member expansion for future actions."""

    if current_idx is None:
        return "compress"
    typed_names = set(typed_action_names or action_registry.names_for_capability("typed_actions"))
    set_level_kinds = {
        "hop",
        "union",
        "intersect",
        "diff",
        "filter",
        "sort",
        "orderby",
        "order_by",
        "topk",
        "node_feature",
        "node_feature_scan",
        "count",
    }
    set_level_kinds.update(name.lower() for name in typed_names)
    for future_step in list(plan_steps or ())[int(current_idx) + 1 :]:
        kind, refs = plan_step_set_references(
            future_step,
            resolve_ref=resolve_ref,
            typed_action_names=typed_names,
        )
        if set_name in refs and kind not in set_level_kinds:
            return "expand"
    return "compress"


def plan_bucket_ids_for_large_set(
    plan_steps: Sequence[Mapping[str, Any]],
    current_idx: Optional[int],
    set_name: str,
    bucket_specs: Sequence[Mapping[str, Any]],
    *,
    resolve_ref: Callable[[Any], Any] = _identity,
    typed_action_names: Optional[Iterable[str]] = None,
) -> List[str]:
    if plan_set_view_mode(
        plan_steps,
        current_idx,
        set_name,
        resolve_ref=resolve_ref,
        typed_action_names=typed_action_names,
    ) != "expand":
        return []
    return [
        _text(spec.get("bucket_id"))
        for spec in bucket_specs or ()
        if isinstance(spec, Mapping) and _text(spec.get("bucket_id"))
    ]


class PlanActionAdapter:
    """Unique owner of normalized PlanIR-step to public action lowering."""

    @staticmethod
    def _retrieval_query(query: Any, *, unavailable_reason="retrieval_query_unavailable") -> PlanActionMaterialization:
        """A public search proposal, never an assertion of the target identity."""
        text = _text(query)
        action = {"name": "RetrieveNode", "args": {"query": text}}
        if not text:
            # Keep unavailable labels on the existing fail-closed intent path.
            # No empty query or teacher ID becomes an executable SFT target.
            return PlanActionMaterialization(None, SemanticActionIntent(
                "RetrieveNode", action["args"],
                {"args.query": UnsupportedGoldOnly(None, unavailable_reason)},
            ))
        return PlanActionMaterialization(action)

    def materialize(
        self,
        step: Mapping[str, Any],
        view: PlanExecutionView,
    ) -> Optional[PlanActionMaterialization]:
        kind = _text(step.get("kind")).lower()
        if not kind:
            return None
        requires = list(step.get("requires") or ())
        fallback = requires[-1] if requires else None
        typed_by_kind = {name.lower(): name for name in view.typed_action_names}

        if view.starting_point_policy == "retrieve_tree":
            if next(retrieval_root_steps([step]), None) is not None:
                uid = step.get("uid")
                key = str(uid) if uid is not None else ""
                if view.retrieval_queries is None or not key or key not in view.retrieval_queries:
                    return self._retrieval_query("", unavailable_reason="retrieval_query_alignment_missing_root")
                query = view.retrieval_queries[key]
                return self._retrieval_query(query if isinstance(query, str) else "",
                    unavailable_reason="retrieval_query_alignment_invalid_query")

        if kind in typed_by_kind:
            cfg = step.get(kind) or {}
            if not isinstance(cfg, Mapping):
                cfg = {}
            wire_cfg = {key: value for key, value in cfg.items() if key != "value_sources"}
            try:
                args = action_registry.remap_set_references(
                    typed_by_kind[kind],
                    wire_cfg,
                    lambda ref: view.display_set(view.resolve_ref(ref)),
                )
            except ActionSchemaError:
                return None
            sources = {
                path: _resolve_value_source(source, view)
                for path, source in (cfg.get("value_sources") or {}).items()
            }
            for key in action_registry.resolve(typed_by_kind[kind]).value_args:
                # A starting entity name may come from the public linker
                # catalog, rather than occur verbatim in the question. Do not
                # mis-attest that origin; Registry authorization still requires
                # the exact name in question or public observation evidence.
                if typed_by_kind[kind] == "Project" and key == "name":
                    continue
                if key in args and args[key] is not None:
                    sources.setdefault(f"args.{key}", PublicLiteral(copy.deepcopy(args[key])))
            intent = SemanticActionIntent(typed_by_kind[kind], args, sources) if sources else None
            return PlanActionMaterialization(
                None if intent is not None and intent.deferred else {"name": typed_by_kind[kind], "args": args},
                semantic_intent=intent,
            )

        if kind in {"classset", "class_set", "class"}:
            cfg = step.get("classset") or step.get("class_set") or step.get("class") or {}
            type_id = _text(cfg.get("type") or step.get("type") or step.get("produces_type"))
            if not type_id:
                return None
            args = {"type": type_id}
            if view.provided_class_selection(type_id):
                # The exact ID and its catalog label are already public.
                # No backend name lookup or teacher-only label is needed.
                return PlanActionMaterialization({"name": "ClassSet", "args": args})
            if named_references_enabled(view.resource_reference_mode):
                label = _text(cfg.get("label") or view.label_for(type_id))
                if label and not view.named_reference_is_disclosed(label, "classes", type_id):
                    args = {"type": label, "value_type": "class_name"}
            intent = (SemanticActionIntent("ClassSet", args, {"args.type": IdentityReference(type_id, mention=args["type"])})
                      if args.get("value_type") == "class_name" else None)
            if view.resource_reference_mode == "named_v2" and not label:
                intent = SemanticActionIntent("ClassSet", args, {"args.type": UnsupportedGoldOnly(type_id, "named_reference_label_unavailable")})
            return PlanActionMaterialization({"name": "ClassSet", "args": args}, semantic_intent=intent)

        if kind == "count":
            cfg = step.get("count") or {}
            from_set = view.resolve_member_ref(cfg.get("from_set") or fallback)
            if not from_set:
                return None
            return PlanActionMaterialization(
                {"name": "Count", "args": {"from_set": view.display_set(from_set)}}
            )

        if kind == "retrieve":
            anchor_id = (step.get("retrieve") or {}).get("anchor_id")
            if not anchor_id:
                return None
            label = _text(view.label_for(anchor_id))
            display = label or str(anchor_id)
            keyword = str(anchor_id) if view.retrieve_use_mid else display
            return PlanActionMaterialization(
                {
                    "name": "RetrieveNode",
                    "args": {"keyword": keyword},
                    "_display_keyword": display,
                },
            )

        if kind == "hop":
            cfg = step.get("hop") or {}
            rel = _text(cfg.get("rel"))
            if not rel:
                return None
            reverse = bool(cfg.get("reverse", False))
            try:
                k = int(cfg.get("k") or 1)
            except (TypeError, ValueError):
                k = 1
            action_name = "ReverseHop" if reverse else "ForwardHop"
            explicit_set = cfg.get("bind_from") or cfg.get("from_set")
            if "src" in cfg:
                # Explicit entity intent stays entity-scoped. Authorization of
                # those IDs belongs to grounding, not this state adapter.
                if explicit_set:
                    return None
                raw_src = cfg["src"]
                if isinstance(raw_src, str):
                    raw_src = [raw_src]
                if not isinstance(raw_src, (list, tuple)) or not raw_src:
                    return None
                source_ids = [view.normalize_entity(value) for value in raw_src]
                if not all(source_ids):
                    return None
                return PlanActionMaterialization({
                    "name": action_name, "args": {"src": source_ids, "rel": rel, "k": k},
                })
            bind_from = view.resolve_member_ref(explicit_set or fallback)
            if not bind_from:
                return None
            # Existing executable expressions and proved-complete public set
            # handles use one set-level action, including empty/singleton sets.
            # Planner provenance never determines whether a source exists.
            if view.has_backend_expr(bind_from) or view.has_complete_set(bind_from):
                return PlanActionMaterialization(
                    {
                        "name": action_name,
                        "args": {
                            "from_set": view.display_set(bind_from),
                            "rel": rel,
                            "k": k,
                        },
                    }
                )
            # A preview is not an executable set. Never replace a set intent
            # with its visible subset, or steal another required set's members.
            return None

        if kind in {"sort", "orderby", "order_by"}:
            cfg = step.get("sort") or step.get("orderby") or step.get("order_by") or step.get("order") or {}
            from_set = view.resolve_member_ref(cfg.get("from_set") or fallback)
            if not from_set:
                return None
            attr = cfg.get("attr")
            direction = _text(cfg.get("dir") or "ASC").upper()
            return PlanActionMaterialization(
                {
                    "name": "OrderBy",
                    "args": {
                        "from_set": view.display_set(from_set),
                        "attr": attr,
                        "dir": direction,
                        **({"field_cast": cfg["field_cast"]} if cfg.get("field_cast") else {}),
                    },
                },
            )

        if kind == "topk":
            cfg = step.get("topk") or {}
            from_set = view.resolve_member_ref(cfg.get("from_set") or fallback)
            if not from_set:
                return None
            try:
                k = int(cfg.get("k", 1))
            except (TypeError, ValueError):
                k = 1
            args: Dict[str, Any] = {"from_set": view.display_set(from_set), "k": k}
            if bool(cfg.get("include_ties", False)):
                args["include_ties"] = True
            return PlanActionMaterialization({"name": "TopK", "args": args})

        if kind == "filter":
            cfg = step.get("filter") or {}
            from_set = view.resolve_member_ref(cfg.get("from_set") or fallback)
            if not from_set:
                return None
            attr = cfg.get("attr")
            op = cfg.get("op", "==")
            raw_source = cfg.get("value_source") or (cfg.get("value_sources") or {}).get("args.value")
            source = _resolve_value_source(raw_source, view) if raw_source else None
            deferred = isinstance(source, FeatureReference)
            value = (None if deferred else source.public_id if isinstance(source, IdentityReference)
                     else view.filter_value_for_wire(cfg.get("value"), attr, step))
            args: Dict[str, Any] = {
                "from_set": view.display_set(from_set),
                "attr": attr,
                "op": op,
            }
            if not deferred:
                args["value"] = value
            for key in ("value_type", "field_cast", "dynamic_bounds", "overlap_ops", "missing_policy"):
                if key in cfg:
                    args[key] = copy.deepcopy(cfg.get(key))
            if named_references_enabled(view.resource_reference_mode) and not deferred:
                if isinstance(source, IdentityReference):
                    question_reference = (view.starting_point_policy == "retrieve_tree"
                                          and view.resource_reference_mode == "named_v2")
                    label = _text((source.mention if question_reference else "")
                                  or cfg.get("value_label") or view.label_for(source.public_id))
                    if question_reference:
                        question = str(view.question or "")
                        mentions = question_identity_mentions(question)
                        target = normalize_resource_name(label)
                        # Labels identify an offline alignment target; only
                        # original question wording becomes the public name.
                        label = next((mention for mention in sorted(mentions)
                                      if mention in question
                                      and normalize_resource_name(mention) == target), "")
                    if label and (view.resource_reference_mode == "named_v2" or not view.named_reference_is_disclosed(label, "identities", source.public_id)):
                        args.update(value=label, value_type="entity_name")
                        source = IdentityReference(source.public_id, mention=label)
                        value = label
                    elif (not label and view.resource_reference_mode == "named_v2"
                          and not question_reference):
                        source = UnsupportedGoldOnly(source.public_id, "named_reference_label_unavailable")
                elif isinstance(source, ClassReference) and str(attr) == "pred:instance_of":
                    # KoPL FilterConcept denotes all matching concepts and descendants.
                    args.update(value=source.class_id, value_type="class_name_set")
            if isinstance(args.get("dynamic_bounds"), Mapping):
                bounds = args["dynamic_bounds"]
                if bounds.get("reference_set"):
                    bounds["reference_set"] = view.display_set(view.resolve_ref(bounds["reference_set"]))
            action = {"name": "Filter", "args": args}
            # Interval values retain their structured backend contract. They
            # are not scalar FeatureReferences or whole-column value probes.
            intent = None
            if _text(attr) != "overlap":
                if source is None:
                    class_value = any(
                        requirement.kind == "class" and requirement.path == "args.value"
                        for requirement in action_registry.schema_requirements("Filter", args)
                    )
                    source = ClassReference(str(value)) if class_value else PublicLiteral(copy.deepcopy(value))
                    if class_value and str(attr) == "pred:instance_of" and named_references_enabled(view.resource_reference_mode):
                        args["value_type"] = "class_name_set"
                intent = FilterIntent.from_action(
                    action,
                    value_source=source,
                    evidence_request=({"from_set": args["from_set"], "attr": args["attr"]}
                                      if isinstance(source, PublicLiteral) else None),
                )
            elif deferred:
                raise ValueError("feature_reference_cannot_scalarize_interval")
            return PlanActionMaterialization(None if deferred else action, semantic_intent=intent)

        if kind in {"union", "intersect", "diff"}:
            cfg = step.get(kind) or {}
            raw_sets = cfg.get("sets") or requires
            if not isinstance(raw_sets, (list, tuple)):
                raw_sets = [raw_sets]
            set_refs = [view.resolve_ref(value) for value in raw_sets if value]
            if not set_refs:
                return None
            public_sets = [view.display_set(value) for value in set_refs]
            action_name = {"union": "Union", "intersect": "Intersect", "diff": "Diff"}[kind]
            return PlanActionMaterialization(
                {"name": action_name, "args": {"sets": public_sets}},
            )

        if kind in {"node_feature", "node_feature_scan"}:
            cfg = step.get("node_feature_scan") or step.get("node_feature") or {}
            attr = cfg.get("attr") or "name"
            raw_ref = cfg.get("from_set") or cfg.get("id") or fallback
            resolved = view.resolve_member_ref(raw_ref)
            if not resolved:
                return None
            members = [_text(value) for value in view.members(resolved) if _text(value)]
            if (
                cfg.get("from_set")
                or members
                or (
                    view.allow_backend_only_node_feature
                    and view.has_backend_expr(resolved)
                )
            ):
                return PlanActionMaterialization(
                    {
                        "name": "NodeFeature",
                        "args": {"from_set": view.display_set(resolved), "attr": attr},
                    },
                )
            entity_id = view.normalize_entity(resolved)
            if entity_id.startswith(("m.", "g.", "wd:Q", "Q")):
                return PlanActionMaterialization(
                    {"name": "NodeFeature", "args": {"ids": [entity_id], "attr": attr}}
                )
            return None

        return None


plan_action_adapter = PlanActionAdapter()


__all__ = [
    "PlanActionAdapter",
    "PlanActionMaterialization",
    "PlanExecutionView",
    "RetrievalPlanAdaptationError",
    "adapt_plan_for_retrieval",
    "plan_action_adapter",
    "plan_bucket_ids_for_large_set",
    "plan_set_view_mode",
    "plan_step_satisfaction",
    "plan_step_set_references",
    "remap_plan_step_references",
    "retrieval_root_steps",
]
