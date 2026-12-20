from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from tot.utils.json_fallback import safe_json_loads

RETRIEVAL_QUERY_CONTRACT = "entity_retrieval_query_v1"
from tot.protocol.literals import public_datatype_family


class ActionSchemaError(ValueError):
    pass


def _copy_json_wire_value(value: Any, path: str, ancestors: set) -> Any:
    """Copy a JSON value, allowing planner tuples only as JSON arrays."""

    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if math.isfinite(value):
            return value
        raise ActionSchemaError(f"action_wire_not_json:{path}:non_finite_number")
    if not isinstance(value, (dict, list, tuple)):
        raise ActionSchemaError(f"action_wire_not_json:{path}:unsupported_value")
    identity = id(value)
    if identity in ancestors:
        raise ActionSchemaError(f"action_wire_not_json:{path}:circular_reference")
    ancestors.add(identity)
    try:
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise ActionSchemaError(f"action_wire_not_json:{path}:non_string_key")
            return {
                key: _copy_json_wire_value(item, f"{path}.{key}", ancestors)
                for key, item in value.items()
            }
        return [
            _copy_json_wire_value(item, f"{path}[{index}]", ancestors)
            for index, item in enumerate(value)
        ]
    finally:
        ancestors.remove(identity)


@dataclass(frozen=True)
class ActionReference:
    kind: str
    path: str
    value: Any
    source_sets: Tuple[str, ...] = ()
    source_entities: Tuple[str, ...] = ()
    source_catalogs: Tuple[str, ...] = ()


@dataclass(frozen=True)
class SchemaRequirement:
    """One schema use, bound to its public scope and required capability.

    ``entry_id`` is a canonical wire identifier, never a category/page token.
    A fact scope may be an actual fact handle or the fact provenance attached
    to an entity handle.  It must not be authorized against the entity's
    unrelated outgoing relations.  Empty scope IDs remain unresolved; they
    do not imply permission to consult the global catalog.
    """

    kind: str
    path: str
    entry_id: str
    capability: str
    scope_kind: str
    scope_id: str
    direction: str = ""
    value_type: str = ""
    unit: str = ""


@dataclass(frozen=True)
class ActionSpec:
    name: str
    aliases: Tuple[str, ...] = ()
    set_scalar_args: Tuple[str, ...] = ()
    set_list_args: Tuple[str, ...] = ()
    entity_scalar_args: Tuple[str, ...] = ()
    entity_list_args: Tuple[str, ...] = ()
    relation_args: Tuple[str, ...] = ()
    field_args: Tuple[str, ...] = ()
    value_args: Tuple[str, ...] = ()
    unit_args: Tuple[str, ...] = ()
    operator_args: Tuple[str, ...] = ()
    category_args: Tuple[str, ...] = ()
    class_args: Tuple[str, ...] = ()
    bucket_args: Tuple[str, ...] = ()
    datatype_args: Tuple[str, ...] = ()
    answer_args: Tuple[str, ...] = ()
    capability: str = ""
    produces_handle: bool = False
    allowed_args: Tuple[str, ...] = ()
    required_args: Tuple[str, ...] = ()
    nested_allowed_args: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)
    prompt_help: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


BUILTIN_FIELDS = frozenset(
    {
        "id",
        "mid",
        "node_id",
        "value",
        "predicate",
        "qualifier",
        "head",
        "tail",
        "other",
        "overlap",
        "self",
        "*",
    }
)

# Public aliases for the same schema operation.  A Filter on one of these
# fields references a class, not an arbitrary literal value.
INSTANCE_OF_FIELDS = frozenset(
    {"pred:instance_of", "type.object.type", "wdt:P31"}
)


def _text(value: Any) -> str:
    return str(value or "").strip()


def _as_values(value: Any) -> List[Any]:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _extract_json_block(text: str) -> Optional[str]:
    """Return the first balanced JSON object embedded in ``text``."""

    stack: List[str] = []
    start: Optional[int] = None
    in_string = escaped = False
    for index, char in enumerate(str(text or "")):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"' and stack:
            in_string = True
            continue
        if char == "{":
            if not stack:
                start = index
            stack.append(char)
        elif char == "}":
            if stack:
                stack.pop()
            if not stack and start is not None:
                return str(text)[start : index + 1]
    return None


def _preclean_action_text(text: str) -> str:
    value = str(text or "").strip()
    # Reasoning belongs in the raw LLM trace, never in executable actions or
    # failed-action history. A truncated block has no final action channel.
    while block := re.match(r"^<(think|analysis)>\s*", value, flags=re.I):
        closing = re.search(r"</" + block[1] + r">", value[block.end():], flags=re.I)
        if closing is None:
            return ""
        value = value[block.end() + closing.end():].strip()
    value = re.sub(r"^\s*```[a-zA-Z0-9_-]*\s*", "", value)
    value = re.sub(r"\s*```\s*$", "", value)
    value = re.sub(
        r"^\s*(Action|\u52a8\u4f5c|\u884c\u52a8)\s*:\s*",
        "",
        value,
        flags=re.I,
    )
    return value.strip()


def extract_action_text(text: str) -> str:
    """Select the final action text with the same rules used by parse_wire."""
    value = _preclean_action_text(text)
    return _extract_json_block(value) or value


def _heal_action_json_braces(text: str) -> str:
    """Apply the bounded legacy repairs used for model action JSON."""

    value = str(text or "").strip()
    value = re.sub(r"^\s*(Action|\u52a8\u4f5c)\s*:\s*", "", value, flags=re.I)
    value = re.sub(r'("args"\s*:\s*)\{\s*\{', r"\1{", value)
    value = re.sub(r"\}\s*\}\s*(?=(\s*[,}\]]|\s*$))", "}", value)
    for _ in range(2):
        stripped = value.strip()
        if stripped.startswith("{{") and stripped.endswith("}}"):
            value = stripped[1:-1]
        else:
            break
    difference = value.count("{") - value.count("}")
    if 0 < difference <= 2:
        value += "}" * difference
    elif -2 <= difference < 0:
        value = "{" * (-difference) + value
    for _ in range(2):
        stripped = value.strip()
        if stripped.startswith("{{") and stripped.endswith("}}"):
            value = stripped[1:-1]
        else:
            break
    return value


class ActionRegistry:
    """Single owner for wire action schema and reference extraction."""

    def __init__(self, specs: Iterable[ActionSpec] = ()) -> None:
        self._specs: Dict[str, ActionSpec] = {}
        self._aliases: Dict[str, Tuple[str, Mapping[str, Any]]] = {}
        self._prompt_help: Dict[str, str] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: ActionSpec) -> None:
        name = _text(spec.name)
        if not name:
            raise ValueError("action_name_empty")
        existing = self._specs.get(name)
        if existing is not None and existing != spec:
            raise ValueError(f"action_already_registered:{name}")
        self._specs[name] = spec
        self._aliases[name] = (name, {})
        for alias in spec.aliases:
            alias_name = _text(alias)
            if alias_name:
                self._aliases[alias_name] = (name, {})

    def register_alias(
        self,
        alias: str,
        canonical: str,
        *,
        injected_args: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if canonical not in self._specs:
            raise KeyError(f"unknown_canonical_action:{canonical}")
        self._aliases[_text(alias)] = (canonical, copy.deepcopy(dict(injected_args or {})))

    def register_prompt_help(self, profile: str, text: str) -> None:
        key = _text(profile).lower()
        value = str(text or "")
        if not key or not value:
            raise ValueError("prompt_help_empty")
        existing = self._prompt_help.get(key)
        if existing is not None and existing != value:
            raise ValueError(f"prompt_help_already_registered:{key}")
        self._prompt_help[key] = value

    def prompt_help(self, profile: str) -> str:
        key = _text(profile).lower()
        if key not in self._prompt_help:
            raise KeyError(f"unknown_prompt_help_profile:{profile}")
        return self._prompt_help[key]

    def accepts_name(self, name: str) -> bool:
        """Return whether ``name`` is a registered canonical name or alias."""

        return _text(name) in self._aliases

    def parse_wire(self, raw: Any, *, on_repair=None) -> Dict[str, Any]:
        """Parse one model-produced wire action without consulting runtime state.

        This preserves the bounded legacy JSON repairs while making the
        registry the sole owner of which bare action wrappers are recognized.
        Structural and visibility validation remain separate operations.
        """

        def repaired(message: str) -> None:
            if callable(on_repair):
                on_repair(message)

        if isinstance(raw, Mapping):
            action = dict(raw)
            if "name" not in action:
                raise ValueError("Action JSON missing 'name'")
            args = action.get("args")
            action["args"] = dict(args) if isinstance(args, Mapping) else {}
            action["name"] = _text(action.get("name"))
            return action

        cleaned = _preclean_action_text(str(raw or ""))
        parsed = safe_json_loads(cleaned)

        def looks_like_action(value: Any) -> bool:
            return bool(
                isinstance(value, Mapping)
                and (
                    "name" in value
                    or (
                        len(value) == 1
                        and _text(next(iter(value))).lower() == "action"
                    )
                )
            )

        healed = cleaned
        if not looks_like_action(parsed):
            healed = _heal_action_json_braces(cleaned)
            parsed = safe_json_loads(healed)
        if not looks_like_action(parsed):
            embedded = _extract_json_block(healed)
            if embedded:
                parsed = safe_json_loads(embedded)
        if not isinstance(parsed, Mapping):
            raise ValueError("Action must be a dict")

        action = dict(parsed)
        if len(action) == 1 and _text(next(iter(action))).lower() == "action":
            repaired("unwrapped outer Action wrapper")
            nested = next(iter(action.values()))
            action = dict(nested) if isinstance(nested, Mapping) else nested

        if isinstance(action, Mapping) and "name" not in action and len(action) == 1:
            name, args = next(iter(action.items()))
            if self.accepts_name(str(name)) and isinstance(args, Mapping):
                action = {"name": str(name), "args": dict(args)}
                repaired(f"healed bare action wrapper for {name}")

        if not isinstance(action, Mapping) or "name" not in action:
            raise ValueError("Action JSON missing 'name'")
        output = dict(action)
        output["name"] = _text(output.get("name"))
        args = output.get("args")
        if args is None:
            output["args"] = {}
        elif not isinstance(args, Mapping):
            embedded_args = _extract_json_block(
                _heal_action_json_braces(_preclean_action_text(str(args)))
            ) or "{}"
            parsed_args = safe_json_loads(embedded_args)
            output["args"] = dict(parsed_args) if isinstance(parsed_args, Mapping) else {}
        else:
            output["args"] = dict(args)
        return output

    def resolve(self, name: str) -> ActionSpec:
        alias = self._aliases.get(_text(name))
        if alias is None:
            raise ActionSchemaError(f"unknown_action:{name}")
        return self._specs[alias[0]]

    def canonicalize(self, action: Mapping[str, Any]) -> Dict[str, Any]:
        if not isinstance(action, Mapping):
            raise ActionSchemaError("action_not_mapping")
        raw_name = _text(action.get("name"))
        alias = self._aliases.get(raw_name)
        if alias is None:
            raise ActionSchemaError(f"unknown_action:{raw_name}")
        args = action.get("args")
        if args is None:
            args = {}
        if not isinstance(args, Mapping):
            raise ActionSchemaError("action_args_not_mapping")
        canonical, injected = alias
        out_args = copy.deepcopy(dict(args))
        for key, value in injected.items():
            out_args[key] = copy.deepcopy(value)
        return {"name": canonical, "args": out_args}

    def validate_structure(self, action: Mapping[str, Any]) -> Dict[str, Any]:
        """Validate wire shape without consulting state, a backend, or a plan."""

        canonical = self.canonicalize(action)
        if "deferred_value_paths" in action:
            raise ActionSchemaError("semantic_action_materialization_deferred")
        spec = self.resolve(canonical["name"])
        args = canonical["args"]
        allowed = set(spec.allowed_args)
        if allowed:
            unknown = sorted(str(key) for key in args if str(key) not in allowed)
            if unknown:
                raise ActionSchemaError(
                    f"action_unknown_argument:{spec.name}:{','.join(unknown)}"
                )
        missing = [key for key in spec.required_args if key not in args]
        if missing:
            raise ActionSchemaError(
                f"action_missing_argument:{spec.name}:{','.join(missing)}"
            )
        required_any = tuple(spec.metadata.get("required_any") or ())
        for group in required_any:
            options = tuple(str(item) for item in (group or ()))
            if options and not any(_text(args.get(key)) for key in options):
                raise ActionSchemaError(
                    f"action_missing_any_argument:{spec.name}:{'|'.join(options)}"
                )
        if spec.name == "RetrieveNode" and "query" in args:
            if "keyword" in args:
                raise ActionSchemaError("retrieve_query_keyword_mutually_exclusive")
            if not isinstance(args["query"], str) or not args["query"].strip():
                raise ActionSchemaError("retrieve_query_empty_or_not_text")
        for parent, nested_allowed in spec.nested_allowed_args.items():
            nested = args.get(parent)
            if nested is None:
                continue
            if not isinstance(nested, Mapping):
                raise ActionSchemaError(
                    f"action_nested_argument_not_mapping:{spec.name}:{parent}"
                )
            unknown_nested = sorted(
                str(key) for key in nested if str(key) not in set(nested_allowed)
            )
            if unknown_nested:
                raise ActionSchemaError(
                    f"action_nested_unknown_argument:{spec.name}:{parent}:"
                    f"{','.join(unknown_nested)}"
                )
        from tot.protocol.identity import NAMED_REFERENCE_TYPES, named_resource_request
        if isinstance(args.get("value_type"), str) and args["value_type"] in NAMED_REFERENCE_TYPES:
            request = named_resource_request(canonical)
            if request is None or not request["name"]:
                raise ActionSchemaError("named_reference_action_invalid")
            marker = args["value_type"]
            if (spec.name in {"Filter", "MatchFact"} and str(args.get("op") or "==") not in {"=", "==", "!="}) or (marker == "class_name_set" and str(args.get("op") or "==") not in {"=", "=="}):
                raise ActionSchemaError("named_reference_operator_invalid")
            if ((spec.name == "ClassSet" and marker != "class_name")
                    or (marker == "class_name_set" and (spec.name != "Filter" or _text(args.get("attr")) not in INSTANCE_OF_FIELDS))
                    or (spec.name == "MatchFact" and marker != "entity_name")
                    or args.get("dynamic_bounds")):
                raise ActionSchemaError("named_reference_role_invalid")
        if spec.name == "Expand":
            self._validate_expand_scope(args)
        if "field_cast" in args:
            from .literals import NUMERIC_FIELD_CASTS
            if args["field_cast"] not in NUMERIC_FIELD_CASTS:
                raise ActionSchemaError("numeric_field_cast_unsupported")
            if spec.name == "Filter" and (args.get("attr") == "overlap" or args.get("op", "==") not in {"=", "==", "!=", "<", ">", "<=", ">="}):
                raise ActionSchemaError("numeric_field_cast_operator_invalid")
        if "unit_policy" in args:
            if args["unit_policy"] not in ("same_unit", "convert"):
                raise ActionSchemaError("quantity_unit_policy_invalid")
            if ("value" not in args or (spec.name == "Compare" and not args.get("from_set"))
                    or (spec.name == "MatchFact" and str(args.get("scope") or args.get("kind") or "relation").lower()
                        not in {"attribute", "attr", "qualifier", "qual"})):
                raise ActionSchemaError("quantity_unit_policy_requires_value_comparison")
        if spec.name == "Compare" and args.get("mode") == "same_path":
            if set(args) - {"from_set", "left_path", "right_path", "mode", "op"}:
                raise ActionSchemaError("same_path_comparison_arguments_invalid")
            if args.get("op") not in {"=", "==", "!="}:
                raise ActionSchemaError("same_path_comparison_operator_invalid")
            for key in ("left_path", "right_path"):
                path = args.get(key)
                if (not isinstance(path, list) or not path
                        or any(not isinstance(item, str) or not item.strip() for item in path)
                        or path[0] != args.get("from_set") or len(set(path)) != len(path)):
                    raise ActionSchemaError(f"same_path_comparison_path_invalid:{key}")
        elif spec.name == "Compare" and any(key in args for key in ("left_path", "right_path")):
            raise ActionSchemaError("binding_paths_require_same_path_mode")
        if spec.name == "Project" and args.get("mode") == "same_path":
            path = args.get("binding_path")
            if (set(args) != {"from_set", "mode", "binding_path"}
                    or not isinstance(path, list) or not path
                    or any(not isinstance(item, str) or not item.strip() for item in path)
                    or path[0] != args.get("from_set") or len(set(path)) != len(path)):
                raise ActionSchemaError("same_path_projection_path_invalid")
        elif spec.name == "Project" and "binding_path" in args:
            raise ActionSchemaError("binding_paths_require_same_path_mode")
        if spec.name == "ExpandSeq":
            steps = args.get("steps")
            if not isinstance(steps, (list, tuple)) or not steps:
                raise ActionSchemaError("expandseq_steps_invalid")
            allowed_step_args = {
                "from_set",
                "node_id",
                "node_ids",
                "catalog_scope",
                "category_id",
                "category_ids",
                "category_labels",
                "step_ids",
            }
            for index, raw_step in enumerate(steps):
                if not isinstance(raw_step, Mapping):
                    raise ActionSchemaError(f"expandseq_step_not_mapping:{index}")
                unknown_step_args = sorted(
                    str(key) for key in raw_step if str(key) not in allowed_step_args
                )
                if unknown_step_args:
                    raise ActionSchemaError(
                        f"expandseq_step_unknown_argument:{index}:"
                        f"{','.join(unknown_step_args)}"
                    )
                has_target = any(
                    any(_text(item) for item in _as_values(raw_step.get(key)))
                    for key in ("from_set", "node_id", "node_ids", "step_ids", "catalog_scope")
                )
                if not has_target:
                    raise ActionSchemaError(f"expandseq_step_missing_target:{index}")
                has_category = any(
                    any(_text(item) for item in _as_values(raw_step.get(key)))
                    for key in ("category_id", "category_ids", "category_labels")
                )
                if not has_category:
                    raise ActionSchemaError(f"expandseq_step_missing_category:{index}")
                self._validate_expand_scope(raw_step)
        return canonical

    @staticmethod
    def _validate_expand_scope(args: Mapping[str, Any]) -> None:
        if "category_labels" in args:
            labels = args["category_labels"]
            if (not isinstance(labels, list) or not labels
                    or any(not isinstance(item, str) or not item.strip() for item in labels)
                    or any(key in args for key in ("category_id", "category_ids", "name", "after"))):
                raise ActionSchemaError("expand_category_labels_invalid")
        if "name" in args:
            if (not isinstance(args["name"], str) or not args["name"].strip()
                    or args.get("catalog_scope") not in {"classes", "identities"}
                    or any(key in args for key in ("category_id", "category_ids", "from_set", "node_id", "node_ids"))
                    or ("after" in args and (not isinstance(args["after"], str) or not args["after"].strip()))):
                raise ActionSchemaError("named_reference_query_invalid")
        elif "after" in args:
            raise ActionSchemaError("named_reference_cursor_without_name")
        groups = (("from_set", "step_ids"), ("node_id", "node_ids"), ("catalog_scope",))
        active = sum(
            any(any(_text(item) for item in _as_values(args.get(key))) for key in group)
            for group in groups
        )
        if active != 1:
            raise ActionSchemaError("expand_scope_must_be_unique")
        if "catalog_scope" in args and (
            not isinstance(args["catalog_scope"], str) or not args["catalog_scope"].strip()
        ):
            raise ActionSchemaError("expand_catalog_scope_invalid")

    def wire_copy(self, action: Mapping[str, Any]) -> Dict[str, Any]:
        """Freeze the public wire payload while preserving its action alias.

        Legacy planner adapters may attach presentation-only top-level fields
        such as ``_display_keyword``. They are not part of the model action
        contract. Validation still sees the complete ``name``/``args`` pair,
        while the returned payload contains no execution or display metadata.
        Nested planner tuples become JSON arrays before execution, so training
        and JSON-parsed inference use the same public shape. Other non-JSON
        values are rejected rather than stringified or silently coerced.
        """

        self.validate_structure(action)
        payload = {
            "name": _text(action.get("name")),
            "args": (
                dict(action.get("args"))
                if isinstance(action.get("args"), Mapping)
                else {}
            ),
        }
        return _copy_json_wire_value(payload, "action", set())

    def set_references(self, name: str, args: Mapping[str, Any]) -> List[ActionReference]:
        spec = self.resolve(name)
        refs: List[ActionReference] = []
        for key in spec.set_scalar_args:
            raw = args.get(key)
            if _text(raw):
                refs.append(ActionReference("set", f"args.{key}", _text(raw)))
        for key in spec.set_list_args:
            for index, raw in enumerate(_as_values(args.get(key))):
                if _text(raw):
                    refs.append(ActionReference("set", f"args.{key}[{index}]", _text(raw)))

        if spec.name == "Filter":
            dynamic = args.get("dynamic_bounds")
            if isinstance(dynamic, Mapping) and _text(dynamic.get("reference_set")):
                refs.append(
                    ActionReference(
                        "set",
                        "args.dynamic_bounds.reference_set",
                        _text(dynamic.get("reference_set")),
                    )
                )
        if spec.name == "ExpandSeq":
            for index, step in enumerate(_as_values(args.get("steps"))):
                if not isinstance(step, Mapping):
                    continue
                step_args = step.get("args") if isinstance(step.get("args"), Mapping) else step
                raw = step_args.get("from_set")
                if _text(raw):
                    refs.append(
                        ActionReference(
                            "set",
                            f"args.steps[{index}].from_set",
                            _text(raw),
                        )
                    )
        return refs

    def entity_references(self, name: str, args: Mapping[str, Any]) -> List[ActionReference]:
        spec = self.resolve(name)
        refs: List[ActionReference] = []
        for key in spec.entity_scalar_args:
            raw = args.get(key)
            if _text(raw):
                refs.append(ActionReference("entity", f"args.{key}", _text(raw)))
        for key in spec.entity_list_args:
            for index, raw in enumerate(_as_values(args.get(key))):
                if _text(raw):
                    refs.append(
                        ActionReference("entity", f"args.{key}[{index}]", _text(raw))
                    )
        if spec.name == "Filter":
            dynamic = args.get("dynamic_bounds")
            if isinstance(dynamic, Mapping) and not _text(dynamic.get("reference_set")) and _text(dynamic.get("anchor_id")):
                refs.append(ActionReference("entity", "args.dynamic_bounds.anchor_id", _text(dynamic["anchor_id"])))
        if spec.name == "ExpandSeq":
            for index, step in enumerate(_as_values(args.get("steps"))):
                if not isinstance(step, Mapping):
                    continue
                step_args = step.get("args") if isinstance(step.get("args"), Mapping) else step
                for node_index, raw in enumerate(_as_values(step_args.get("node_ids"))):
                    if _text(raw):
                        refs.append(
                            ActionReference(
                                "entity",
                                f"args.steps[{index}].node_ids[{node_index}]",
                                _text(raw),
                            )
                        )
        return refs

    def schema_references(self, name: str, args: Mapping[str, Any]) -> List[ActionReference]:
        """Project the sole schema-use contract into generic references."""

        return [
            ActionReference(
                requirement.kind,
                requirement.path,
                requirement.entry_id,
                (requirement.scope_id,) if requirement.scope_kind in {"entity_set", "fact_set"} and requirement.scope_id else (),
                (requirement.scope_id,) if requirement.scope_kind == "entity" and requirement.scope_id else (),
                (requirement.scope_id,) if requirement.scope_kind == "catalog" and requirement.scope_id else (),
            )
            for requirement in self.schema_requirements(name, args)
        ]

    def schema_keys(self, name: str, args: Mapping[str, Any]) -> List[str]:
        """Return unique public schema references in wire order."""

        output: List[str] = []
        for reference in self.schema_references(name, args):
            value = str(reference.value)
            if value not in output:
                output.append(value)
        return output

    def schema_requirements_for(self, action: Mapping[str, Any]) -> Tuple[SchemaRequirement, ...]:
        """Read a wire action or an internal, explicitly deferred descriptor.

        Dependency metadata names missing arguments, never supplies fake
        literals. It cannot pass wire validation or grant authorization.
        """
        canonical = self.canonicalize(action)
        return self.schema_requirements(
            canonical["name"], canonical["args"],
            deferred_value_paths=action.get("deferred_value_paths", ()),
        )

    def bind_schema_references(self, action: Mapping[str, Any], resolver) -> Dict[str, Any]:
        """Canonicalize references using only caller-supplied public bindings.

        Unresolved references remain unresolved for the sole authorizer. A
        resolved field can introduce further schema uses (for example a
        class-valued Filter), so dependencies are recompiled to a fixed point.
        The same wire argument cannot bind to different IDs across scopes.
        """
        bound = self.canonicalize(action)
        if "deferred_value_paths" in action:
            bound["deferred_value_paths"] = copy.deepcopy(action["deferred_value_paths"])
        seen = set()
        while True:
            digest = json.dumps(bound, sort_keys=True, default=str)
            if digest in seen:
                raise ActionSchemaError("schema_binding_cycle")
            seen.add(digest)
            by_path: Dict[str, List[Optional[str]]] = {}
            for requirement in self.schema_requirements_for(bound):
                source = resolver(requirement)
                entry_id = _text(source.get("entry_id")) if isinstance(source, Mapping) else _text(source)
                by_path.setdefault(requirement.path, []).append(entry_id or None)
            replacements = {}
            for path, entry_ids in by_path.items():
                if len(set(item for item in entry_ids if item is not None)) > 1:
                    raise ActionSchemaError(f"schema_binding_scope_conflict:{path}")
                if all(entry_ids):
                    replacements[path] = entry_ids[0]
            rewritten = self._replace_reference_paths(bound, replacements)
            if rewritten == bound:
                return bound
            bound = rewritten

    @staticmethod
    def _replace_reference_paths(action: Mapping[str, Any], replacements: Mapping[str, str]) -> Dict[str, Any]:
        """Apply registry-generated paths uniformly, preserving list/tuple shape."""
        def replace_at(node, parts, value):
            if not parts:
                return value
            key, *remaining = parts
            if isinstance(key, int) and isinstance(node, (list, tuple)) and 0 <= key < len(node):
                items = list(node)
                items[key] = replace_at(items[key], remaining, value)
                return tuple(items) if isinstance(node, tuple) else items
            if isinstance(key, str) and isinstance(node, Mapping) and key in node:
                items = dict(node)
                items[key] = replace_at(items[key], remaining, value)
                return items
            raise ActionSchemaError("schema_reference_path_invalid")

        output = copy.deepcopy(dict(action))
        for path, value in replacements.items():
            parts = [int(index) if index else name for name, index in re.findall(r"([^\.\[\]]+)|\[(\d+)\]", path)]
            if not parts or parts[0] != "args":
                raise ActionSchemaError("schema_reference_path_invalid")
            output = replace_at(output, parts, value)
        return output

    def schema_requirements(
        self,
        name: str,
        args: Mapping[str, Any],
        *,
        deferred_value_paths: Sequence[str] = (),
    ) -> Tuple[SchemaRequirement, ...]:
        """Compile ordered, scoped schema requirements without runtime state.

        All schema reference consumers use this implementation.  Argument
        order, rather than mapping iteration order, determines prerequisites.
        Literal values, built-in projections and set algebra have no implicit
        schema-navigation dependency.
        """

        canonical = self.canonicalize({"name": name, "args": args})
        spec = self.resolve(canonical["name"])
        args = canonical["args"]
        if not isinstance(deferred_value_paths, (list, tuple)):
            raise ActionSchemaError("deferred_value_paths_invalid")
        declared_values = {f"args.{key}" for key in spec.value_args}
        if any(not isinstance(path, str) or path not in declared_values for path in deferred_value_paths):
            raise ActionSchemaError("deferred_value_path_not_declared")
        if any(path.removeprefix("args.") in args for path in deferred_value_paths):
            raise ActionSchemaError("deferred_value_already_materialized")
        has_value = "value" in args or "args.value" in deferred_value_paths
        output: List[SchemaRequirement] = []
        seen = set()
        value_type, unit = _text(args.get("value_type")), _text(args.get("unit"))
        if args.get("field_cast"):
            # With an explicit field conversion, value_type describes the
            # comparison constant, not the stored field's schema binding.
            value_type = ""

        def scopes(*keys: str, kind: str = "entity_set") -> Tuple[Tuple[str, str], ...]:
            values = tuple(dict.fromkeys(
                _text(value) for key in keys for value in _as_values(args.get(key)) if _text(value)
            ))
            return tuple((kind, value) for value in values) or ((kind, ""),)

        default_scope = scopes("from_set")
        if not args.get("from_set"):
            entities = self.entity_references(spec.name, args)
            if entities:
                default_scope = tuple(dict.fromkeys(("entity", ref.value) for ref in entities))

        def add(
            kind: str,
            path: str,
            value: Any,
            capability: str,
            bound: Optional[Tuple[Tuple[str, str], ...]] = None,
            *,
            direction: str = "",
            builtins: bool = False,
        ) -> None:
            entry_id = _text(value)
            if not entry_id or (builtins and entry_id.casefold() in BUILTIN_FIELDS):
                return
            for scope_kind, scope_id in bound if bound is not None else default_scope:
                requirement = SchemaRequirement(
                    kind, path, entry_id, capability, scope_kind, scope_id,
                    direction, value_type, unit,
                )
                if requirement not in seen:
                    seen.add(requirement)
                    output.append(requirement)

        def relation_direction(raw: Any = "forward", *, reverse: bool = False) -> str:
            return "reverse" if reverse or _text(raw).lower() in {"reverse", "backward", "rev"} else "forward"

        from tot.question_understanding import question_only_enabled
        if spec.name == "RetrieveNode" and "query" in args:
            # Query text proposes candidates; it is not an identity assertion.
            # The authorizer checks the runtime's query capability separately.
            pass
        elif spec.name == "RetrieveNode" and question_only_enabled():
            # Without linked benchmark starts, Retrieve must first disclose a
            # native identity through the same catalog as resource filters.
            add("identity", "args.keyword", args.get("keyword"), "identity_select", (("catalog", "identities"),))
        elif spec.name == "ClassSet" and args.get("value_type") != "class_name":
            add("class", "args.type", args.get("type"), "class_select", (("catalog", "classes"),))
        elif spec.name == "MatchFact":
            match_scope = _text(args.get("scope") or args.get("kind") or "relation").lower()
            if match_scope in {"qualifier", "qual"}:
                kind, capability, bound = "qualifier", "filter", scopes("from_set", kind="fact_set")
                keys = ("qualifier_key", "key")
            elif match_scope in {"attribute", "attr"}:
                kind, capability = "field", "filter" if has_value else "project"
                bound = scopes("head_set") if args.get("head_set") else default_scope
                keys = ("key", "relation", "rel", "attr")
            else:
                kind, capability = "relation", "hop"
                bound = scopes("head_set") if args.get("head_set") else default_scope
                keys = ("key", "relation", "rel", "attr")
            for key in keys:
                if _text(args.get(key)):
                    if args[key] != "*":  # Public wildcard matching is not a hidden schema key.
                        add(kind, f"args.{key}", args[key], capability, bound,
                            direction=relation_direction(args.get("direction")) if kind == "relation" else "")
                    break
        else:
            for key in spec.relation_args:
                bound = default_scope
                if spec.name in {"Compare", "Join"}:
                    side = "left_set" if key.startswith("left_") else "right_set" if key.startswith("right_") else ""
                    bound = scopes(side) if side else scopes("from_set", "left_set", "right_set")
                if spec.name in {"Compare", "Derive"}:
                    kind, capability, direction = "field", "filter" if spec.name == "Compare" else "project", ""
                else:
                    kind = "relation"
                    capability = "hop" if spec.name in {"Hop", "PathHop", "Join"} else "project"
                    direction = relation_direction(reverse=bool(args.get("reverse")))
                add(kind, f"args.{key}", args.get(key), capability, bound, direction=direction)
            for key in spec.field_args:
                kind, bound = "field", default_scope
                capability = {"Filter": "filter", "OrderBy": "order"}.get(spec.name, "project")
                if spec.name == "Project" and key == "qualifier_key":
                    kind, capability, bound = "qualifier", "qualify", scopes("from_set", kind="fact_set")
                elif spec.name == "Join":
                    bound = scopes("left_set" if key.startswith("left_") else "right_set")
                elif spec.name == "Aggregate":
                    bound = scopes("from_set", "input_sets")
                add(kind, f"args.{key}", args.get(key), capability, bound, builtins=kind == "field")

        if spec.name == "Filter":
            from tot.protocol.identity import NAMED_REFERENCE_TYPES
            if isinstance(args.get("value_type"), str) and args["value_type"] in NAMED_REFERENCE_TYPES:
                pass  # Public query capability; no previously disclosed target ID required.
            elif _text(args.get("attr")) in INSTANCE_OF_FIELDS:
                for index, value in enumerate(_as_values(args.get("value"))):
                    path = f"args.value[{index}]" if isinstance(args.get("value"), (list, tuple)) else "args.value"
                    add("class", path, value, "class_select", (("catalog", "classes"),))
            elif public_datatype_family(args.get("value_type", "")) == "resource":
                for index, value in enumerate(_as_values(args.get("value"))):
                    path = f"args.value[{index}]" if isinstance(args.get("value"), (list, tuple)) else "args.value"
                    add("identity", path, value, "identity_select", (("catalog", "identities"),))
            elif _text(args.get("attr")) == "overlap":
                for index, value in enumerate(_as_values(args.get("value"))[:2]):
                    add("field", f"args.value[{index}]", value, "filter")
                dynamic = args.get("dynamic_bounds")
                if isinstance(dynamic, Mapping):
                    reference = (
                        (("entity_set", _text(dynamic["reference_set"])),)
                        if _text(dynamic.get("reference_set"))
                        else (("entity", _text(dynamic["anchor_id"])),)
                        if _text(dynamic.get("anchor_id"))
                        else (("entity_set", ""),)
                    )
                    for key in ("start_attr", "end_attr"):
                        add("field", f"args.dynamic_bounds.{key}", dynamic.get(key), "filter", reference)

        if spec.name == "PathHop":
            def visit_path(node: Any, prefix: str, reverse: bool = False) -> None:
                if isinstance(node, Mapping):
                    reverse = reverse ^ (_text(node.get("op")).lower() in {"inverse", "reverse"})
                    key = "rel" if node.get("rel") else "relation"
                    add("relation", f"{prefix}.{key}", node.get(key), "hop",
                        direction=relation_direction(node.get("direction"), reverse=reverse or bool(node.get("reverse"))))
                    for child_key in ("item", "items", "left", "right"):
                        child = node.get(child_key)
                        if isinstance(child, (Mapping, list, tuple)):
                            visit_path(child, f"{prefix}.{child_key}", reverse)
                elif isinstance(node, (list, tuple)):
                    for index, child in enumerate(node):
                        visit_path(child, f"{prefix}[{index}]", reverse)
            visit_path(args.get("path"), "args.path")
        return tuple(output)

    def all_references(self, action: Mapping[str, Any]) -> List[ActionReference]:
        canonical = self.canonicalize(action)
        name = canonical["name"]
        args = canonical["args"]
        refs = (
            self.set_references(name, args)
            + self.entity_references(name, args)
            + self.schema_references(name, args)
        )
        spec = self.resolve(name)
        source_sets = tuple(
            ref.value for ref in self.set_references(name, args)
        )
        source_entities = tuple(
            ref.value for ref in self.entity_references(name, args)
        )
        for key in spec.value_args:
            if key in args:
                if any(
                    ref.kind in {"class", "identity"} and (ref.path == f"args.{key}" or ref.path.startswith(f"args.{key}["))
                    for ref in refs
                ):
                    continue  # Already emitted by the schema requirement owner.
                refs.append(
                    ActionReference(
                        "identity_lookup" if name == "Project" and args.get("source") == "named_entities" and key == "name" else "value",
                        f"args.{key}",
                        copy.deepcopy(args[key]),
                        source_sets,
                        source_entities,
                    )
                )
        for key in spec.unit_args:
            if key in args:
                refs.append(
                    ActionReference(
                        "unit",
                        f"args.{key}",
                        copy.deepcopy(args[key]),
                        source_sets,
                        source_entities,
                    )
                )
        for key in spec.operator_args:
            if key in args:
                refs.append(ActionReference("operator", f"args.{key}", copy.deepcopy(args[key])))
        for key in spec.category_args:
            for index, value in enumerate(_as_values(args.get(key))):
                refs.append(
                    ActionReference(
                        "category",
                        f"args.{key}[{index}]",
                        copy.deepcopy(value),
                        source_sets,
                        source_entities,
                        (_text(args["catalog_scope"]),) if _text(args.get("catalog_scope")) else (),
                    )
                )
        if spec.name in {"Expand", "ExpandSeq"}:
            steps = args.get("steps", ()) if spec.name == "ExpandSeq" else [args]
            for step_index, step in enumerate(steps):
                prefix = f"args.steps[{step_index}]" if spec.name == "ExpandSeq" else "args"
                for index, value in enumerate(step.get("category_labels") or ()):
                    refs.append(ActionReference(
                        "category_label", f"{prefix}.category_labels[{index}]", value,
                        (_text(step["from_set"]),) if step.get("from_set") else (),
                        tuple(_as_values(step.get("node_ids", step.get("node_id", ())))),
                        (_text(step["catalog_scope"]),) if step.get("catalog_scope") else (),
                    ))
        for key in spec.bucket_args:
            for index, value in enumerate(_as_values(args.get(key))):
                if _text(value):
                    refs.append(
                        ActionReference(
                            "bucket",
                            f"args.{key}[{index}]",
                            _text(value),
                            source_sets,
                        )
                    )
        for key in spec.datatype_args:
            if _text(args.get(key)):
                refs.append(
                    ActionReference(
                        "datatype",
                        f"args.{key}",
                        _text(args.get(key)),
                        source_sets,
                    )
                )
        for key in spec.answer_args:
            if key in args:
                refs.append(
                    ActionReference(
                        "answer",
                        f"args.{key}",
                        copy.deepcopy(args.get(key)),
                        source_sets,
                    )
                )
        if spec.name == "ExpandSeq":
            for index, step in enumerate(_as_values(args.get("steps"))):
                if not isinstance(step, Mapping):
                    continue
                step_args = step.get("args") if isinstance(step.get("args"), Mapping) else step
                for category_index, value in enumerate(
                    _as_values(step_args.get("category_ids"))
                ):
                    step_sets = tuple(
                        _text(item)
                        for item in _as_values(step_args.get("from_set"))
                        if _text(item)
                    )
                    step_entities = tuple(
                        _text(item)
                        for key in ("node_id", "node_ids")
                        for item in _as_values(step_args.get(key))
                        if _text(item)
                    )
                    refs.append(
                        ActionReference(
                            "category",
                            f"args.steps[{index}].category_ids[{category_index}]",
                            copy.deepcopy(value),
                            step_sets,
                            step_entities,
                            (_text(step_args["catalog_scope"]),) if _text(step_args.get("catalog_scope")) else (),
                        )
                    )
        return refs

    def remap_set_references(
        self,
        name: str,
        args: Mapping[str, Any],
        resolver,
    ) -> Dict[str, Any]:
        spec = self.resolve(name)
        out = copy.deepcopy(dict(args or {}))

        def mapped(value: Any) -> str:
            resolved = resolver(_text(value))
            if not resolved:
                raise ActionSchemaError(f"unknown_set_id:{value}")
            return str(resolved)

        for key in spec.set_scalar_args:
            if _text(out.get(key)):
                out[key] = mapped(out[key])
        for key in spec.set_list_args:
            if out.get(key) is not None:
                out[key] = [mapped(value) for value in _as_values(out.get(key))]
        if spec.name == "Filter" and isinstance(out.get("dynamic_bounds"), Mapping):
            dynamic = copy.deepcopy(dict(out["dynamic_bounds"]))
            if _text(dynamic.get("reference_set")):
                dynamic["reference_set"] = mapped(dynamic["reference_set"])
            out["dynamic_bounds"] = dynamic
        if spec.name == "ExpandSeq":
            steps = []
            for step in _as_values(out.get("steps")):
                if not isinstance(step, Mapping):
                    steps.append(copy.deepcopy(step))
                    continue
                item = copy.deepcopy(dict(step))
                target = item.get("args") if isinstance(item.get("args"), Mapping) else item
                target = copy.deepcopy(dict(target))
                if _text(target.get("from_set")):
                    target["from_set"] = mapped(target["from_set"])
                if isinstance(item.get("args"), Mapping):
                    item["args"] = target
                else:
                    item = target
                steps.append(item)
            out["steps"] = steps
        return out

    def names(self) -> Tuple[str, ...]:
        return tuple(sorted(self._specs))

    def names_for_capability(self, capability: str) -> Tuple[str, ...]:
        key = _text(capability)
        return tuple(
            sorted(
                spec.name
                for spec in self._specs.values()
                if _text(spec.capability) == key
            )
        )

    def public_action_names(
        self,
        *,
        profile: Any = None,
        include_typed: Optional[bool] = None,
        include_classset: bool = False,
        include_finish: bool = True,
    ) -> Tuple[str, ...]:
        """Return the stable public action order used by prompt contracts."""

        names: List[str] = [
            "RetrieveNode",
            "ForwardHop",
            "ReverseHop",
            "NodeFeature",
            "Filter",
            "OrderBy",
            "TopK",
            "Union",
            "Intersect",
            "Diff",
            "SetView",
            "SelectSetBuckets",
            "Expand",
            "ExpandSeq",
        ]
        if include_typed is None:
            capabilities = set(getattr(profile, "capabilities", ()) or ())
            include_typed = "typed_actions" in capabilities
        if include_typed:
            names.extend(
                (
                    "PathHop",
                    "Project",
                    "MatchFact",
                    "Compare",
                    "Derive",
                    "Join",
                    "Aggregate",
                )
            )
        else:
            names.extend(name for name in ("Project", "Compare")
                         if name in (getattr(profile, "action_extensions", ()) or ()))
        if include_classset:
            names.extend(("ClassSet", "Count"))
        if include_finish:
            names.append("Finish")
        for name in names:
            self.resolve(name)
        return tuple(names)

    def render_allowed_names(self, **kwargs: Any) -> str:
        return " | ".join(self.public_action_names(**kwargs))

    def schema_digest(self) -> str:
        rows = []
        for name in sorted(self._specs):
            spec = self._specs[name]
            rows.append(dict(spec.__dict__))
        raw = json.dumps(rows, sort_keys=True, separators=(",", ":"), default=list)
        import hashlib

        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _spec(
    name: str,
    *,
    scalar: Sequence[str] = (),
    lists: Sequence[str] = (),
    entity_scalar: Sequence[str] = (),
    entity_lists: Sequence[str] = (),
    rels: Sequence[str] = (),
    fields: Sequence[str] = (),
    values: Sequence[str] = (),
    units: Sequence[str] = (),
    operators: Sequence[str] = (),
    categories: Sequence[str] = (),
    classes: Sequence[str] = (),
    buckets: Sequence[str] = (),
    datatypes: Sequence[str] = (),
    answers: Sequence[str] = (),
    allowed: Sequence[str] = (),
    required: Sequence[str] = (),
    required_any: Sequence[Sequence[str]] = (),
    nested_allowed: Optional[Mapping[str, Sequence[str]]] = None,
    capability: str = "",
    produces: bool = False,
) -> ActionSpec:
    return ActionSpec(
        name=name,
        set_scalar_args=tuple(scalar),
        set_list_args=tuple(lists),
        entity_scalar_args=tuple(entity_scalar),
        entity_list_args=tuple(entity_lists),
        relation_args=tuple(rels),
        field_args=tuple(fields),
        value_args=tuple(values),
        unit_args=tuple(units),
        operator_args=tuple(operators),
        category_args=tuple(categories),
        class_args=tuple(classes),
        bucket_args=tuple(buckets),
        datatype_args=tuple(datatypes),
        answer_args=tuple(answers),
        capability=capability,
        produces_handle=produces,
        allowed_args=tuple(allowed),
        required_args=tuple(required),
        nested_allowed_args={
            str(key): tuple(str(item) for item in values)
            for key, values in dict(nested_allowed or {}).items()
        },
        metadata={"required_any": tuple(tuple(group) for group in required_any)},
    )


action_registry = ActionRegistry(
    [
        _spec("RetrieveNode", values=("keyword", "query"), allowed=("keyword", "query"),
              produces=True, required_any=(("keyword", "query"),)),
        _spec("Hop", scalar=("from_set",), entity_lists=("src",), rels=("rel",), operators=("reverse", "k"), allowed=("from_set", "src", "rel", "reverse", "k"), required=("rel",), required_any=(("from_set", "src"),), produces=True),
        _spec("NodeFeature", scalar=("from_set",), entity_scalar=("id",), entity_lists=("ids",), fields=("attr",), allowed=("from_set", "id", "ids", "attr"), required=("attr",), required_any=(("from_set", "id", "ids"),), produces=True),
        _spec("Expand", scalar=("from_set",), entity_scalar=("node_id",), entity_lists=("node_ids",), categories=("category_id", "category_ids"), allowed=("from_set", "node_id", "node_ids", "catalog_scope", "category_id", "category_ids", "category_labels", "name", "after"), required_any=(("from_set", "node_id", "node_ids", "catalog_scope"), ("category_id", "category_ids", "category_labels", "name"))),
        _spec("ExpandSeq", allowed=("steps",), required=("steps",)),
        _spec(
            "Filter",
            scalar=("from_set",),
            fields=("attr",),
            values=("value",),
            datatypes=("value_type",),
            operators=("op", "missing_policy", "overlap_ops", "field_cast"),
            allowed=(
                "from_set",
                "attr",
                "op",
                "value",
                "value_type",
                "field_cast",
                "dynamic_bounds",
                "overlap_ops",
                "missing_policy",
            ),
            required=("from_set", "attr", "value"),
            nested_allowed={
                "dynamic_bounds": (
                    "anchor_id",
                    "reference_set",
                    "start_attr",
                    "end_attr",
                    "start_op",
                    "end_op",
                )
            },
            produces=True,
        ),
        _spec("OrderBy", scalar=("from_set",), fields=("attr",), operators=("dir", "field_cast"), allowed=("from_set", "attr", "dir", "field_cast"), required=("from_set", "attr"), produces=True),
        _spec("TopK", scalar=("from_set",), operators=("k", "include_ties"), allowed=("from_set", "k", "include_ties"), required=("from_set", "k"), produces=True),
        _spec("Union", lists=("sets", "requires"), allowed=("sets", "requires"), required_any=(("sets", "requires"),), produces=True),
        _spec("Intersect", lists=("sets", "requires"), allowed=("sets", "requires"), required_any=(("sets", "requires"),), produces=True),
        _spec("Diff", lists=("sets", "requires"), allowed=("sets", "requires"), required_any=(("sets", "requires"),), produces=True),
        _spec("SetView", scalar=("set",), operators=("mode",), allowed=("set", "mode"), required=("set", "mode")),
        _spec("SelectSetBuckets", scalar=("set",), buckets=("bucket_ids",), allowed=("set", "bucket_ids"), required=("set", "bucket_ids"), produces=True),
        _spec("ClassSet", classes=("type",), values=("type",), datatypes=("value_type",), allowed=("type", "value_type"), required=("type",), capability="class_set", produces=True),
        _spec("Count", scalar=("from_set",), allowed=("from_set",), required=("from_set",), capability="count_empty", produces=True),
        _spec("Finish", answers=("final answer",), allowed=("final answer",), required=("final answer",)),
        _spec("PathHop", scalar=("from_set",), allowed=("from_set", "path"), required=("from_set", "path"), capability="typed_actions", produces=True),
        _spec("Project", scalar=("from_set",), lists=("binding_path",), rels=("relation", "rel", "key"), fields=("field", "qualifier_key"), values=("name",), operators=("source", "selection", "mode"), allowed=("from_set", "relation", "rel", "key", "field", "qualifier_key", "name", "source", "selection", "mode", "binding_path"), required_any=(("from_set", "source"),), capability="typed_actions", produces=True),
        _spec("MatchFact", scalar=("from_set", "head_set", "tail_set"), rels=("key", "relation", "rel", "attr", "qualifier_key"), values=("value",), units=("unit",), datatypes=("value_type",), operators=("op", "scope", "output", "direction", "kind", "unit_policy"), allowed=("from_set", "head_set", "tail_set", "key", "relation", "rel", "attr", "qualifier_key", "value", "unit", "value_type", "op", "scope", "output", "direction", "kind", "unit_policy"), required_any=(("from_set", "head_set"),), capability="typed_actions", produces=True),
        _spec("Compare", scalar=("from_set", "left_set", "right_set"), lists=("left_path", "right_path"), rels=("left_relation", "right_relation", "key"), values=("value",), units=("unit",), datatypes=("value_type",), operators=("op", "mode", "output", "unit_policy"), allowed=("from_set", "left_set", "right_set", "left_path", "right_path", "left_relation", "right_relation", "key", "value", "unit", "value_type", "op", "mode", "output", "unit_policy"), required_any=(("from_set", "left_set", "right_set"),), capability="typed_actions", produces=True),
        _spec("Derive", scalar=("from_set",), rels=("key", "relation"), values=("value",), units=("unit",), datatypes=("value_type",), operators=("op",), allowed=("from_set", "key", "relation", "value", "unit", "value_type", "op"), required=("from_set",), capability="typed_actions", produces=True),
        _spec("Join", scalar=("left_set", "right_set"), lists=("input_sets",), rels=("left_relation", "right_relation"), fields=("left_key", "right_key"), operators=("op", "mode"), allowed=("left_set", "right_set", "input_sets", "left_relation", "right_relation", "left_key", "right_key", "op", "mode"), required_any=(("left_set", "input_sets"),), capability="typed_actions", produces=True),
        _spec("Aggregate", scalar=("from_set",), lists=("input_sets",), fields=("field",), operators=("op", "operation", "function"), allowed=("from_set", "input_sets", "field", "op", "operation", "function"), required_any=(("from_set", "input_sets"),), capability="typed_actions", produces=True),
    ]
)
action_registry.register_alias("ForwardHop", "Hop", injected_args={"reverse": False})
action_registry.register_alias("ReverseHop", "Hop", injected_args={"reverse": True})

action_registry.register_prompt_help(
    "freebase",
    "Actions (one-line JSON):\n"
    "- Node: {\"name\":\"RetrieveNode\",\"args\":{\"keyword\":\"<text-or-mid>\"}}\n"
    "        {\"name\":\"ForwardHop\",\"args\":{\"src\":[\"<mid>\"],\"rel\":\"domain.type.property\",\"k\":1}}\n"
    "        {\"name\":\"ForwardHop\",\"args\":{\"from_set\":\"<set-id>\",\"rel\":\"domain.type.property\",\"k\":1}}\n"
    "        {\"name\":\"ReverseHop\",\"args\":{\"src\":[\"<mid>\"],\"rel\":\"domain.type.property\",\"k\":1}}\n"
    "        {\"name\":\"ReverseHop\",\"args\":{\"from_set\":\"<set-id>\",\"rel\":\"domain.type.property\",\"k\":1}}\n"
    "        {\"name\":\"NodeFeature\",\"args\":{\"ids\":[\"<mid>\"],\"attr\":\"domain.type.property\"}}\n"
    "        {\"name\":\"NodeFeature\",\"args\":{\"from_set\":\"<set-id>\",\"attr\":\"domain.type.property\"}}\n"
    "        {\"name\":\"Expand\",\"args\":{\"node_ids\":[\"<mid>\"],\"category_ids\":[\"cat_01\"]}}\n"
    "        {\"name\":\"Expand\",\"args\":{\"from_set\":\"<set-id>\",\"category_ids\":[\"cat_01\"]}}\n"
    "        {\"name\":\"ExpandSeq\",\"args\":{\"steps\":[{\"node_ids\":[\"<mid>\"],\"category_ids\":[\"cat_01\"]}]}}\n"
    "        {\"name\":\"ExpandSeq\",\"args\":{\"steps\":[{\"from_set\":\"<set-id>\",\"category_ids\":[\"cat_01\"]}]}}\n"
    "- Set:  {\"name\":\"Filter\",\"args\":{\"from_set\":\"<set-id>\",\"attr\":\"<attr>\",\"op\":\"==\",\"value\":\"<value>\",\"missing_policy\":\"exclude|include (optional)\"}}\n"
    "        {\"name\":\"Filter\",\"args\":{\"from_set\":\"<set-id>\",\"attr\":\"overlap\",\"op\":\"\",\"value\":[\"<start-rel>\",\"<end-rel>\",\"<from>\",\"<to>\"]}}\n"
    "        {\"name\":\"OrderBy\",\"args\":{\"from_set\":\"<set-id>\",\"attr\":\"<attr>\",\"dir\":\"ASC|DESC\"}}\n"
    "        {\"name\":\"TopK\",\"args\":{\"from_set\":\"<set-id>\",\"k\":1}}\n"
    "        {\"name\":\"Union\",\"args\":{\"sets\":[\"<set-id-a>\",\"<set-id-b>\"]}}\n"
    "        {\"name\":\"Intersect\",\"args\":{\"sets\":[\"<set-id-a>\",\"<set-id-b>\"]}}\n"
    "        {\"name\":\"Diff\",\"args\":{\"sets\":[\"<set-id-a>\",\"<set-id-b>\"]}}\n"
    "        {\"name\":\"Compare\",\"args\":{\"from_set\":\"S4\",\"mode\":\"same_path\",\"left_path\":[\"S4\"],\"right_path\":[\"S4\",\"S3\",\"S1\"],\"op\":\"!=\"}}\n"
    "        {\"name\":\"Project\",\"args\":{\"from_set\":\"S4\",\"mode\":\"same_path\",\"binding_path\":[\"S4\",\"S3\"]}}\n"
    "          same_path follows public source-set dependencies, not relations. Compare filters joint witnesses before deduplication; one passing witness suffices. Project returns the selected endpoint of those same witnesses, not all neighbors. Apply conditions before ranking; no NodeFeature needed.\n"
    "          Filter and OrderBy may specify field_cast=xsd:integer|xsd:decimal|xsd:float|xsd:double for explicit numeric conversion of field literals. This does not change the declared schema type. Conversion requires a complete bounded scope; preview members are never the scope. For cast Filter, value_type describes the numeric constant; each converted value is tested (including !=), and any passing value retains its entity. Invalid conversions do not pass.\n"
    "- Final: {\"name\":\"Finish\",\"args\":{\"final answer\":\"<text>\"}}\n\n",
)
action_registry.register_prompt_help(
    "kqapro",
    "Actions (one-line JSON):\n"
    "- Initialize: {\"name\":\"Project\",\"args\":{\"source\":\"named_entities\",\"name\":\"<entity name>\"}}\n"
    "              {\"name\":\"Project\",\"args\":{\"source\":\"all_entities\"}}\n"
    "- Reveal:     {\"name\":\"Expand\",\"args\":{\"from_set\":\"<set-id>\",\"category_ids\":[\"cat_01\"]}}\n"
    "              {\"name\":\"ExpandSeq\",\"args\":{\"steps\":[{\"from_set\":\"<set-id>\",\"category_ids\":[\"cat_01\"]}]}}\n"
    "- Facts:      {\"name\":\"MatchFact\",\"args\":{\"from_set\":\"<set-id>\",\"scope\":\"relation\",\"key\":\"rel:<name>\",\"direction\":\"forward|backward\",\"output\":\"other|head|fact\"}}\n"
    "              {\"name\":\"MatchFact\",\"args\":{\"head_set\":\"<set-id>\",\"tail_set\":\"<set-id>\",\"scope\":\"relation\",\"key\":\"*\",\"output\":\"fact\"}}\n"
    "              A wildcard matches relations between the two public endpoint sets; it does not identify a particular relation in advance. Project field=predicate from the resulting facts to read their relation names.\n"
    "              {\"name\":\"MatchFact\",\"args\":{\"from_set\":\"<set-id>\",\"scope\":\"attribute\",\"key\":\"attr:<name>\",\"value\":\"<value>\",\"op\":\"=|!=|<|>|<=|>=\",\"output\":\"head|fact\"}}\n"
    "              {\"name\":\"MatchFact\",\"args\":{\"from_set\":\"<set-id>\",\"scope\":\"qualifier\",\"qualifier_key\":\"qual:<name>\",\"value\":\"<value>\",\"op\":\"=|!=|<|>|<=|>=\",\"output\":\"current|head|fact\"}}\n"
    "- Project:    {\"name\":\"Project\",\"args\":{\"from_set\":\"<set-id>\",\"field\":\"name|value|predicate|qualifier\",\"selection\":\"all|first|last\"}}\n"
    "              selection defaults to all; first/last selects according to the backend's deterministic fact/value order, not a numeric ranking. Use OrderBy and TopK for ranking.\n"
    "- Set:        {\"name\":\"Filter\",\"args\":{\"from_set\":\"<set-id>\",\"attr\":\"<key>\",\"op\":\"==|!=|<|>|<=|>=\",\"value\":\"<value>\"}}\n"
    "              {\"name\":\"OrderBy\",\"args\":{\"from_set\":\"<set-id>\",\"attr\":\"attr:<name>\",\"dir\":\"ASC|DESC\"}}\n"
    "              {\"name\":\"TopK\",\"args\":{\"from_set\":\"<set-id>\",\"k\":1}}\n"
    "              {\"name\":\"Union|Intersect|Diff\",\"args\":{\"sets\":[\"<set-id-a>\",\"<set-id-b>\"]}}\n"
    "- Typed:      {\"name\":\"Compare|Aggregate|PathHop|Join|Derive\",\"args\":{...}}\n"
    "              Compare(from_set,value,value_type,op,mode=any|all) compares public typed values.\n"
    "              Compare and attribute/qualifier MatchFact accept unit_policy=same_unit|convert (default convert). same_unit requires identical stored quantity units AND the numeric comparison, even for !=; other datatypes are unchanged. For comparisons against stored quantity facts, specify same_unit; use convert for explicit physical-unit conversion.\n"
    "- Final:      {\"name\":\"Finish\",\"args\":{\"final answer\":\"<text>\"}}\n\n",
)
action_registry.register_prompt_help(
    "wikidata",
    "Actions (one-line JSON):\n"
    "- Initialize: {\"name\":\"RetrieveNode\",\"args\":{\"keyword\":\"wd:Q42\"}}\n"
    "              {\"name\":\"ClassSet\",\"args\":{\"type\":\"wd:Q5\"}}\n"
    "- Reveal:     {\"name\":\"Expand\",\"args\":{\"from_set\":\"<set-id>\",\"category_ids\":[\"cat_01\"]}}\n"
    "              {\"name\":\"ExpandSeq\",\"args\":{\"steps\":[{\"from_set\":\"<set-id>\",\"category_ids\":[\"cat_01\"]}]}}\n"
    "- Traverse:   {\"name\":\"ForwardHop|ReverseHop\",\"args\":{\"from_set\":\"<set-id>\",\"rel\":\"wdt:P31\",\"k\":1}}\n"
    "              {\"name\":\"PathHop\",\"args\":{\"from_set\":\"<set-id>\",\"path\":{\"op\":\"seq|alt|inv|mod|rel\",\"items\":[]}}}\n"
    "- Constrain:  {\"name\":\"Filter\",\"args\":{\"from_set\":\"<set-id>\",\"attr\":\"wdt:P31\",\"op\":\"==|!=|<|>|<=|>=|year==|icontains|regex\",\"value\":\"<value>\"}}\n"
    "              {\"name\":\"MatchFact\",\"args\":{\"head_set\":\"<set-id>\",\"tail_set\":\"<set-id>\",\"scope\":\"relation\",\"key\":\"wdt:P31\",\"output\":\"head|tail\"}}\n"
    "- Set:        {\"name\":\"OrderBy\",\"args\":{\"from_set\":\"<set-id>\",\"attr\":\"wdt:P1082\",\"dir\":\"ASC|DESC\"}}\n"
    "              {\"name\":\"TopK\",\"args\":{\"from_set\":\"<set-id>\",\"k\":1}}\n"
    "              {\"name\":\"Union|Intersect|Diff\",\"args\":{\"sets\":[\"<set-id-a>\",\"<set-id-b>\"]}}\n"
    "              {\"name\":\"Join\",\"args\":{\"left_set\":\"<set-id>\",\"input_sets\":[\"<required-set>\"],\"mode\":\"require_nonempty\"}}\n"
    "- Read:       {\"name\":\"NodeFeature\",\"args\":{\"from_set\":\"<set-id>\",\"attr\":\"name\"}}\n"
    "              {\"name\":\"Project\",\"args\":{\"from_set\":\"<set-id>\",\"relation\":\"wdt:P569\"}}\n"
    "              {\"name\":\"Compare\",\"args\":{\"left_set\":\"<set-id>\",\"right_set\":\"<set-id>\",\"op\":\"==|!=|<|>|<=|>=\",\"output\":\"boolean\"}}\n"
    "              {\"name\":\"Count\",\"args\":{\"from_set\":\"<set-id>\"}}\n"
    "              {\"name\":\"Aggregate\",\"args\":{\"from_set\":\"<set-id>\",\"op\":\"count|count_distinct\"}}\n"
    "- Final:      {\"name\":\"Finish\",\"args\":{\"final answer\":\"<text>\"}}\n\n",
)


__all__ = [
    "ActionReference",
    "ActionRegistry",
    "ActionSchemaError",
    "ActionSpec",
    "BUILTIN_FIELDS",
    "action_registry",
]
