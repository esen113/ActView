from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, Mapping, Optional, Tuple, Union


FILTER_INTENT_VERSION = "filter_intent_v3"
VALUE_SOURCE_VERSION = "filter_value_source_v1"


def _text(value: Any) -> str:
    return str(value or "").strip()


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _require_version(recorded: Any, expected: str, owner: str) -> str:
    version = _text(recorded) or expected
    if version != expected:
        raise ValueError(f"{owner}_version_unsupported:{version}")
    return version


@dataclass(frozen=True)
class PublicLiteral:
    """A constant with no declared origin; existing public authorization must prove it.

    This annotation supplies no evidence and never permits a feature read.
    Explicit question/observation/reference sources retain their stricter contracts.
    """

    value: Any
    contract_version: str = VALUE_SOURCE_VERSION
    kind: ClassVar[str] = "public_literal"

    def __post_init__(self) -> None:
        object.__setattr__(self, "contract_version", _require_version(
            self.contract_version, VALUE_SOURCE_VERSION, "filter_value_source"))

    def to_dict(self) -> Dict[str, Any]:
        return {"contract_version": self.contract_version, "kind": self.kind,
                "value": copy.deepcopy(self.value)}


@dataclass(frozen=True)
class QuestionLiteral:
    """A Filter literal whose public authority is the question text."""

    value: Any
    contract_version: str = VALUE_SOURCE_VERSION
    kind: ClassVar[str] = "question_literal"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "contract_version",
            _require_version(
                self.contract_version,
                VALUE_SOURCE_VERSION,
                "filter_value_source",
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "kind": self.kind,
            "value": copy.deepcopy(self.value),
        }


@dataclass(frozen=True)
class ObservationLiteral:
    """A literal that must already be present in a public observation."""

    value: Any
    scope_kind: str = ""
    scope_id: str = ""
    field: str = ""
    contract_version: str = VALUE_SOURCE_VERSION
    kind: ClassVar[str] = "observation_literal"

    def __post_init__(self) -> None:
        scope_kind = _text(self.scope_kind).lower()
        if scope_kind in {"entity_set", "fact_set"}:
            scope_kind = "set"
        if scope_kind not in {"set", "entity"} or not _text(self.scope_id) or not _text(self.field):
            raise ValueError("observation_literal_source_missing")
        object.__setattr__(self, "scope_kind", scope_kind)
        object.__setattr__(self, "scope_id", _text(self.scope_id))
        object.__setattr__(self, "field", _text(self.field))
        object.__setattr__(
            self,
            "contract_version",
            _require_version(
                self.contract_version,
                VALUE_SOURCE_VERSION,
                "filter_value_source",
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "kind": self.kind,
            "value": copy.deepcopy(self.value),
            "scope_kind": self.scope_kind,
            "scope_id": self.scope_id,
            "field": self.field,
        }


@dataclass(frozen=True)
class ProtocolConstant:
    """A named constant supplied by the public protocol contract."""

    name: str
    value: Any = None
    contract_version: str = VALUE_SOURCE_VERSION
    kind: ClassVar[str] = "protocol_constant"

    def __post_init__(self) -> None:
        name = _text(self.name)
        if not name:
            raise ValueError("protocol_constant_name_empty")
        object.__setattr__(self, "name", name)
        object.__setattr__(
            self,
            "contract_version",
            _require_version(
                self.contract_version,
                VALUE_SOURCE_VERSION,
                "filter_value_source",
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "kind": self.kind,
            "name": self.name,
            "value": copy.deepcopy(self.value),
        }


@dataclass(frozen=True)
class FeatureReference:
    """A comparison value read from one explicit public feature scope.

    This is the only Protocol-v2 value source that authorizes the grounding
    compiler to synthesize a ``NodeFeature`` prerequisite.  The reference is
    annotation-only; it is never copied into the Filter wire action.
    """

    attr: str
    from_set: str = ""
    id: str = ""
    ids: Tuple[str, ...] = ()
    cardinality: str = "exactly_one"
    contract_version: str = VALUE_SOURCE_VERSION
    kind: ClassVar[str] = "feature_reference"

    def __post_init__(self) -> None:
        attr = _text(self.attr)
        from_set = _text(self.from_set)
        entity_id = _text(self.id)
        entity_ids = tuple(
            dict.fromkeys(_text(value) for value in self.ids if _text(value))
        )
        cardinality = _text(self.cardinality).lower()
        if not attr:
            raise ValueError("feature_reference_attr_empty")
        scope_count = sum(
            bool(value) for value in (from_set, entity_id, entity_ids)
        )
        if scope_count != 1:
            raise ValueError("feature_reference_requires_exactly_one_scope")
        if cardinality != "exactly_one":
            raise ValueError(
                "feature_reference_cardinality_unsupported:"
                f"{cardinality or 'missing'}"
            )
        object.__setattr__(self, "attr", attr)
        object.__setattr__(self, "from_set", from_set)
        object.__setattr__(self, "id", entity_id)
        object.__setattr__(self, "ids", entity_ids)
        object.__setattr__(self, "cardinality", cardinality)
        object.__setattr__(
            self,
            "contract_version",
            _require_version(
                self.contract_version,
                VALUE_SOURCE_VERSION,
                "filter_value_source",
            ),
        )

    @property
    def scope_kind(self) -> str:
        return "set" if self.from_set else "entity"

    @property
    def scope_ids(self) -> Tuple[str, ...]:
        if self.from_set:
            return (self.from_set,)
        if self.id:
            return (self.id,)
        return self.ids

    def node_feature_action(self) -> Dict[str, Any]:
        args: Dict[str, Any] = {"attr": self.attr}
        if self.from_set:
            args["from_set"] = self.from_set
        else:
            args["ids"] = list(self.scope_ids)
        return {"name": "NodeFeature", "args": args}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "kind": self.kind,
            "attr": self.attr,
            "from_set": self.from_set,
            "id": self.id,
            "ids": list(self.ids),
            "cardinality": self.cardinality,
        }


@dataclass(frozen=True)
class ClassReference:
    """A class value disclosed by the class catalog, never NodeFeature."""

    class_id: str
    label: str = ""
    contract_version: str = VALUE_SOURCE_VERSION
    kind: ClassVar[str] = "class_reference"

    def __post_init__(self) -> None:
        class_id = _text(self.class_id)
        if not class_id:
            raise ValueError("class_reference_id_empty")
        object.__setattr__(self, "class_id", class_id)
        object.__setattr__(self, "label", _text(self.label))
        object.__setattr__(
            self,
            "contract_version",
            _require_version(
                self.contract_version,
                VALUE_SOURCE_VERSION,
                "filter_value_source",
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "kind": self.kind,
            "class_id": self.class_id,
            "label": self.label,
        }


@dataclass(frozen=True)
class IdentityReference:
    """A resource ID, requiring public identity disclosure rather than a literal read.

    Source-plan annotations are not evidence. The same executable resource
    comparison must pass shared authorization without this annotation online.
    """

    public_id: str
    contract_version: str = VALUE_SOURCE_VERSION
    mention: str = ""
    kind: ClassVar[str] = "identity_reference"

    def __post_init__(self) -> None:
        if not _text(self.public_id):
            raise ValueError("identity_reference_id_empty")
        object.__setattr__(self, "public_id", _text(self.public_id))
        object.__setattr__(self, "mention", _text(self.mention))
        object.__setattr__(self, "contract_version", _require_version(
            self.contract_version, VALUE_SOURCE_VERSION, "filter_value_source"))

    def to_dict(self) -> Dict[str, Any]:
        return {"contract_version": self.contract_version, "kind": self.kind,
                "public_id": self.public_id, **({"mention": self.mention} if self.mention else {})}


@dataclass(frozen=True)
class UnsupportedGoldOnly:
    """A gold-query value with no public evidence recipe."""

    value: Any
    reason: str = "unsupported_gold_only_value"
    contract_version: str = VALUE_SOURCE_VERSION
    kind: ClassVar[str] = "unsupported_gold_only"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "reason",
            _text(self.reason) or "unsupported_gold_only_value",
        )
        object.__setattr__(
            self,
            "contract_version",
            _require_version(
                self.contract_version,
                VALUE_SOURCE_VERSION,
                "filter_value_source",
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "kind": self.kind,
            "value": copy.deepcopy(self.value),
            "reason": self.reason,
        }


FilterValueSource = Union[
    PublicLiteral,
    QuestionLiteral,
    ObservationLiteral,
    ProtocolConstant,
    FeatureReference,
    ClassReference,
    IdentityReference,
    UnsupportedGoldOnly,
]


def value_source_from_dict(value: Mapping[str, Any]) -> FilterValueSource:
    if not isinstance(value, Mapping):
        raise TypeError("filter_value_source_not_mapping")
    kind = _text(value.get("kind") or value.get("type")).lower()
    contract_version = _require_version(
        value.get("contract_version"),
        VALUE_SOURCE_VERSION,
        "filter_value_source",
    )
    if kind == PublicLiteral.kind:
        return PublicLiteral(copy.deepcopy(value.get("value")), contract_version=contract_version)
    if kind == QuestionLiteral.kind:
        return QuestionLiteral(
            copy.deepcopy(value.get("value")),
            contract_version=contract_version,
        )
    if kind == ObservationLiteral.kind:
        return ObservationLiteral(
            copy.deepcopy(value.get("value")),
            scope_kind=value.get("scope_kind", ""),
            scope_id=value.get("scope_id", ""),
            field=value.get("field", ""),
            contract_version=contract_version,
        )
    if kind == ProtocolConstant.kind:
        return ProtocolConstant(
            name=value.get("name") or value.get("value"),
            value=copy.deepcopy(value.get("value")),
            contract_version=contract_version,
        )
    if kind == FeatureReference.kind:
        return FeatureReference(
            attr=value.get("attr") or value.get("field"),
            from_set=value.get("from_set", ""),
            id=value.get("id") or value.get("entity_id") or "",
            ids=tuple(value.get("ids") or value.get("entity_ids") or ()),
            cardinality=value.get("cardinality", "exactly_one"),
            contract_version=contract_version,
        )
    if kind == ClassReference.kind:
        return ClassReference(
            class_id=value.get("class_id") or value.get("value"),
            label=value.get("label", ""),
            contract_version=contract_version,
        )
    if kind == UnsupportedGoldOnly.kind:
        return UnsupportedGoldOnly(
            copy.deepcopy(value.get("value")),
            reason=value.get("reason", "unsupported_gold_only_value"),
            contract_version=contract_version,
        )
    if kind == IdentityReference.kind:
        return IdentityReference(value.get("public_id", ""), contract_version=contract_version, mention=str(value.get("mention", "")))
    raise ValueError(f"filter_value_source_kind_unsupported:{kind or 'missing'}")


def coerce_value_source(value: Any) -> FilterValueSource:
    if isinstance(
        value,
        (
            PublicLiteral,
            QuestionLiteral,
            ObservationLiteral,
            ProtocolConstant,
            FeatureReference,
            ClassReference,
            IdentityReference,
            UnsupportedGoldOnly,
        ),
    ):
        return value
    if isinstance(value, Mapping):
        return value_source_from_dict(value)
    raise TypeError("filter_value_source_invalid")


def _validate_scalar_feature_reference(action_name: str, args: Mapping[str, Any]) -> None:
    if action_name == "Filter" and (args.get("attr") == "overlap" or args.get("dynamic_bounds")):
        raise ValueError("feature_reference_cannot_scalarize_interval")


@dataclass(frozen=True)
class FilterIntent:
    """Filter semantics; an explicit feature value may remain deferred."""

    from_set: str
    attr: str
    op: str
    value_source: FilterValueSource
    value: Any = None
    value_type: str = ""
    extra_args: Mapping[str, Any] = field(default_factory=dict)
    contract_version: str = FILTER_INTENT_VERSION
    evidence_request: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from_set = _text(self.from_set)
        attr = _text(self.attr)
        if not from_set:
            raise ValueError("filter_intent_from_set_empty")
        if not attr:
            raise ValueError("filter_intent_attr_empty")
        object.__setattr__(self, "from_set", from_set)
        object.__setattr__(self, "attr", attr)
        object.__setattr__(self, "op", _text(self.op) or "==")
        object.__setattr__(self, "value_type", _text(self.value_type))
        object.__setattr__(
            self,
            "value_source",
            coerce_value_source(self.value_source),
        )
        object.__setattr__(self, "extra_args", copy.deepcopy(dict(self.extra_args)))
        request = copy.deepcopy(dict(self.evidence_request))
        if request and (not isinstance(self.value_source, PublicLiteral)
                        or request != {"from_set": from_set, "attr": attr}):
            raise ValueError("filter_evidence_request_invalid")
        object.__setattr__(self, "evidence_request", request)
        if set(self.extra_args) & {"from_set", "attr", "op", "value", "value_type"}:
            raise ValueError("filter_intent_extra_args_override")
        if isinstance(self.value_source, FeatureReference):
            _validate_scalar_feature_reference("Filter", {"attr": attr, **self.extra_args})
        elif self.value is None:
            raise ValueError("filter_literal_value_missing")
        object.__setattr__(
            self,
            "contract_version",
            _require_version(
                self.contract_version,
                FILTER_INTENT_VERSION,
                "filter_intent",
            ),
        )

    @classmethod
    def from_action(
        cls,
        action: Mapping[str, Any],
        *,
        value_source: FilterValueSource,
        evidence_request: Optional[Mapping[str, Any]] = None,
    ) -> "FilterIntent":
        if _text(action.get("name")) != "Filter":
            raise ValueError("filter_intent_action_not_filter")
        args = action.get("args") if isinstance(action.get("args"), Mapping) else {}
        return cls(
            from_set=args.get("from_set", ""),
            attr=args.get("attr", ""),
            op=args.get("op") or "==",
            value=copy.deepcopy(args.get("value")),
            value_type=args.get("value_type", ""),
            value_source=value_source,
            evidence_request=evidence_request or {},
            extra_args={key: copy.deepcopy(value) for key, value in args.items()
                        if key not in {"from_set", "attr", "op", "value", "value_type"}},
        )

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any],
        *,
        action: Optional[Mapping[str, Any]] = None,
    ) -> "FilterIntent":
        if not isinstance(value, Mapping):
            raise TypeError("filter_intent_not_mapping")
        args = (
            action.get("args")
            if isinstance(action, Mapping)
            and isinstance(action.get("args"), Mapping)
            else {}
        )
        source = value.get("value_source")
        if source is None:
            raise ValueError("filter_intent_value_source_missing")
        return cls(
            from_set=value.get("from_set", args.get("from_set", "")),
            attr=value.get("attr", args.get("attr", "")),
            op=value.get("op", args.get("op") or "=="),
            value=copy.deepcopy(
                value["value"] if "value" in value else args.get("value")
            ),
            value_type=value.get(
                "value_type", args.get("value_type", "")
            ),
            value_source=coerce_value_source(source),
            evidence_request=value.get("evidence_request") or {},
            extra_args=copy.deepcopy(dict(value.get("extra_args") or {
                key: item for key, item in args.items()
                if key not in {"from_set", "attr", "op", "value", "value_type"}
            })),
            contract_version=_require_version(
                value.get("contract_version"),
                FILTER_INTENT_VERSION,
                "filter_intent",
            ),
        )

    def matches_action(self, action: Mapping[str, Any]) -> bool:
        if _text(action.get("name")) != "Filter":
            return False
        args = action.get("args") if isinstance(action.get("args"), Mapping) else {}
        return bool(
            self.from_set == _text(args.get("from_set"))
            and self.attr == _text(args.get("attr"))
            and self.op == (_text(args.get("op")) or "==")
            and self.value_type == _text(args.get("value_type"))
            and (self.deferred or _canonical_json(self.value) == _canonical_json(args.get("value")))
            and _canonical_json(dict(self.extra_args)) == _canonical_json({
                key: value for key, value in args.items()
                if key not in {"from_set", "attr", "op", "value", "value_type"}
            })
        )

    @property
    def deferred(self) -> bool:
        return isinstance(self.value_source, FeatureReference) and self.value is None

    def schema_action(self) -> Dict[str, Any]:
        """Internal dependency descriptor, never an executable placeholder."""
        args = {"from_set": self.from_set, "attr": self.attr, "op": self.op, **copy.deepcopy(dict(self.extra_args))}
        if not self.deferred:
            args["value"] = copy.deepcopy(self.value)
        if self.value_type:
            args["value_type"] = self.value_type
        return {"name": "Filter", "args": args,
                **({"deferred_value_paths": ["args.value"]} if self.deferred else {})}

    def materialize(self, observed_value: Any = None) -> Dict[str, Any]:
        from .actions import action_registry

        action = self.schema_action()
        if self.deferred:
            if observed_value is None:
                raise ValueError("semantic_action_materialization_deferred")
            action["args"]["value"] = copy.deepcopy(observed_value)
        return action_registry.validate_structure(action_registry.canonicalize(action))

    def literal_sources(self):
        return (("args.value", self.value, self.value_source),)

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "contract_version": self.contract_version,
            "from_set": self.from_set,
            "attr": self.attr,
            "op": self.op,
            "value_type": self.value_type,
            "value_source": self.value_source.to_dict(),
            "extra_args": copy.deepcopy(dict(self.extra_args)),
        }
        if not self.deferred:
            payload["value"] = copy.deepcopy(self.value)
        if self.evidence_request:
            payload["evidence_request"] = copy.deepcopy(dict(self.evidence_request))
        return payload


@dataclass(frozen=True)
class SemanticActionIntent:
    """Backend-neutral action semantics with explicit literal provenance.

    Action argument definitions and schema dependencies remain in the
    registry. This record does not select categories or insert prerequisites.
    """

    action_name: str
    args: Mapping[str, Any]
    value_sources: Mapping[str, FilterValueSource] = field(default_factory=dict)
    contract_version: str = "semantic_action_intent_v2"

    def __post_init__(self) -> None:
        from .actions import action_registry
        canonical = action_registry.canonicalize({"name": self.action_name, "args": self.args})
        object.__setattr__(self, "action_name", canonical["name"])
        object.__setattr__(self, "args", canonical["args"])
        sources = {str(path): coerce_value_source(source) for path, source in self.value_sources.items()}
        allowed = {f"args.{key}" for key in action_registry.resolve(self.action_name).value_args}
        if set(sources) - allowed:
            raise ValueError("semantic_intent_value_path_invalid")
        for path, source in sources.items():
            if isinstance(source, FeatureReference):
                if path != "args.value":
                    raise ValueError("feature_reference_value_path_unsupported")
                _validate_scalar_feature_reference(self.action_name, self.args)
        object.__setattr__(self, "value_sources", sources)
        _require_version(self.contract_version, "semantic_action_intent_v2", "semantic_action_intent")

    @property
    def value_source(self):
        return self.value_sources.get("args.value")

    @property
    def value(self):
        return self.args.get("value")

    @property
    def value_type(self) -> str:
        return _text(self.args.get("value_type"))

    @property
    def deferred(self) -> bool:
        return isinstance(self.value_source, FeatureReference) and self.value is None

    def schema_action(self) -> Dict[str, Any]:
        args = copy.deepcopy(dict(self.args))
        if self.deferred:
            args.pop("value", None)
        return {"name": self.action_name, "args": args,
                **({"deferred_value_paths": ["args.value"]} if self.deferred else {})}

    def materialize(self, observed_value: Any = None) -> Dict[str, Any]:
        from .actions import action_registry
        action = self.schema_action()
        if self.deferred:
            if observed_value is None:
                raise ValueError("semantic_action_materialization_deferred")
            action["args"]["value"] = copy.deepcopy(observed_value)
        return action_registry.validate_structure(action_registry.canonicalize(action))

    def matches_action(self, action: Mapping[str, Any]) -> bool:
        from .actions import action_registry
        candidate = action_registry.canonicalize(action)
        expected = action_registry.canonicalize(self.schema_action())
        if self.deferred:
            candidate["args"].pop("value", None)
            expected["args"].pop("value", None)
        return _canonical_json(candidate) == _canonical_json(expected)

    def literal_sources(self):
        return tuple((path, self.args.get(path.removeprefix("args.")), source) for path, source in sorted(self.value_sources.items()))

    def to_dict(self) -> Dict[str, Any]:
        return {"contract_version": self.contract_version, "action_name": self.action_name,
                "args": copy.deepcopy(dict(self.args)),
                "value_sources": {path: source.to_dict() for path, source in self.value_sources.items()}}


def coerce_semantic_intent(
    value: Any,
    *,
    action: Optional[Mapping[str, Any]] = None,
) -> Optional[FilterIntent | SemanticActionIntent]:
    if value is None:
        return None
    if isinstance(value, (FilterIntent, SemanticActionIntent)):
        return value
    if isinstance(value, Mapping):
        if "action_name" in value:
            return SemanticActionIntent(**dict(value))
        return FilterIntent.from_dict(value, action=action)
    raise TypeError("filter_intent_invalid")


coerce_filter_intent = coerce_semantic_intent


__all__ = [
    "FILTER_INTENT_VERSION",
    "VALUE_SOURCE_VERSION",
    "ClassReference",
    "IdentityReference",
    "FeatureReference",
    "FilterIntent",
    "SemanticActionIntent",
    "FilterValueSource",
    "ObservationLiteral",
    "ProtocolConstant",
    "PublicLiteral",
    "QuestionLiteral",
    "UnsupportedGoldOnly",
    "coerce_filter_intent",
    "coerce_semantic_intent",
    "coerce_value_source",
    "value_source_from_dict",
]
