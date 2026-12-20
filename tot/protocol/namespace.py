from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, Mapping, MutableMapping, Optional

from .actions import action_registry


class NamespaceError(ValueError):
    pass


@dataclass(frozen=True)
class SetNamespace:
    """Immutable view over one branch-local public/internal handle mapping."""

    public_to_internal: Mapping[str, str]
    internal_to_public: Mapping[str, str]
    branch_id: str = "B0"

    @classmethod
    def from_state(cls, state: Mapping[str, Any], *, branch_id: str = "B0") -> "SetNamespace":
        public_to_internal = {
            str(key): str(value)
            for key, value in dict(state.get("set_display_to_internal") or {}).items()
        }
        internal_to_public = {
            str(key): str(value)
            for key, value in dict(state.get("set_internal_to_display") or {}).items()
        }
        # Older snapshots sometimes persisted only one side of the bijection.
        # Reconstructing the inverse is deterministic; conflicting entries are
        # still rejected by validate().
        for public, internal in list(public_to_internal.items()):
            internal_to_public.setdefault(internal, public)
        for internal, public in list(internal_to_public.items()):
            public_to_internal.setdefault(public, internal)
        namespace = cls(public_to_internal, internal_to_public, str(branch_id or "B0"))
        namespace.validate()
        return namespace

    def validate(self) -> None:
        for public, internal in self.public_to_internal.items():
            if self.internal_to_public.get(internal) != public:
                raise NamespaceError(f"namespace_not_bijective:{public}:{internal}")
        for internal, public in self.internal_to_public.items():
            if self.public_to_internal.get(public) != internal:
                raise NamespaceError(f"namespace_not_bijective:{public}:{internal}")

    def to_internal(self, public_handle: Any) -> str:
        public = str(public_handle or "").strip()
        internal = self.public_to_internal.get(public)
        if not internal:
            raise NamespaceError(f"unknown_set_id:{public}")
        return internal

    def to_public(self, internal_handle: Any) -> str:
        internal = str(internal_handle or "").strip()
        public = self.internal_to_public.get(internal)
        if not public:
            raise NamespaceError(f"unknown_internal_set_id:{internal}")
        return public

    def to_public_or_identity(self, handle: Any) -> str:
        """Render a backend handle at the public boundary.

        Legacy backends may already use public handles such as ``S0``. Those
        remain stable identities. Branch-local auto handles require an
        explicit mapping and therefore fail closed.
        """

        value = str(handle or "").strip()
        if value in self.internal_to_public:
            return str(self.internal_to_public[value])
        if value in self.public_to_internal:
            return value
        if value.startswith("__auto_set_"):
            raise NamespaceError(f"unknown_internal_set_id:{value}")
        return value

    def mapping_digest(self) -> str:
        payload = {
            "public_to_internal": dict(sorted(self.public_to_internal.items())),
            "internal_to_public": dict(sorted(self.internal_to_public.items())),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def digest(self) -> str:
        payload = {
            "branch_id": self.branch_id,
            "public_to_internal": dict(sorted(self.public_to_internal.items())),
            "internal_to_public": dict(sorted(self.internal_to_public.items())),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "public_to_internal": dict(sorted(self.public_to_internal.items())),
            "internal_to_public": dict(sorted(self.internal_to_public.items())),
            "mapping_digest": self.mapping_digest(),
            "digest": self.digest(),
        }

    def lower_wire_action(
        self,
        wire_action: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Return an execution copy while proving the wire action is unchanged."""

        before = copy.deepcopy(dict(wire_action))
        name = str(before.get("name") or "").strip()
        args = before.get("args") if isinstance(before.get("args"), Mapping) else {}

        def resolve(value: str) -> Optional[str]:
            return self.public_to_internal.get(str(value or "").strip())

        lowered = {
            "name": name,
            "args": action_registry.remap_set_references(
                name,
                copy.deepcopy(dict(args)),
                resolve,
            ),
        }
        if dict(wire_action) != before:
            raise AssertionError("wire_action_mutated_during_namespace_lowering")
        return lowered

    def render_execution_action(
        self,
        execution_action: Mapping[str, Any],
    ) -> Dict[str, Any]:
        action = copy.deepcopy(dict(execution_action))
        name = str(action.get("name") or "").strip()
        args = action.get("args") if isinstance(action.get("args"), Mapping) else {}

        def resolve(value: str) -> Optional[str]:
            handle = str(value or "").strip()
            if handle in self.internal_to_public:
                return self.internal_to_public[handle]
            if handle in self.public_to_internal:
                return handle
            return None

        return {
            "name": name,
            "args": action_registry.remap_set_references(
                name,
                dict(args),
                resolve,
            ),
        }

    def render_public_metadata(self, value: Any) -> Any:
        """Map exact structured handle atoms without rewriting free text."""

        if isinstance(value, Mapping):
            return {
                key: self.render_public_metadata(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [self.render_public_metadata(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.render_public_metadata(item) for item in value)
        if isinstance(value, str) and value in self.internal_to_public:
            return self.internal_to_public[value]
        return copy.deepcopy(value)


def bind_public_handle(
    state: MutableMapping[str, Any],
    internal_handle: str,
    *,
    public_prefix: str = "S",
) -> str:
    """Allocate one stable public handle in the existing state representation."""

    internal = str(internal_handle or "").strip()
    if not internal:
        raise NamespaceError("internal_set_id_empty")
    internal_to_public = state.setdefault("set_internal_to_display", {})
    public_to_internal = state.setdefault("set_display_to_internal", {})
    existing = internal_to_public.get(internal)
    if existing:
        return str(existing)
    index = int(state.get("next_set_display_idx", 0) or 0)
    while f"{public_prefix}{index}" in public_to_internal:
        index += 1
    public = f"{public_prefix}{index}"
    state["next_set_display_idx"] = index + 1
    internal_to_public[internal] = public
    public_to_internal[public] = internal
    return public


__all__ = [
    "NamespaceError",
    "SetNamespace",
    "bind_public_handle",
]
