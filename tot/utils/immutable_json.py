"""Owned immutable JSON trees, with unchanged list/dict wire representation.

Only explicit callers freeze known JSON content. Mutable execution state is
not implicitly frozen. Dict insertion order is canonical, so serializers that
already normalize string-key JSON may safely skip another recursive rebuild.
"""
from __future__ import annotations

import json
import math


def _readonly(*args, **kwargs):
    raise TypeError("immutable_json_payload")


class _SharedJSON:
    __slots__ = ()

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        memo[id(self)] = self
        return self


class FrozenJSONDict(_SharedJSON, dict):
    __slots__ = ("_initialized", "_canonical_utf8")

    def __init__(self, value):
        if getattr(self, "_initialized", False):
            _readonly()
        if not isinstance(value, dict) or any(type(key) is not str for key in value):
            raise TypeError("immutable_json_string_keys_required")
        dict.__init__(self, ((key, freeze_json(value[key])) for key in sorted(value)))
        object.__setattr__(self, "_initialized", True)

    __setattr__ = __delattr__ = _readonly
    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _readonly

    def __reduce_ex__(self, protocol):
        return freeze_json, (dict(self),)


class FrozenJSONList(_SharedJSON, list):
    __slots__ = ("_initialized", "_canonical_utf8")

    def __init__(self, value):
        if getattr(self, "_initialized", False):
            _readonly()
        if not isinstance(value, (list, tuple)):
            raise TypeError("immutable_json_sequence_required")
        list.__init__(self, (freeze_json(item) for item in value))
        object.__setattr__(self, "_initialized", True)

    __setattr__ = __delattr__ = _readonly
    __setitem__ = __delitem__ = __iadd__ = __imul__ = append = clear = extend = insert = pop = remove = reverse = sort = _readonly

    def __reduce_ex__(self, protocol):
        return freeze_json, (list(self),)


def is_frozen_json(value):
    return isinstance(value, (FrozenJSONDict, FrozenJSONList))


def freeze_json(value):
    """Copy and recursively freeze a JSON tree; never retain mutable children."""
    if is_frozen_json(value):
        return value
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, dict):
        return FrozenJSONDict(value)
    if isinstance(value, (list, tuple)):
        return FrozenJSONList(value)
    raise TypeError("immutable_json_value_invalid")


def iter_canonical_json_bytes(value, *, _frozen_paths=None):
    """Encode string-key JSON exactly like the canonical stdlib dumps call.

    Reuse bytes only for owned immutable subtrees. There is no global cache,
    mutable-container cache, or substitution of a subtree's digest for its
    contents. Cache lifetime is that of the frozen object. Callers still own
    normalization of non-JSON values before using this encoder. When supplied,
    _frozen_paths contains identities of frozen leaves and their ancestors in
    this exact normalized tree, so all other subtrees use the bulk C encoder.
    """
    if is_frozen_json(value):
        raw = getattr(value, "_canonical_utf8", None)
        if raw is None:
            raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode("utf-8")
            object.__setattr__(value, "_canonical_utf8", raw)
        yield raw
    elif _frozen_paths is not None and id(value) not in _frozen_paths:
        yield json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    elif isinstance(value, dict):
        yield b"{"
        for index, key in enumerate(sorted(value)):
            if type(key) is not str:
                raise TypeError("canonical_json_string_keys_required")
            if index:
                yield b","
            yield json.dumps(key, ensure_ascii=False).encode("utf-8")
            yield b":"
            yield from iter_canonical_json_bytes(value[key], _frozen_paths=_frozen_paths)
        yield b"}"
    elif isinstance(value, (list, tuple)):
        yield b"["
        for index, item in enumerate(value):
            if index:
                yield b","
            yield from iter_canonical_json_bytes(item, _frozen_paths=_frozen_paths)
        yield b"]"
    else:
        yield json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
