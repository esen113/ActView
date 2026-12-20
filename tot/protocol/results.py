from __future__ import annotations

import copy
import json
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from .actions import ActionSchemaError


HANDLE_KINDS = frozenset(
    {
        "entity_set",
        "value_set",
        "predicate_set",
        "fact_set",
        "binding_table",
        "scalar",
        "boolean",
    }
)


def _dedupe_items(items: Iterable[Any]) -> List[Any]:
    output: List[Any] = []
    seen = set()
    for item in items or []:
        try:
            marker = json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
        except Exception:
            marker = str(item)
        if marker in seen:
            continue
        seen.add(marker)
        output.append(copy.deepcopy(item))
    return output


def _short_json(value: Any, limit: int = 220) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:
        text = str(value)
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 3)].rstrip() + "..."


class ResultContract:
    """Canonical typed backend result and public observation contract."""

    @staticmethod
    def kind_for_set_meta(meta: Mapping[str, Any]) -> str:
        """Read the result tag, never infer a scalar from an action argument.

        Legacy Filter metadata also carries `value` (its predicate operand).
        Only legacy Count lacks a typed tag while actually producing a scalar.
        """
        explicit = meta.get("handle_kind") or meta.get("result_kind")
        expr = meta.get("backend_expr") or {}
        kind = explicit or (expr.get("kind") if isinstance(expr, Mapping) else None)
        if not kind:
            kind = "scalar" if str(meta.get("op") or "").lower() == "count" else "entity_set"
        if kind not in HANDLE_KINDS:
            raise ActionSchemaError("typed_handle_kind_invalid:" + str(kind))
        return kind

    def publication(
        self, *, display_id: str, result: Mapping[str, Any], policy: Any,
        source_text: str = "", identity_metadata: Optional[Callable[[Any], Mapping[str, Any]]] = None,
        explicit_members: bool = False,
    ) -> Dict[str, Any]:
        """One projection owns compact result text and exactly its evidence.

        Snapshot items are already returned by the backend. This never evaluates
        an expression, queries labels, changes a denotation, or truncates a value.
        """
        encode = lambda value: json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        kind = str(result.get("kind") or result.get("handle_kind") or "entity_set")
        if kind not in HANDLE_KINDS:
            raise ActionSchemaError("typed_handle_kind_invalid:" + kind)
        status = str(result.get("status") or "ok")
        items = list(result.get("items") or [])
        size = result.get("exact_size")
        size_exact = result.get("size_exact") is True and type(size) is int and size >= 0
        expr = result.get("backend_expr")
        snapshot = expr if isinstance(expr, Mapping) and expr.get("op") == "snapshot" and expr.get("kind") == kind else {}
        snapshot_complete = bool(snapshot and size_exact and len(snapshot.get("items") or []) == size)
        if snapshot_complete:
            items = snapshot.get("items") or []
        complete = bool(status in {"ok", "empty"} and size_exact and len(items) == size
                        and (not result.get("limited") or snapshot_complete))
        execution_complete = status in {"ok", "empty"} and (
            complete or bool(expr) and result.get("execution_complete", True) is True
        )
        size_text = str(size) + " (exact)" if size_exact else (
            ">=" + str(max(len(items), size)) if type(size) is int and size >= 0 else "unknown"
        )
        lines = [f"{display_id} | kind={kind} | size={size_text}"]
        if source_text:
            lines.append("Source: " + source_text)
        lines.append("Execution: " + ("complete" if execution_complete else status if status not in {"ok", "empty"} else "incomplete"))
        record: Dict[str, Any] = {
            "display_id": str(display_id), "kind": kind,
            "execution_status": "complete" if execution_complete else status if status not in {"ok", "empty"} else "incomplete",
            "execution_complete": execution_complete,
            "exact_size": size if size_exact else None,
            "size_exact": size_exact,
            "members_complete": complete,
        }
        shown_members = []
        if kind == "entity_set":
            identities = []
            if complete and (explicit_members or len(items) <= policy.member_limit):
                for item in items:
                    if identity_metadata is not None:
                        identity = identity_metadata(item)
                        if identity.get("id"):
                            identities.append(dict(identity))
                    elif isinstance(item, Mapping):
                        identifier = next((item[key] for key in ("to", "mid", "id", "entity", "src") if item.get(key) is not None), None)
                        if identifier is not None:
                            identities.append({"id": str(identifier)})
                    elif item is not None:
                        identities.append({"id": str(item)})
            member_lines = [
                "  " + str(identity["id"]) + "".join(
                    " | " + key + "=" + encode(identity[key])
                    for key in ("label", "node_type") if identity.get(key)
                ) for identity in identities
            ]
            show = policy.show_members(count=len(items), complete=complete and len(identities) == len(items),
                                       text_chars=sum(map(len, member_lines)),
                                       explicit=explicit_members)
            if show:
                lines.append("Members: complete" if items else "Members: empty (complete)")
                lines.extend(member_lines)
                shown_members = identities
                record["preview_items"] = copy.deepcopy(identities)
            else:
                lines.append("Members: hidden; operations use the complete execution scope."
                             if execution_complete else "Members: hidden; execution scope is incomplete.")
        else:
            schema = result.get("schema")
            if schema:
                lines.append("Columns: " + encode(schema))
                record["schema"] = copy.deepcopy(schema)
            if "value" in result:
                lines.append("Value: " + encode(result["value"]))
                record["value"] = copy.deepcopy(result["value"])
            # Value/predicate projections are explicit data reads; preserve all
            # available values and mark partial reads honestly. Large fact/row
            # sets retain their handle and schema without enumerating witnesses.
            if kind in {"value_set", "predicate_set"} or (
                kind in {"fact_set", "binding_table"} and complete and len(items) <= policy.member_limit
            ):
                lines.append(("Values" if kind in {"value_set", "predicate_set"} else "Rows")
                             + f": {'complete' if complete else 'incomplete'} | count={len(items)}")
                lines.extend("  " + encode(item) for item in items)
                record["preview_items"] = copy.deepcopy(items)
            elif kind in {"fact_set", "binding_table"}:
                lines.append("Rows: hidden; use the result handle and public columns.")
            frontier = result.get("frontier")
            if frontier:
                lines.append("Public result fields: " + encode(frontier))
                record["frontier"] = copy.deepcopy(frontier)
        empty_read = self.empty_answer_read(result)
        if empty_read is not None:
            lines.append("Answer-value read: " + encode(empty_read))
            record["feature_reads"] = {"value": empty_read}
        return {"lines": lines, "record": record, "shown_members": shown_members}

    def render_feature_reads(
        self,
        reads: Mapping[str, Mapping[str, Any]],
        *,
        display_values: Iterable[str] = (),
    ) -> str:
        """Render complete typed reads without repeating their common metadata.

        Groups are consecutive runs, so expanding them preserves order,
        duplicates and heterogeneous datatypes/units. The evidence receipt
        remains owned by feature_read_observation; this is its public view.
        """
        from .evidence import feature_read_observation

        lines = ["NodeFeature results:"]
        literal_values: List[str] = []
        for scope, raw in reads.items():
            read = feature_read_observation(raw)
            groups: List[Dict[str, Any]] = []
            metadata = None
            for item in read["values"]:
                current = {key: value for key, value in item.items() if key != "value"}
                if current != metadata:
                    groups.append({**current, "values": []})
                    metadata = current
                groups[-1]["values"].append(item["value"])
                literal_values.append(str(item["value"]))
            payload = {key: value for key, value in read.items() if key != "values"}
            payload["value_groups" if groups else "values"] = groups
            lines.append(str(scope) + " " + json.dumps(payload, ensure_ascii=False, sort_keys=True))
        display = list(dict.fromkeys(display_values))
        if display and display != list(dict.fromkeys(literal_values)):
            # Units, date projections and entity labels can disclose something
            # beyond the raw lexical values and must remain visible.
            lines.append("Display values: " + json.dumps(display, ensure_ascii=False))
        return "\n".join(lines)

    @staticmethod
    def _boolean(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        text = str(value or "").strip().casefold()
        if text in {"true", "yes", "1"}:
            return True
        if text in {"false", "no", "0", ""}:
            return False
        raise ActionSchemaError(f"typed_boolean_value_invalid:{text}")

    def normalize(self, result: Mapping[str, Any]) -> Dict[str, Any]:
        if not isinstance(result, Mapping):
            raise ActionSchemaError("typed_backend_result_not_mapping")
        status = str(result.get("status") or "ok").strip().lower()
        # A bounded read without a complete execution scope is a backend
        # failure, not an empty set or a successful limited preview.
        if status == "incomplete":
            status = "failed"
        if status not in {"ok", "empty", "unsupported", "failed"}:
            raise ActionSchemaError(f"typed_backend_status_invalid:{status}")

        kind = str(result.get("kind") or result.get("handle_kind") or "").strip().lower()
        if kind not in HANDLE_KINDS:
            raise ActionSchemaError(f"typed_handle_kind_invalid:{kind or 'missing'}")

        items_raw = result.get("items")
        if items_raw is None:
            if kind == "entity_set":
                items_raw = result.get("members")
            elif kind == "binding_table":
                items_raw = result.get("rows")
            elif kind in {"value_set", "predicate_set"}:
                items_raw = result.get("values")
            elif kind == "fact_set":
                items_raw = result.get("facts")
        if items_raw is None:
            items: List[Any] = []
        elif isinstance(items_raw, (list, tuple, set)):
            items = _dedupe_items(items_raw)
        else:
            items = [copy.deepcopy(items_raw)]

        value_present = "value" in result or kind in {"scalar", "boolean"}
        value = copy.deepcopy(result.get("value")) if value_present else None
        if kind == "boolean" and value_present:
            value = self._boolean(value)

        exact_size_raw = result.get("exact_size")
        try:
            exact_size = int(exact_size_raw) if exact_size_raw is not None else len(items)
        except (TypeError, ValueError):
            exact_size = len(items)
        exact_size = max(0, exact_size)

        normalized: Dict[str, Any] = {
            "status": status,
            "kind": kind,
            "items": items,
            "exact_size": exact_size,
            "size_exact": bool(
                result.get("size_exact")
                if "size_exact" in result
                else exact_size_raw is not None
                or not bool(result.get("limited") or exact_size > len(items))
            ),
            "limited": bool(result.get("limited") or exact_size > len(items)),
            "backend_expr": copy.deepcopy(result.get("backend_expr")),
            "schema": copy.deepcopy(result.get("schema") or []),
            "provenance": copy.deepcopy(result.get("provenance") or {}),
            "frontier": copy.deepcopy(result.get("frontier") or {}),
            "debug": copy.deepcopy(result.get("debug") or {}),
            "reason": str(result.get("reason") or ""),
        }
        if value_present:
            normalized["value"] = value
        if kind in {"value_set", "predicate_set"}:
            # Do not upgrade inferred/default cardinality to a complete read.
            normalized["answer_read_complete"] = self.empty_answer_read(result) is not None
        return normalized

    def normalize_set(
        self,
        *,
        items: Iterable[Any],
        kind: str = "entity_set",
        backend_status: str = "ok",
        exact_size: Optional[int] = None,
        size_exact: bool = True,
        limited: bool = False,
        backend_expr: Any = None,
        provenance: Optional[Mapping[str, Any]] = None,
        reason: str = "",
    ) -> Dict[str, Any]:
        """Normalize a successfully authorized set-producing backend result.

        An exact zero-cardinality denotation is ``empty``, not a backend
        failure. Unsupported/failed backend statuses remain failures and are
        never converted into an empty handle.
        """

        normalized_items = _dedupe_items(items)
        status = str(backend_status or "ok").strip().lower()
        if status in {"ok", "empty"}:
            resolved_size = (
                max(0, int(exact_size))
                if exact_size is not None
                else len(normalized_items)
            )
            status = "empty" if resolved_size == 0 else "ok"
        return self.normalize(
            {
                "status": status,
                "kind": kind,
                "items": normalized_items,
                "exact_size": exact_size,
                "size_exact": bool(size_exact),
                "limited": bool(limited),
                "backend_expr": copy.deepcopy(backend_expr),
                "provenance": copy.deepcopy(dict(provenance or {})),
                "reason": str(reason or ""),
            }
        )

    @staticmethod
    def items_for_meta(result: Mapping[str, Any]) -> List[Any]:
        return list(result.get("items") or [])

    @staticmethod
    def empty_answer_read(result: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        """Adapt an exact typed value projection to the shared read receipt.

        Entity/fact previews are not answer projections. Require explicit
        backend completeness; absent size/status flags never attest emptiness.
        The renderer and evidence projection call this same decision owner.
        """
        if (result.get("kind") not in {"value_set", "predicate_set"}
                or result.get("answer_read_complete", True) is not True
                or result.get("status") not in {"ok", "empty"}
                or result.get("size_exact") is not True
                or type(result.get("exact_size")) is not int or result["exact_size"] != 0
                or result.get("limited") is not False or result.get("items") != []
                or "value" in result):
            return None
        return {"status": "complete", "complete": True, "values": []}

    def render_observation(
        self,
        *,
        display_id: Optional[str],
        action_name: str,
        action_args: Mapping[str, Any],
        result: Mapping[str, Any],
        preview_limit: int = 3,
    ) -> List[str]:
        kind = str(result.get("kind") or "")
        exact_size = int(result.get("exact_size") or 0)
        size_exact = bool(result.get("size_exact", True))
        items = list(result.get("items") or [])
        limited = bool(result.get("limited"))
        prefix = f"{display_id} := " if display_id else ""
        args_text = _short_json(dict(action_args or {}), limit=360)
        size_text = str(exact_size) if size_exact else f">={max(exact_size, len(items))}"
        lines = [f"{prefix}{action_name}({args_text}) | kind={kind} | size={size_text} [backend-backed]"]

        schema = result.get("schema") or []
        if schema:
            lines.append(f"Schema: {_short_json(schema, limit=500)}")
        provenance = result.get("provenance") or {}
        if provenance:
            lines.append(f"Provenance: {_short_json(provenance, limit=500)}")

        if "value" in result:
            lines.append(f"Value: {_short_json(result.get('value'), limit=500)}")
        if items:
            shown = items[: max(0, int(preview_limit))]
            suffix = ""
            hidden = max(0, exact_size - len(shown))
            if hidden or limited:
                suffix = f" ...(+{hidden})" if hidden else " [preview limited]"
            lines.append(f"Preview ({len(shown)}/{exact_size}): {_short_json(shown, limit=1200)}{suffix}")
        elif kind not in {"scalar", "boolean"}:
            lines.append("Preview (0/0): empty")

        answer_read = self.empty_answer_read(result)
        if answer_read is not None:
            lines.append("Answer-value read: " + json.dumps(answer_read, sort_keys=True))

        frontier = result.get("frontier") or {}
        if frontier:
            lines.append(f"Visible frontier: {_short_json(frontier, limit=700)}")
        return lines

    def observation_record(
        self,
        *,
        display_id: Any,
        result: Mapping[str, Any],
        preview_limit: int = 3,
    ) -> Dict[str, Any]:
        """Project exactly the bounded payload rendered to one observation."""

        def fully_rendered(value: Any, limit: int) -> Optional[Any]:
            try:
                text = json.dumps(
                    value,
                    ensure_ascii=False,
                    sort_keys=True,
                    default=str,
                )
            except Exception:
                text = str(value)
            return copy.deepcopy(value) if len(text) <= max(1, int(limit)) else None

        items = list(result.get("items") or ())
        shown_items = items[: max(0, int(preview_limit))]
        record: Dict[str, Any] = {
            "display_id": str(display_id or "").strip(),
            "kind": str(result.get("kind") or "").strip(),
        }
        answer_read = self.empty_answer_read(result)
        if answer_read is not None:
            record["feature_reads"] = {"value": answer_read}
        schema = result.get("schema") or []
        if schema:
            visible_schema = fully_rendered(schema, 500)
            if visible_schema is not None:
                record["schema"] = visible_schema
        if "value" in result:
            visible_value = fully_rendered(result.get("value"), 500)
            if visible_value is not None:
                record["value"] = visible_value
        if shown_items:
            visible_preview = fully_rendered(shown_items, 1200)
            if visible_preview is not None:
                record["preview_items"] = visible_preview
        frontier = result.get("frontier") or {}
        if frontier:
            visible_frontier = fully_rendered(frontier, 700)
            if visible_frontier is not None:
                record["frontier"] = visible_frontier
        return record


result_contract = ResultContract()


def normalize_typed_result(result: Mapping[str, Any]) -> Dict[str, Any]:
    return result_contract.normalize(result)


def normalize_set_result(**kwargs: Any) -> Dict[str, Any]:
    return result_contract.normalize_set(**kwargs)


def result_items_for_meta(result: Mapping[str, Any]) -> List[Any]:
    return result_contract.items_for_meta(result)


def render_typed_observation(
    *,
    display_id: Optional[str],
    action_name: str,
    action_args: Mapping[str, Any],
    result: Mapping[str, Any],
    preview_limit: int = 3,
) -> List[str]:
    return result_contract.render_observation(
        display_id=display_id,
        action_name=action_name,
        action_args=action_args,
        result=result,
        preview_limit=preview_limit,
    )


def typed_result_observation_record(
    *,
    display_id: Any,
    result: Mapping[str, Any],
    preview_limit: int = 3,
) -> Dict[str, Any]:
    return result_contract.observation_record(
        display_id=display_id,
        result=result,
        preview_limit=preview_limit,
    )


def projection_source_attestation(
    *,
    action_name: Any,
    from_set: Any = None,
    ids: Optional[Iterable[Any]] = None,
    attr: Any = None,
) -> Dict[str, Any]:
    """Record the structured source consumed by a projection action.

    This is runtime evidence, not a display string.  It lets parity and replay
    use the exact executed handle after grounding actions have shifted public
    PlanIR aliases.
    """

    return {
        "action_name": str(action_name or "").strip(),
        "from_set": str(from_set or "").strip(),
        "ids": [str(value) for value in (ids or []) if str(value or "").strip()],
        "attr": str(attr or "").strip(),
    }


__all__ = [
    "HANDLE_KINDS",
    "ResultContract",
    "normalize_set_result",
    "normalize_typed_result",
    "projection_source_attestation",
    "render_typed_observation",
    "result_contract",
    "result_items_for_meta",
    "typed_result_observation_record",
]
