from __future__ import annotations

import copy
import json
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .linear_plan_generator import convert_minimal_to_stage_steps
from .sql2linear_pipeline import PipelineOutput, Step
from tot.protocol.intents import ClassReference, QuestionLiteral


VALUE_TYPES = {
    "FilterStr": "string",
    "FilterNum": "quantity",
    "FilterYear": "year",
    "FilterDate": "date",
    "QFilterStr": "string",
    "QFilterNum": "quantity",
    "QFilterYear": "year",
    "QFilterDate": "date",
    "VerifyStr": "string",
    "VerifyNum": "quantity",
    "VerifyYear": "year",
    "VerifyDate": "date",
}


def _rel(value: Any) -> str:
    text = " ".join(str(value or "").split())
    return text if text.startswith("rel:") else f"rel:{text}"


def _attr(value: Any) -> str:
    text = " ".join(str(value or "").split())
    return text if text.startswith("attr:") else f"attr:{text}"


def _qual(value: Any) -> str:
    text = " ".join(str(value or "").split())
    return text if text.startswith("qual:") else f"qual:{text}"


class _Builder:
    def __init__(self) -> None:
        self.steps: List[Step] = []
        self.counter = 0
        self._common_subexpressions: Dict[Tuple[str, str, Tuple[str, ...], str], str] = {}

    def sid(self) -> str:
        value = f"S{self.counter}"
        self.counter += 1
        return value

    def add(
        self,
        op: str,
        args: Mapping[str, Any],
        requires: Sequence[str] = (),
        *,
        produces: Optional[str] = None,
        produces_type: Optional[str] = None,
    ) -> str:
        args = copy.deepcopy(dict(args or {}))
        if "value" in args:
            if op in {"MATCH_FACT", "COMPARE"}:
                # KoPL can_compare requires identical units for quantities.
                # Preserve this condition publicly; it has no effect on other
                # datatypes, including keys whose type is resolved at runtime.
                args["unit_policy"] = "same_unit"
            # This declares the semantic source, not evidence that the gold
            # constant is public. Grounding must still prove it in context.
            source = (
                ClassReference(str(args["value"]))
                if op == "FILTER" and args.get("attr") == "pred:instance_of"
                else QuestionLiteral(copy.deepcopy(args["value"]))
            )
            args["value_sources"] = {"args.value": source.to_dict()}
        normalized_requires = tuple(str(value) for value in requires if value)
        expression_key = (
            str(op or "").upper(),
            json.dumps(dict(args or {}), ensure_ascii=False, sort_keys=True, default=str),
            normalized_requires,
            str(produces_type or ""),
        )
        if produces is None and expression_key in self._common_subexpressions:
            return self._common_subexpressions[expression_key]

        output = produces if produces is not None else self.sid()
        self.steps.append(
            Step(
                op=op,
                args=copy.deepcopy(dict(args or {})),
                produces=output,
                requires=list(normalized_requires),
                uid=f"s{len(self.steps)}",
                produces_type=produces_type,
            )
        )
        if produces is None and output:
            self._common_subexpressions[expression_key] = output
        return output or ""


def _dep_aliases(step: Mapping[str, Any], aliases: Mapping[int, str]) -> List[str]:
    out: List[str] = []
    for raw in step.get("dependencies") or []:
        try:
            index = int(raw)
        except (TypeError, ValueError):
            raise ValueError(f"kqapro_dependency_invalid:{raw}")
        if index not in aliases:
            raise ValueError(f"kqapro_dependency_unbound:{index}")
        out.append(aliases[index])
    return out


def _op(value: Any) -> str:
    text = str(value or "=").strip().lower()
    return {
        "equal": "=",
        "equals": "=",
        "greater": ">",
        "less": "<",
        "largest": "DESC",
        "smallest": "ASC",
    }.get(text, text)


def _orient_counted_relation_intersections(
    steps: List[Step], relation_inverse_resolver: Optional[Callable[[Any], bool]],
) -> List[Step]:
    """A ∩ neighbors(B, R) → matching heads(A, B, inverse(R)), for count only.

    This is a source-semantic rewrite, not a grounding fallback. Only a
    single-use, unqualified Relate, optional concept filters, And and terminal
    Count are eligible. Concept filters move to A before the bounded match.
    Count observes entity membership, never order or fact IDs.
    The backend must certify both directions have identical edge membership.
    """
    if (not callable(relation_inverse_resolver) or not steps
            or steps[-1].op != "AGGREGATE" or steps[-1].args.get("op") != "count"):
        return steps
    by_output = {step.produces: step for step in steps if step.produces}
    consumers: Dict[str, List[Step]] = {}
    for step in steps:
        for source in step.requires:
            consumers.setdefault(source, []).append(step)
    intersection = by_output.get(steps[-1].args.get("from_set"))
    if (intersection is None or intersection.op != "INTERSECT"
            or len(intersection.requires) != 2
            or consumers.get(intersection.produces) != [steps[-1]]):
        return steps
    # Conservative first scope: no qualifier, projection selection, ordering,
    # or other provenance-sensitive operation anywhere in this source plan.
    for step in steps[:-1]:
        if step.op == "PROJECT" and step.args.get("source") in {"all_entities", "named_entities"}:
            continue
        if step.op == "FILTER" and step.args.get("attr") == "pred:instance_of":
            continue
        if step.op == "INTERSECT":
            continue
        if step.op == "MATCH_FACT" and step.args.get("scope") in {"attribute", "relation"}:
            continue
        return steps
    for position, source in enumerate(intersection.requires):
        related = by_output.get(source)
        filters = []
        child = intersection
        while (related is not None and related.op == "FILTER"
               and related.args.get("attr") == "pred:instance_of"
               and related.args.get("op") == "=="
               and len(related.requires) == 1
               and consumers.get(related.produces) == [child]):
            filters.append(related)
            child = related
            related = by_output.get(related.args.get("from_set"))
        if (related is None or related.op != "MATCH_FACT"
                or set(related.args) != {"from_set", "scope", "key", "direction", "output"}
                or related.args["scope"] != "relation" or related.args["output"] != "other"
                or related.args["direction"] not in {"forward", "backward"}
                or consumers.get(related.produces) != [child]):
            continue
        if relation_inverse_resolver(related.args["key"]) is not True:
            continue
        other = intersection.requires[1 - position]
        replacements = []
        for original in reversed(filters):
            constrained = copy.deepcopy(original)
            constrained.args["from_set"] = other
            constrained.requires = [other]
            replacements.append(constrained)
            other = constrained.produces
        args = {"head_set": other, "tail_set": related.args["from_set"],
                "scope": "relation", "key": related.args["key"],
                "direction": "forward" if related.args["direction"] == "backward" else "backward",
                "output": "head"}
        rewritten = copy.deepcopy(intersection)
        rewritten.op, rewritten.args = "MATCH_FACT", args
        rewritten.requires = [args["head_set"], args["tail_set"]]
        replacements.append(rewritten)
        removed = {id(step) for step in [related, *filters]}
        return [replacement for step in steps if id(step) not in removed
                for replacement in (replacements if step is intersection else [step])]
    return steps


def build_visible_plan(
    program: Sequence[Mapping[str, Any]],
    *,
    value_type_resolver: Optional[Callable[[Any], Any]] = None,
    relation_inverse_resolver: Optional[Callable[[Any], bool]] = None,
) -> Tuple[List[Step], List[str]]:
    builder = _Builder()
    aliases: Dict[int, str] = {}
    root_handles: Dict[Tuple[str, str], str] = {}
    gated: List[str] = []

    for index, raw_step in enumerate(program or []):
        if not isinstance(raw_step, Mapping):
            gated.append(f"kqapro_step_not_mapping:{index}")
            continue
        fn = str(raw_step.get("function") or "").strip()
        inputs = list(raw_step.get("inputs") or [])
        try:
            deps = _dep_aliases(raw_step, aliases)
        except ValueError as exc:
            gated.append(str(exc))
            continue

        try:
            if fn == "FindAll":
                root_key = ("all_entities", "")
                out = root_handles.get(root_key) or builder.add(
                    "PROJECT", {"source": "all_entities"}
                )
                root_handles[root_key] = out
            elif fn == "Find":
                entity_name = str(inputs[0])
                root_key = ("named_entities", entity_name)
                out = root_handles.get(root_key) or builder.add(
                    "PROJECT",
                    {"source": "named_entities", "name": entity_name},
                )
                root_handles[root_key] = out
            elif fn == "FilterConcept":
                out = builder.add(
                    "FILTER",
                    {
                        "from_set": deps[0],
                        "attr": "pred:instance_of",
                        "op": "==",
                        "value": inputs[0],
                    },
                    deps,
                )
            elif fn in {"FilterStr", "FilterNum", "FilterYear", "FilterDate"}:
                op = inputs[2] if len(inputs) > 2 else "="
                out = builder.add(
                    "MATCH_FACT",
                    {
                        "from_set": deps[0],
                        "scope": "attribute",
                        "key": _attr(inputs[0]),
                        "value": inputs[1],
                        "value_type": VALUE_TYPES[fn],
                        "op": _op(op),
                        "output": "head",
                    },
                    deps,
                )
            elif fn in {"QFilterStr", "QFilterNum", "QFilterYear", "QFilterDate"}:
                op = inputs[2] if len(inputs) > 2 else "="
                out = builder.add(
                    "MATCH_FACT",
                    {
                        "from_set": deps[0],
                        "scope": "qualifier",
                        "qualifier_key": _qual(inputs[0]),
                        "value": inputs[1],
                        "value_type": VALUE_TYPES[fn],
                        "op": _op(op),
                        "output": "current",
                    },
                    deps,
                )
            elif fn == "Relate":
                direction = str(inputs[1] if len(inputs) > 1 else "forward").lower()
                out = builder.add(
                    "MATCH_FACT",
                    {
                        "from_set": deps[0],
                        "scope": "relation",
                        "key": _rel(inputs[0]),
                        "direction": direction,
                        "output": "other",
                    },
                    deps,
                )
            elif fn == "And":
                out = builder.add("INTERSECT", {"sets": deps}, deps)
            elif fn == "Or":
                out = builder.add("UNION", {"sets": deps}, deps)
            elif fn == "What":
                out = builder.add("PROJECT", {"from_set": deps[0], "field": "name", "selection": "first"}, deps)
            elif fn == "Count":
                out = builder.add("AGGREGATE", {"from_set": deps[0], "op": "count"}, deps)
            elif fn == "SelectAmong":
                direction = "DESC" if _op(inputs[1]) == "DESC" else "ASC"
                ordered = builder.add(
                    "ORDER_BY",
                    {"from_set": deps[0], "attr": _attr(inputs[0]), "dir": direction},
                    deps,
                )
                top = builder.add("TOPK", {"from_set": ordered, "k": 1}, [ordered])
                out = builder.add("PROJECT", {"from_set": top, "field": "name"}, [top])
            elif fn == "SelectBetween":
                combined = builder.add("UNION", {"sets": deps}, deps)
                direction = "DESC" if _op(inputs[1]) == ">" else "ASC"
                ordered = builder.add(
                    "ORDER_BY",
                    {"from_set": combined, "attr": _attr(inputs[0]), "dir": direction},
                    [combined],
                )
                top = builder.add("TOPK", {"from_set": ordered, "k": 1}, [ordered])
                out = builder.add("PROJECT", {"from_set": top, "field": "name"}, [top])
            elif fn == "QueryAttr":
                facts = builder.add(
                    "MATCH_FACT",
                    {
                        "from_set": deps[0],
                        "scope": "attribute",
                        "key": _attr(inputs[0]),
                        "output": "fact",
                    },
                    deps,
                )
                out = builder.add(
                    "PROJECT",
                    {"from_set": facts, "field": "value", "selection": "last"},
                    [facts],
                )
            elif fn == "QueryAttrUnderCondition":
                facts = builder.add(
                    "MATCH_FACT",
                    {
                        "from_set": deps[0],
                        "scope": "attribute",
                        "key": _attr(inputs[0]),
                        "output": "fact",
                    },
                    deps,
                )
                qualified = builder.add(
                    "MATCH_FACT",
                    {
                        "from_set": facts,
                        "scope": "qualifier",
                        "qualifier_key": _qual(inputs[1]),
                        "value": inputs[2],
                        "op": "=",
                        "output": "fact",
                    },
                    [facts],
                )
                out = builder.add(
                    "PROJECT",
                    {"from_set": qualified, "field": "value", "selection": "first"},
                    [qualified],
                )
            elif fn in {"VerifyStr", "VerifyNum", "VerifyYear", "VerifyDate"}:
                op = inputs[1] if len(inputs) > 1 else "="
                out = builder.add(
                    "COMPARE",
                    {
                        "from_set": deps[0],
                        "value": inputs[0],
                        "value_type": VALUE_TYPES[fn],
                        "op": _op(op),
                        "mode": "any",
                    },
                    deps,
                )
            elif fn == "QueryRelation":
                facts = builder.add(
                    "MATCH_FACT",
                    {
                        "head_set": deps[0],
                        "tail_set": deps[1],
                        "scope": "relation",
                        "key": "*",
                        "direction": "forward",
                        "output": "fact",
                    },
                    deps,
                )
                out = builder.add(
                    "PROJECT",
                    {"from_set": facts, "field": "predicate", "selection": "last"},
                    [facts],
                )
            elif fn == "QueryAttrQualifier":
                value_type = ""
                if callable(value_type_resolver):
                    try:
                        value_type = str(value_type_resolver(inputs[0]) or "").strip().lower()
                    except Exception:
                        value_type = ""
                match_args = {
                    "from_set": deps[0],
                    "scope": "attribute",
                    "key": _attr(inputs[0]),
                    "value": inputs[1],
                    "op": "=",
                    "output": "fact",
                }
                if value_type:
                    match_args["value_type"] = value_type
                facts = builder.add(
                    "MATCH_FACT",
                    match_args,
                    deps,
                )
                out = builder.add(
                    "PROJECT",
                    {
                        "from_set": facts,
                        "field": "qualifier",
                        "qualifier_key": _qual(inputs[2]),
                        "selection": "first",
                    },
                    [facts],
                )
            elif fn == "QueryRelationQualifier":
                facts = builder.add(
                    "MATCH_FACT",
                    {
                        "head_set": deps[0],
                        "tail_set": deps[1],
                        "scope": "relation",
                        "key": _rel(inputs[0]),
                        "direction": "forward",
                        "output": "fact",
                    },
                    deps,
                )
                out = builder.add(
                    "PROJECT",
                    {
                        "from_set": facts,
                        "field": "qualifier",
                        "qualifier_key": _qual(inputs[1]),
                        "selection": "first",
                    },
                    [facts],
                )
            else:
                gated.append(f"unsupported_kqapro_function:{fn or 'missing'}")
                continue
        except (IndexError, TypeError, ValueError) as exc:
            gated.append(f"invalid_kqapro_step:{index}:{fn}:{exc}")
            continue
        aliases[index] = out

    return (_orient_counted_relation_intersections(builder.steps, relation_inverse_resolver)
            if not gated else builder.steps), gated


def _visible_text(steps: Sequence[Step], question: str, gated: Sequence[str]) -> str:
    lines = [f"Q: {str(question or '').strip()}", "Plan"]
    if gated:
        lines.insert(0, f"(gated: {', '.join(gated)})")
    for index, step in enumerate(steps):
        args = ", ".join(f"{key}={value}" for key, value in (step.args or {}).items())
        suffix = f" -> {step.produces}" if step.produces else ""
        lines.append(f"{index}. {step.op}({args}){suffix}")
    return "\n".join(lines) + "\n"


def compile_program(
    *,
    program: Sequence[Mapping[str, Any]],
    question: str = "",
    raw: Optional[Mapping[str, Any]] = None,
    value_type_resolver: Optional[Callable[[Any], Any]] = None,
    relation_inverse_resolver: Optional[Callable[[Any], bool]] = None,
    **_: Any,
) -> PipelineOutput:
    steps, gated = build_visible_plan(
        program or [],
        value_type_resolver=value_type_resolver,
        relation_inverse_resolver=relation_inverse_resolver,
    )
    struct_steps: List[Dict[str, Any]] = []
    for index, step in enumerate(steps):
        record = step.to_minimal()
        record["uid"] = record.get("uid") or f"s{index}"
        struct_steps.append(record)
    stage_steps = convert_minimal_to_stage_steps(struct_steps)
    validation_issues: List[Dict[str, Any]] = []
    status = "executable"
    if not program:
        status = "invalid_plan"
        validation_issues.append({"kind": "empty_kqapro_program"})
    elif gated:
        # KoPL is an ordered executable program. A partially lowered program
        # cannot preserve the source dataflow, so fail closed instead of
        # treating the surviving prefix as a complete plan.
        status = "unsupported"
        validation_issues.extend(
            {"kind": "unlowered_kqapro_step", "reason": str(reason)}
            for reason in gated
        )
    complete = status == "executable"
    return PipelineOutput(
        L1_ast=copy.deepcopy(list(program or [])),
        L2_native_steps=[],
        L2_native_plan_text=json_program(program),
        L3b_visible_steps=list(steps),
        L3b_visible_struct_steps=struct_steps,
        stage_linear_steps=stage_steps,
        plan_text=_visible_text(steps, question, gated),
        gated_reasons=list(gated),
        status=status,
        validation_issues=validation_issues,
        constraint_coverage=1.0 if complete else 0.0,
        source_coverage=1.0 if complete else 0.0,
        answer_agg=None,
        answer_agg_var=None,
    )


def json_program(program: Sequence[Mapping[str, Any]]) -> str:
    import json

    return json.dumps(list(program or []), ensure_ascii=False, separators=(",", ":"))


__all__ = ["build_visible_plan", "compile_program"]
