from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from typing import Any, Optional

from tot.protocol.actions import ActionRegistry, action_registry


@dataclass(frozen=True)
class ObservationPresentationPolicy:
    """Episode-pinned presentation settings; semantics stay with their owners."""

    requested: str = "auto"
    effective: str = "legacy"
    member_limit: int = 8
    member_max_chars: int = 12000
    version: str = "tot.observation_policy.v1"

    @classmethod
    def resolve(cls, profile: Any = None, *, requested: Optional[str] = None,
                member_max_chars: int = 12000) -> "ObservationPresentationPolicy":
        requested = str(requested or os.getenv("TOT_OBSERVATION_STYLE", "auto")).strip().lower()
        if requested not in {"auto", "legacy", "compact_v1"}:
            raise ValueError("observation_style_invalid:" + requested)
        disclosure = getattr(profile, "schema_disclosure", None)
        protocol = getattr(getattr(disclosure, "active", None), "protocol", "")
        supported = protocol == "schema_disclosure_v2"
        if requested == "compact_v1" and not supported:
            raise ValueError("observation_style_unsupported:compact_v1:" + (protocol or "none"))
        effective = ("compact_v1" if supported else "legacy") if requested == "auto" else requested
        return cls(requested=requested, effective=effective,
                   member_max_chars=max(0, int(member_max_chars)))

    @property
    def compact(self) -> bool:
        return self.effective == "compact_v1"

    def assert_supported(self, profile: Any) -> None:
        disclosure = getattr(profile, "schema_disclosure", None)
        protocol = getattr(getattr(disclosure, "active", None), "protocol", "")
        if self.compact and protocol != "schema_disclosure_v2":
            raise ValueError("observation_style_unsupported:compact_v1:" + (protocol or "none"))

    def show_members(self, *, count: int, complete: bool, text_chars: int,
                     explicit: bool = False) -> bool:
        return bool(complete and (explicit or (
            0 <= count <= self.member_limit
            and (not self.member_max_chars or text_chars <= self.member_max_chars)
        )))

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["digest"] = hashlib.sha256(json.dumps(
            {k: v for k, v in payload.items() if k != "requested"}, sort_keys=True
        ).encode()).hexdigest()
        return payload

    @classmethod
    def from_dict(cls, payload: Optional[dict]) -> "ObservationPresentationPolicy":
        if not payload:
            return cls(requested="legacy", effective="legacy")
        if not isinstance(payload, dict):
            raise ValueError("observation_policy_invalid")
        value = cls(**{key: payload[key] for key in cls.__dataclass_fields__ if key in payload})
        if (value.effective not in {"legacy", "compact_v1"}
                or value.requested not in {"auto", "legacy", "compact_v1"}
                or value.version != cls().version or value.member_limit != cls().member_limit
                or value.member_max_chars < 0
                or payload.get("digest") != value.to_dict()["digest"]):
            raise ValueError("observation_policy_invalid")
        return value

    def restore(self, payload: Optional[dict]) -> "ObservationPresentationPolicy":
        if not payload:
            if self.requested == "compact_v1":
                raise ValueError("observation_policy_resume_style_mismatch")
            return replace(self, effective="legacy")
        saved = self.from_dict(payload)
        # Old unmarked episodes are legacy. Auto can read them; an explicitly
        # different style cannot silently resume or branch into that episode.
        if self.requested != "auto" and self.effective != saved.effective:
            raise ValueError("observation_policy_resume_style_mismatch")
        if payload and self.to_dict()["digest"] != saved.to_dict()["digest"]:
            if self.requested != "auto" or self.effective == saved.effective:
                raise ValueError("observation_policy_resume_settings_mismatch")
        return saved


@dataclass(frozen=True)
class PromptContractState:
    """State needed to render the dynamic phase contract."""

    show_finalization: bool = False
    profile: Any = None
    include_typed: Optional[bool] = None
    include_classset: bool = False
    question_only_inputs: bool = False
    starting_point_policy: str = "provided_roots_v1"
    observation_style: str = "legacy"
    resource_reference_mode: str = "id"
    category_reference_mode: str = "id"


class PromptContractRenderer:
    """Unique owner of state-dependent action/thought contract text."""

    def __init__(self, registry: ActionRegistry = action_registry) -> None:
        self._registry = registry

    @staticmethod
    def with_category_references(text: str, mode: str, *, include_help: bool = True) -> str:
        if mode != "label_v1":
            return text
        text = text.replace('"category_ids"', '"category_labels"')
        text = text.replace('"cat_01"', '"<displayed-category-label>"')
        text = text.replace('<visible-category-id>', '<displayed-category-label>')
        text = text.replace('<currently-visible-category-id>', '<displayed-category-label>')
        text = text.replace('copy the category ID', 'copy the displayed category label')
        if not include_help:
            return text
        return text + (
            '\nCategory selection: Expand/ExpandSeq use category_labels copied from the current '
            'menu in the stated scope. Use the full displayed choice when labels repeat. '
            'Only the displayed next_page may be selected; a compressed action is not a public menu. '
            'Every ExpandSeq choice must be visible before the entire call. '
            'Expand(catalog_scope="classes"|"identities", name="...") is a separate name lookup.\n'
        )

    def render_action_help(self, profile: Optional[str] = None) -> str:
        """Compose action signatures and the single schema-disclosure contract."""

        if profile is not None:
            signatures = self._registry.prompt_help(profile)
        else:
            signatures = "Action arguments (use only names allowed by the current phase):\n"
            for name in self._registry.public_action_names():
                spec = self._registry.resolve(name)
                # The query variant is introduced by the episode policy, not
                # advertised to legacy callers by a global schema change.
                args = tuple(key for key in spec.allowed_args if name != "RetrieveNode" or key != "query")
                signatures += f"- {name}: {', '.join(args)}\n"
            signatures += "\n"
        return signatures + self.render_schema_disclosure_help()

    @staticmethod
    def with_starting_point_policy(text: str, policy: str) -> str:
        if policy != "retrieve_tree":
            return text
        # Only owner-rendered static instructions/examples pass here; question
        # text and observation history are never rewritten.
        import re
        text = text.replace("RetrieveNode.keyword", "RetrieveNode.query")
        text = text.replace("RetrieveNode: keyword", "RetrieveNode: query")
        return re.sub(r'("name"\s*:\s*"RetrieveNode"\s*,\s*"args"\s*:\s*\{\s*)"keyword"',
                      r'\1"query"', text)

    def with_observation_style(self, text: str, policy: ObservationPresentationPolicy, *, profile=None) -> str:
        """Replace only this owner's static contract, never question/history."""
        if not policy.compact:
            return text
        return text.replace(self.render_schema_disclosure_help(), self.render_compact_schema_help(profile=profile))

    def render_compact_schema_help(self, *, profile=None) -> str:
        text = (
            "Schema disclosure:\n"
            "- Use public IDs and capabilities in their stated scope; directions are separate.\n"
            "- Small schema groups are fully listed. Expand a displayed category for more entries; "
            "follow only its displayed next_page. Menus disclose schema, not values or matching-node counts.\n"
            "- Filter needs a public field, a compatible type, and a question-supported or public value. "
            "NodeFeature reads values; constant Filter and OrderBy do not need a value read first.\n"
            "- Entity fields and fact qualifiers have separate scopes. Qualifier conditions use the "
            "fact-aware actions and apply only to those matching facts.\n"
            "- Set-level actions use the complete execution scope while members are hidden. "
            "SetView opens member browsing; SelectSetBuckets creates the selected subset.\n"
            "- Class IDs are disclosed through catalog_scope=classes even before a set exists. "
            "ClassSet, when offered, selects a public class; class filters also use this catalog. "
            "Identity catalogs remain available for additional entities.\n"
            "- Every ExpandSeq entry must be public before the whole action; do not use a child/page "
            "revealed by an earlier substep. A consumed category may be reopened when offered again.\n"
            '- When ready, submit your answer with Finish. Use "final answer": [] for no answers. '
            "Answer correctness is evaluated after submission.\n\n"
        )
        names = self._registry.public_action_names(profile=profile)
        if profile is not None and "MatchFact" not in names:
            text = text.replace(
                "- Entity fields and fact qualifiers have separate scopes. Qualifier conditions use the "
                "fact-aware actions and apply only to those matching facts.\n", "")
        return text

    @staticmethod
    def render_compact_examples() -> str:
        return (
            "### Example QA: independent schema illustration ###\n"
            "Example IDs below are not evidence for the current question.\n"
            "Question: Which entries have a measurement greater than 2?\n"
            "Observation:\n"
            "S0 | kind=entity_set | size=500 (exact)\n"
            "Members: hidden; operations use the complete execution scope.\n"
            "Schema scope: S0 entities\n"
            "Features [entities]: 1 unique ID | fully shown\n"
            "  example.measurement | type=number | filter/order/project\n"
            "Thought: I should decide the next action based on the current context.\n"
            'Action: {"name":"Filter","args":{"from_set":"S0","attr":"example.measurement","op":">","value":2}}\n'
            "Observation:\n"
            "S1 | kind=entity_set | size=42 (exact)\n"
            "Source: Filter(S0, example.measurement > 2)\n"
            "Members: hidden; operations use the complete execution scope.\n"
            "Schema scope: S1 entities\n"
            "Features [entities]: 1 unique ID | fully shown\n"
            "  example.measurement | type=number | filter/order/project\n"
            "### End example ###\n"
        )

    @staticmethod
    def render_schema_disclosure_help() -> str:
        return (
            "Schema disclosure:\n"
            "- Relation, field, class and qualifier categories use the same Expand action; "
            "copy the category ID and its source scope from the current public Observation. "
            "Schema capability and direction apply only to that scope.\n"
            "- Small schema lists show exact entries directly, without Expand; fields include types. A visible field and "
            "compatible type support Filter or OrderBy without first reading its values; "
            "Filter also needs a question-grounded or otherwise publicly supported value.\n"
            "- Large schema lists use labeled categories, including original ontology namespaces "
            "under the same navigation rules. Expand reveals schema names, types, "
            "directions and units, not actual field values, frequencies or matching-node counts. "
            "A selected small unpaged branch shows its entries directly; single-child paths "
            "may open automatically. Only a large category leaf uses pages.\n"
            "- For each source scope and paginated parent, choose only its displayed next_page. "
            "Never invent a page ID or jump to a hidden page.\n"
            "- Every ExpandSeq substep must use a category already public in the same "
            "pre-action Observation for its own scope. A later substep cannot use a child "
            "or page that an earlier substep would reveal. Use another action after observing it.\n"
            "- NodeFeature reads values, not the schema menu. Automatic prerequisite reads "
            "are only for an explicit FeatureReference in the semantic plan: read its "
            "disclosed reference scope and field, not the target set's entire column. "
            "FeatureReference is internal metadata, not a model action. Ordinary constant "
            "Filter and OrderBy do not require NodeFeature. Final-answer value reads remain valid.\n"
            '- When ready, submit your answer with Finish. Use "final answer": [] for no answers. '
            "Answer correctness is evaluated after submission.\n"
            '- If ClassSet is offered and no set exists yet, a displayed class catalog can be '
            'opened with {"name":"Expand","args":{"catalog_scope":"classes",'
            '"category_ids":["<visible-category-id>"]}}. Select a class only after its exact '
            "ID and label are public; do not create a fake entity set to browse classes.\n"
            "- After a successful action consumes a disclosed schema surface, its expansion "
            "history may be collapsed. Re-expand a currently offered category when needed; "
            "this is valid even if the same Expand signature was used earlier.\n\n"
        )

    @staticmethod
    def render_class_root_help() -> str:
        """Optional ClassSet/Count signatures, independent of benchmark names."""

        return (
            "\n\nClass-root actions:\n"
            '- {"name":"ClassSet","args":{"type":"<public-class-id>"}}\n'
            '- {"name":"Count","args":{"from_set":"<set-id>"}}\n'
            "ClassSet may be the first semantic action when the class ID is already "
            "public. Otherwise disclose it through the class catalog first. Use an "
            "exact class ID, not an entity ID or an undisclosed natural-language label."
        )

    def render_phase_tail(self, phase: str, state: PromptContractState) -> str:
        allowed = self._registry.render_allowed_names(
            profile=state.profile,
            include_typed=state.include_typed,
            include_classset=state.include_classset,
            include_finish=True,
        )

        if phase == "action":
            if state.show_finalization:
                return (
                    "System: PLAN COMPLETE \u2014 output exactly ONE Finish JSON now.\n"
                    "No other actions. No 'Thought:' line. No extra text."
                )
            contract = (
                "System: Output exactly ONE Action JSON on a single line. Do not write any 'Thought:' line.\n"
                "[CONTRACT\u2013ACTION]\n"
                "Output exactly ONE JSON object on a single line.\n"
                f"- Allowed names: {allowed}\n"
                "- Use double quotes; no trailing text.\n"
                "- INCREMENTAL ONLY: make the minimal change needed; avoid repeating an action "
                "without new evidence or progress. Re-expansion after a consumed surface "
                "is allowed when the category is offered again.\n"
                "- If the Observation says a large set requires SetView, call SetView first for explicit member/id browsing such as Hop(src) or NodeFeature(ids). Set-level actions including Hop(from_set), Expand(from_set), NodeFeature(from_set), and set ops can use the set directly. If it asks for type buckets, call SelectSetBuckets next.\n"
                "- Use only currently public schema and categories for the requested scope. "
                "Follow the Schema disclosure contract for Expand, ExpandSeq and next_page."
            )
            if state.observation_style == "compact_v1":
                contract = contract.replace(
                    "- If the Observation says a large set requires SetView, call SetView first for explicit member/id browsing such as Hop(src) or NodeFeature(ids). Set-level actions including Hop(from_set), Expand(from_set), NodeFeature(from_set), and set ops can use the set directly. If it asks for type buckets, call SelectSetBuckets next.\n",
                    "- Use set handles for complete set-level operations; explicit member browsing follows the displayed SetView/bucket state.\n",
                )
            if state.starting_point_policy == "retrieve_tree":
                contract += (
                    '\n- QUERY START: call {"name":"RetrieveNode","args":{"query":"<name or description>"}}. '
                    "The query need not name a previously disclosed identity. The tool returns a complete "
                    "candidate set handle and its relation/feature tree. Use Expand and existing set actions "
                    "on that handle to resolve ambiguity. Candidate previews do not define the set. "
                    "Additional queries are allowed within the normal action budget; keyword retrieval "
                    "and benchmark starting IDs are unavailable."
                )
            elif state.question_only_inputs:
                contract += (
                    "\n- QUESTION-ONLY START: RetrieveNode selects an identity already disclosed "
                    "in public evidence; it does not search undisclosed names. A question mention "
                    "or model interpretation alone does not authorize retrieval. First open a "
                    "relevant displayed candidate category with "
                    '{"name":"Expand","args":{"catalog_scope":"identity_candidates",'
                    '"category_ids":["<currently-visible-category-id>"]}}. '
                    "Use catalog_scope=identities for the global identity catalog, or classes "
                    "for the class catalog. Follow displayed child categories/next_page until "
                    "the desired exact identity ID and label are public, then use that ID as "
                    "RetrieveNode.keyword. On identity_not_visible, disclose a candidate before "
                    "retrying. No starting ID is supplied by the benchmark."
                )
            if state.resource_reference_mode == "named_v2":
                contract += (
                    '\nNamed filters: Filter(value="<name>", value_type="entity_name") matches exact normalized names '
                    'or native aliases of objects of the specified relation within the entire source set. '
                    'Names are lowercase with collapsed spaces/tabs/newlines; no fuzzy matching. '
                    'A name may come from graph knowledge and need not be pre-disclosed. '
                    'All homonymous matches are retained; no match gives an empty set. != excludes any matching object. '
                    'The source set, field, direction and resource type must still be public and compatible. '
                    'ClassSet(type="<class name>", value_type="class_name") still requires a unique type; '
                    'for ambiguous names, choose a displayed ClassSet(type="<public type ID>") using its label, '
                    'ontology path, description, parents or declared relation notes and the question. '
                    'Such a public schema choice does not require a globally unique name. '
                    'Type description notes do not authorize those fields on a set. '
                    'Expand(catalog_scope="identities"|"classes", name="<name>") lists identities; follow only its displayed after cursor. '
                    'KQA Filter(attr="pred:instance_of", value="<concept name>", value_type="class_name_set") '
                    'keeps the original concept-name and hierarchy semantics. Literal and qualifier rules are unchanged.\n'
                )
            elif state.resource_reference_mode == "named_v1":
                contract += (
                    '\nNamed resource references: Filter(value="<name>", value_type="entity_name") and '
                    'ClassSet(type="<class name>", value_type="class_name") resolve a graph name internally. '
                    'The name may come from reasonable graph knowledge; it need not appear in the question or a prior Observation. '
                    'The source set and field must still be public and type-compatible. Unique names execute directly without first displaying a MID. '
                    'Unresolved or ambiguous names do not create an empty result set. '
                    'Expand(catalog_scope="identities"|"classes", name="<name>") lists candidates; follow only its displayed after cursor. '
                    'Choose an explicit public ID only after disambiguation. '
                    'For KQA concept membership, Filter(attr="pred:instance_of", value="<concept name>", value_type="class_name_set") '
                    'retains all matching concepts and their existing hierarchy semantics. Ordinary literals and qualifier values keep their original rules.\n'
                )
            return self.with_category_references(contract, state.category_reference_mode, include_help=False)

        if phase == "thought":
            if state.observation_style == "compact_v1":
                return (
                    "System: Use the fixed neutral Thought. No action, plan hint or answer.\n"
                    "[CONTRACT–THOUGHT]\n"
                    "Thought: I should decide the next action based on the current context."
                )
            contract = (
                "System: Respond with 'Thought: <your thought>' only.\n"
                "[CONTRACT\u2013THOUGHT]\n"
                "Output exactly ONE line matching: ^Thought: [^\\n]+$\n"
                "- ONE line only; no JSON/Action/Observation or code fences.\n"
                "- Planning only. If you can answer now, say you will call `Finish` next (do NOT output JSON here).\n"
                "- INCREMENTAL ONLY: smallest next step; do NOT restate or retract earlier content.\n"
                "\nThought: "
            )
            if state.show_finalization:
                contract += (
                    "\n\n[FINALIZATION]\n"
                    "Plan completed \u2014 your single Thought must state you will call `Finish` next."
                )
            return self.with_category_references(contract, state.category_reference_mode, include_help=False)
        return ""

    @staticmethod
    def render_history_help(policy) -> str:
        detail = ""
        if policy.retain_attempts:
            detail = (" Read-only History blocks contain past actions and result summaries."
                      " They do not grant permission to use hidden evidence.")
        return (f"\n\nHistory: the last {policy.window} actions on the current path retain "
                "their complete Observations. Earlier outputs are compressed."
                f"{detail} Set Registry handles remain usable for Union, Intersect and Diff."
                " Graph operations use currently disclosed schema and values.\n")


prompt_contract_renderer = PromptContractRenderer()


__all__ = [
    "ObservationPresentationPolicy",
    "PromptContractRenderer",
    "PromptContractState",
    "prompt_contract_renderer",
]
