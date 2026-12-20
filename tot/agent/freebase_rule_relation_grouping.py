from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


class FreebaseRuleRelationGrouper:
    """Build relation-group specs from Freebase-style relation strings.

    The output intentionally matches RelationGroupingEngine's existing
    _build_grouped_metadata_from_specs input shape. This class does not assign
    category ids and does not manage Expand state.
    """

    DEFAULT_METADATA_PREFIXES: Tuple[str, ...] = (
        "common.topic.",
        "type.object.",
        "type.type.",
        "kg.object_profile.",
        "freebase.",
    )

    def __init__(
        self,
        *,
        metadata_prefixes: Optional[Iterable[str]] = None,
        leaf_budget: int = 8,
        max_depth: int = 4,
    ) -> None:
        prefixes = tuple(
            str(p).strip()
            for p in (metadata_prefixes or self.DEFAULT_METADATA_PREFIXES)
            if str(p).strip()
        )
        self.metadata_prefixes = prefixes or self.DEFAULT_METADATA_PREFIXES
        self.leaf_budget = max(1, int(leaf_budget or 8))
        self.max_depth = max(1, int(max_depth or 4))

    def build_specs(
        self,
        *,
        items: Sequence[Dict[str, Any]],
        id_to_rel: Dict[str, str],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        valid_ids = [str(rid).strip() for rid in id_to_rel.keys() if str(rid).strip()]
        item_by_id = {str(item.get("id") or "").strip(): item for item in items or [] if isinstance(item, dict)}

        domains: "OrderedDict[str, OrderedDict[str, OrderedDict[str, List[str]]]]" = OrderedDict()
        metadata: "OrderedDict[str, OrderedDict[str, List[str]]]" = OrderedDict()
        fallback_ids: List[str] = []
        metadata_ids: List[str] = []
        malformed_ids: List[str] = []
        datatype_ids: List[str] = []
        cvt_like_ids: List[str] = []

        for rid in valid_ids:
            rel = str(id_to_rel.get(rid) or "").strip()
            item = item_by_id.get(rid) or {}
            if not rel:
                fallback_ids.append(rid)
                malformed_ids.append(rid)
                continue
            dst_hint = str(item.get("dst_type_hint") or "").strip()
            if self._looks_literal_type(dst_hint):
                datatype_ids.append(rid)
            if self._looks_cvt_like(rel, dst_hint):
                cvt_like_ids.append(rid)

            if self._is_metadata_relation(rel):
                namespace, prop = self._metadata_path(rel)
                if namespace not in metadata:
                    metadata[namespace] = OrderedDict()
                metadata[namespace].setdefault(prop, []).append(rid)
                metadata_ids.append(rid)
                continue

            parsed = self._parse_relation(rel)
            if parsed is None:
                fallback_ids.append(rid)
                malformed_ids.append(rid)
                continue
            domain, type_name, prop = parsed
            if domain not in domains:
                domains[domain] = OrderedDict()
            if type_name not in domains[domain]:
                domains[domain][type_name] = OrderedDict()
            domains[domain][type_name].setdefault(prop, []).append(rid)

        specs: List[Dict[str, Any]] = []
        for domain, type_map in domains.items():
            specs.append(self._domain_spec(domain, type_map))
        if fallback_ids:
            specs.append(
                {
                    "label": "Schema Fallback",
                    "description": "Relations that do not follow the domain.type.property pattern.",
                    "ids": list(fallback_ids),
                    "children": [],
                    "_force_page": len(fallback_ids) > self.leaf_budget,
                }
            )
        if metadata_ids:
            specs.append(self._metadata_spec(metadata, metadata_ids))

        parsed_relation_count = len(valid_ids) - len(fallback_ids)
        diagnostics = {
            "protocol": "freebase_rule_trie_v1",
            "backend": "rules",
            "input_relation_count": len(valid_ids),
            "grouped_relation_count": len(valid_ids),
            "parsed_relation_count": parsed_relation_count,
            "rule_coverage": float(parsed_relation_count) / float(max(1, len(valid_ids))),
            "metadata_relation_count": len(metadata_ids),
            "fallback_relation_count": len(fallback_ids),
            "malformed_relation_ids": list(malformed_ids),
            "datatype_relation_ids": list(datatype_ids),
            "cvt_like_relation_ids": list(cvt_like_ids),
            "domain_count": len(domains),
            "metadata_prefixes": list(self.metadata_prefixes),
            "leaf_budget": self.leaf_budget,
            "max_depth": self.max_depth,
        }
        return specs, diagnostics

    def _domain_spec(
        self,
        domain: str,
        type_map: "OrderedDict[str, OrderedDict[str, List[str]]]",
    ) -> Dict[str, Any]:
        all_ids = self._collect_type_map_ids(type_map)
        children: List[Dict[str, Any]] = []
        domain_label = self._label(domain)

        for type_name, prop_map in type_map.items():
            children.append(
                self._type_spec(
                    domain=domain,
                    type_name=type_name,
                    prop_map=prop_map,
                )
            )

        return {
            "label": domain_label,
            "description": f"Relations under {domain}.*",
            "ids": all_ids,
            "children": children,
        }

    def _type_spec(
        self,
        *,
        domain: str,
        type_name: str,
        prop_map: "OrderedDict[str, List[str]]",
    ) -> Dict[str, Any]:
        type_ids = [rid for ids in prop_map.values() for rid in ids]
        prop_items = list(prop_map.items())
        type_label = self._label(type_name)

        if len(prop_items) == 1:
            prop, ids = prop_items[0]
            prop_label = self._label(prop)
            label = f"{type_label} / {prop_label}"
            return {
                "label": label,
                "description": f"Relations under {domain}.{type_name}.{prop}",
                "ids": list(ids),
                "children": [],
                "_force_page": len(ids) > self.leaf_budget,
            }

        if len(type_ids) <= self.leaf_budget or self.max_depth <= 2:
            return {
                "label": type_label,
                "description": f"Relations under {domain}.{type_name}.*",
                "ids": list(type_ids),
                "children": [],
                "_force_page": len(type_ids) > self.leaf_budget,
            }

        children = [
            {
                "label": self._label(prop),
                "description": f"Relations under {domain}.{type_name}.{prop}",
                "ids": list(ids),
                "children": [],
                "_force_page": len(ids) > self.leaf_budget,
            }
            for prop, ids in prop_items
        ]
        return {
            "label": type_label,
            "description": f"Relations under {domain}.{type_name}.*",
            "ids": list(type_ids),
            "children": children,
        }

    def _metadata_spec(
        self,
        metadata: "OrderedDict[str, OrderedDict[str, List[str]]]",
        metadata_ids: Sequence[str],
    ) -> Dict[str, Any]:
        children: List[Dict[str, Any]] = []
        for namespace, prop_map in metadata.items():
            ids = [rid for prop_ids in prop_map.values() for rid in prop_ids]
            label = self._label(namespace)
            if len(ids) <= self.leaf_budget or self.max_depth <= 2:
                children.append(
                    {
                        "label": label,
                        "description": f"Metadata relations under {namespace}.*",
                        "ids": ids,
                        "children": [],
                        "_force_page": len(ids) > self.leaf_budget,
                    }
                )
                continue
            children.append(
                {
                    "label": label,
                    "description": f"Metadata relations under {namespace}.*",
                    "ids": ids,
                    "children": [
                        {
                            "label": self._label(prop),
                            "description": f"Metadata relation {namespace}.{prop}",
                            "ids": list(prop_ids),
                            "children": [],
                            "_force_page": len(prop_ids) > self.leaf_budget,
                        }
                        for prop, prop_ids in prop_map.items()
                    ],
                }
            )
        return {
            "label": "Metadata",
            "description": "Generic metadata, type, key, and profile relations.",
            "ids": list(metadata_ids),
            "children": children,
        }

    def _parse_relation(self, rel: str) -> Optional[Tuple[str, str, str]]:
        parts = [part.strip() for part in str(rel or "").split(".") if part.strip()]
        if len(parts) < 3:
            return None
        return parts[0], parts[1], ".".join(parts[2:])

    def _metadata_path(self, rel: str) -> Tuple[str, str]:
        parts = [part.strip() for part in str(rel or "").split(".") if part.strip()]
        if len(parts) >= 3:
            return ".".join(parts[:2]), ".".join(parts[2:])
        if len(parts) == 2:
            return parts[0], parts[1]
        return "metadata", str(rel or "").strip() or "unknown"

    def _is_metadata_relation(self, rel: str) -> bool:
        rel_s = str(rel or "").strip()
        return any(rel_s.startswith(prefix) for prefix in self.metadata_prefixes)

    def _looks_literal_type(self, type_hint: str) -> bool:
        t = str(type_hint or "").strip().lower()
        return bool(
            t.startswith("type.")
            or t.startswith("measurement_unit.")
            or "type.datetime" in t
            or "type.int" in t
            or "type.float" in t
            or "type.text" in t
        )

    def _looks_cvt_like(self, rel: str, dst_hint: str) -> bool:
        parsed = self._parse_relation(rel)
        if parsed is None:
            return False
        domain, _type_name, prop = parsed
        dst = str(dst_hint or "").split("(", 1)[0].strip()
        if not dst or "." not in dst:
            return False
        return dst.startswith(f"{domain}.") and dst.rsplit(".", 1)[-1] in {prop, prop.rstrip("_s")}

    def _collect_type_map_ids(self, type_map: "OrderedDict[str, OrderedDict[str, List[str]]]") -> List[str]:
        out: List[str] = []
        for prop_map in type_map.values():
            for ids in prop_map.values():
                out.extend(ids)
        return out

    def _label(self, value: str) -> str:
        text = str(value or "").strip()
        if not text:
            return "Unknown"
        text = text.replace(".", " ").replace("_", " ").replace("-", " ")
        words = [w for w in text.split() if w]
        if not words:
            return "Unknown"
        acronyms = {"api", "cvt", "id", "kg", "tv", "uri", "url"}
        return " ".join(word.upper() if word.lower() in acronyms else word[:1].upper() + word[1:] for word in words)
