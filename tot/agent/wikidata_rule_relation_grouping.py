from __future__ import annotations

import json
import os
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


class WikidataRuleRelationGrouper:
    """Build stable relation-group specs for Wikidata property relations.

    Wikidata relations are flat ids (wdt:P19, pq:P580, ...), so this grouper
    uses a fixed schema-aware taxonomy instead of question-dependent grouping:
    relation form -> semantic/domain bucket -> individual role/property leaves.
    """

    TIME_PROPERTIES = {"P580", "P582", "P585", "P571", "P576", "P577", "P569", "P570"}
    TYPE_PROPERTIES = {"P31", "P279"}
    LOCATION_TOKENS = {
        "place",
        "location",
        "country",
        "city",
        "capital",
        "coordinate",
        "located",
        "headquarters",
        "continent",
        "region",
        "birthplace",
        "deathplace",
    }
    PEOPLE_TOKENS = {
        "birth",
        "death",
        "spouse",
        "child",
        "father",
        "mother",
        "occupation",
        "citizenship",
        "educated",
        "member",
        "employer",
        "position",
        "office",
    }
    ORG_TOKENS = {"company", "organization", "organisation", "operator", "owned", "publisher", "record label"}
    CREATIVE_TOKENS = {"film", "album", "book", "work", "author", "director", "cast", "genre", "publication"}
    EVENT_TOKENS = {"event", "award", "winner", "participant", "competition", "season", "point in time"}
    MEASURE_TOKENS = {"population", "area", "height", "length", "mass", "quantity", "number", "amount"}
    IDENTIFIER_TOKENS = {"id", "identifier", "code", "isbn", "doi", "url"}

    FORM_LABELS = {
        "wdt": ("Direct Properties", "Normal entity-to-value Wikidata direct claims."),
        "p": ("Statement Edges", "Entity-to-statement-node edges for qualified Wikidata claims."),
        "ps": ("Statement Main Values", "Statement-node main-value properties."),
        "pq": ("Qualifiers", "Statement-node qualifier properties such as start time or point in time."),
        "other": ("Other Wikidata Relations", "Relations outside the standard wdt/p/ps/pq property forms."),
    }
    COMMON_PROPERTY_INFO: Dict[str, Dict[str, str]] = {
        "P31": {"label": "instance of", "datatype": "wikibase-item"},
        "P279": {"label": "subclass of", "datatype": "wikibase-item"},
        "P19": {"label": "place of birth", "datatype": "wikibase-item"},
        "P20": {"label": "place of death", "datatype": "wikibase-item"},
        "P27": {"label": "country of citizenship", "datatype": "wikibase-item"},
        "P26": {"label": "spouse", "datatype": "wikibase-item"},
        "P39": {"label": "position held", "datatype": "wikibase-item"},
        "P54": {"label": "member of sports team", "datatype": "wikibase-item"},
        "P69": {"label": "educated at", "datatype": "wikibase-item"},
        "P106": {"label": "occupation", "datatype": "wikibase-item"},
        "P131": {"label": "located in the administrative territorial entity", "datatype": "wikibase-item"},
        "P150": {"label": "contains administrative territorial entity", "datatype": "wikibase-item"},
        "P166": {"label": "award received", "datatype": "wikibase-item"},
        "P190": {"label": "twinned administrative body", "datatype": "wikibase-item"},
        "P580": {"label": "start time", "datatype": "time"},
        "P582": {"label": "end time", "datatype": "time"},
        "P585": {"label": "point in time", "datatype": "time"},
        "P1082": {"label": "population", "datatype": "quantity"},
    }

    def __init__(
        self,
        *,
        leaf_budget: int = 8,
        max_depth: int = 4,
        catalog_path: Optional[str] = None,
    ) -> None:
        self.leaf_budget = max(1, int(leaf_budget or 8))
        self.max_depth = max(1, int(max_depth or 4))
        self.catalog = self._load_catalog(catalog_path or os.getenv("WIKIDATA_PROPERTY_CATALOG"))

    @staticmethod
    def looks_wikidata_relation(rel: Any) -> bool:
        return bool(re.match(r"^(wdt|p|ps|pq):P\d+$", str(rel or "").strip()))

    def build_specs(
        self,
        *,
        items: Sequence[Dict[str, Any]],
        id_to_rel: Dict[str, str],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        item_by_id = {str(item.get("id") or "").strip(): item for item in items or [] if isinstance(item, dict)}
        tree: "OrderedDict[str, OrderedDict[str, OrderedDict[str, List[str]]]]" = OrderedDict()
        fallback_ids: List[str] = []
        property_ids: List[str] = []

        for rid, rel in id_to_rel.items():
            rid_s = str(rid or "").strip()
            rel_s = str(rel or "").strip()
            if not rid_s or not rel_s:
                continue
            parsed = self._parse_relation(rel_s)
            if parsed is None:
                fallback_ids.append(rid_s)
                form = "other"
                domain = "Other"
                role = rel_s
            else:
                form, pid = parsed
                property_ids.append(pid)
                item = item_by_id.get(rid_s) or {}
                info = self._property_info(pid, item=item)
                domain = self._semantic_domain(pid, info)
                role = self._role_label(pid, info)
            tree.setdefault(form, OrderedDict()).setdefault(domain, OrderedDict()).setdefault(role, []).append(rid_s)

        specs: List[Dict[str, Any]] = []
        for form, domain_map in tree.items():
            label, desc = self.FORM_LABELS.get(form, self.FORM_LABELS["other"])
            form_ids = [rid for role_map in domain_map.values() for ids in role_map.values() for rid in ids]
            domain_children = []
            for domain, role_map in domain_map.items():
                domain_ids = [rid for ids in role_map.values() for rid in ids]
                role_children = [
                    {
                        "label": role,
                        "description": f"Wikidata {form}:{self._rel_pid_sample(ids, id_to_rel)} property {role}",
                        "ids": list(ids),
                        "children": [],
                        "_force_page": len(ids) > self.leaf_budget,
                    }
                    for role, ids in role_map.items()
                ]
                if len(domain_ids) <= self.leaf_budget or self.max_depth <= 2:
                    domain_children.append(
                        {
                            "label": domain,
                            "description": f"{domain} Wikidata properties in {label}.",
                            "ids": list(domain_ids),
                            "children": [],
                            "_force_page": len(domain_ids) > self.leaf_budget,
                        }
                    )
                else:
                    domain_children.append(
                        {
                            "label": domain,
                            "description": f"{domain} Wikidata properties in {label}.",
                            "ids": list(domain_ids),
                            "children": role_children,
                        }
                    )
            specs.append({"label": label, "description": desc, "ids": form_ids, "children": domain_children})

        diagnostics = {
            "protocol": "wikidata_rule_property_catalog_v1",
            "backend": "rules",
            "input_relation_count": len(id_to_rel),
            "grouped_relation_count": len(id_to_rel),
            "wikidata_relation_count": len(property_ids),
            "fallback_relation_count": len(fallback_ids),
            "unique_property_count": len(set(property_ids)),
            "fallback_relation_ids": list(fallback_ids),
            "catalog_size": len(self.catalog),
            "leaf_budget": self.leaf_budget,
            "max_depth": self.max_depth,
        }
        return specs, diagnostics

    def _load_catalog(self, catalog_path: Optional[str]) -> Dict[str, Dict[str, Any]]:
        if not catalog_path:
            return {}
        path = Path(catalog_path)
        if not path.is_file():
            return {}
        out: Dict[str, Dict[str, Any]] = {}
        try:
            if path.suffix.lower() == ".jsonl":
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    pid = str(rec.get("id") or rec.get("pid") or "").strip()
                    if pid:
                        out[pid] = rec
            else:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for pid, rec in data.items():
                        if isinstance(rec, dict):
                            out[str(pid)] = rec
        except Exception:
            return {}
        return out

    def _parse_relation(self, rel: str) -> Optional[Tuple[str, str]]:
        m = re.match(r"^(wdt|p|ps|pq):(P\d+)$", rel)
        if not m:
            return None
        return m.group(1), m.group(2)

    def _property_info(self, pid: str, *, item: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        info = dict(self.COMMON_PROPERTY_INFO.get(pid) or {})
        info.update(self.catalog.get(pid) or {})
        item = item or {}
        for key in ("label", "description", "datatype"):
            if not info.get(key) and item.get(key):
                info[key] = item.get(key)
        info.setdefault("id", pid)
        info.setdefault("label", pid)
        info.setdefault("description", "")
        info.setdefault("datatype", "")
        return info

    def _semantic_domain(self, pid: str, info: Dict[str, Any]) -> str:
        label = str(info.get("label") or "").lower()
        desc = str(info.get("description") or "").lower()
        datatype = str(info.get("datatype") or "").lower()
        text = f"{label} {desc}"
        if pid in self.TYPE_PROPERTIES:
            return "Type / Class"
        if pid in self.TIME_PROPERTIES or "time" in datatype or "date" in label:
            return "Time"
        if "quantity" in datatype or any(tok in text for tok in self.MEASURE_TOKENS):
            return "Measurement"
        if "external-id" in datatype or any(tok in text for tok in self.IDENTIFIER_TOKENS):
            return "Identifier"
        if any(tok in text for tok in self.LOCATION_TOKENS):
            return "Location"
        if any(tok in text for tok in self.PEOPLE_TOKENS):
            return "People"
        if any(tok in text for tok in self.ORG_TOKENS):
            return "Organization"
        if any(tok in text for tok in self.CREATIVE_TOKENS):
            return "Creative Work"
        if any(tok in text for tok in self.EVENT_TOKENS):
            return "Event"
        return "General"

    def _role_label(self, pid: str, info: Dict[str, Any]) -> str:
        label = str(info.get("label") or "").strip()
        if label and label != pid:
            return self._title(label)
        if pid in self.TYPE_PROPERTIES:
            return "Instance / Subclass"
        if pid in self.TIME_PROPERTIES:
            return "Time Qualifier"
        return pid

    def _rel_pid_sample(self, ids: Iterable[str], id_to_rel: Dict[str, str]) -> str:
        for rid in ids:
            rel = str(id_to_rel.get(rid) or "")
            m = re.search(r"P\d+", rel)
            if m:
                return m.group(0)
        return "property"

    @staticmethod
    def _title(text: str) -> str:
        parts = re.split(r"[_\s]+", str(text or "").strip())
        return " ".join(p[:1].upper() + p[1:] for p in parts if p)


__all__ = ["WikidataRuleRelationGrouper"]
