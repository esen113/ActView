from __future__ import annotations

import json
import os
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


class KQAProRuleRelationGrouper:
    """Stable schema tree for KQA Pro relation/attribute/qualifier keys."""

    def __init__(
        self,
        *,
        leaf_budget: int = 8,
        max_depth: int = 4,
        catalog_path: Optional[str] = None,
    ) -> None:
        self.leaf_budget = max(1, int(leaf_budget or 8))
        self.max_depth = max(1, int(max_depth or 4))
        self.catalog_path = self._resolve_catalog_path(catalog_path)
        self.catalog = self._load_catalog(self.catalog_path)

    @staticmethod
    def looks_kqapro_relation(value: Any) -> bool:
        return bool(re.match(r"^(rel|attr|qual|pred):.+", str(value or "").strip()))

    def build_specs(
        self,
        *,
        items: Sequence[Dict[str, Any]],
        id_to_rel: Dict[str, str],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        if not self.catalog:
            raise FileNotFoundError(
                "KQA Pro requires its frozen semantic relation taxonomy; "
                "run scripts/build_kqapro_relation_taxonomy.py or set "
                "KQAPRO_RELATION_TAXONOMY to a validated taxonomy.json"
            )
        return self._build_catalog_specs(id_to_rel=id_to_rel)

    @staticmethod
    def _default_catalog_path() -> Path:
        return (
            Path(__file__).resolve().parents[1]
            / "ontology"
            / "catalogs"
            / "kqapro_qwen3_8b_leaf8_v1"
            / "taxonomy.json"
        )

    def _resolve_catalog_path(self, catalog_path: Optional[str]) -> Optional[Path]:
        raw = catalog_path
        if raw is None:
            raw = os.getenv("KQAPRO_RELATION_TAXONOMY")
        if raw is not None and str(raw).strip().lower() in {"", "0", "off", "none", "false"}:
            return None
        explicit = raw is not None
        path = Path(str(raw)).expanduser() if explicit else self._default_catalog_path()
        if path.is_dir():
            path = path / "taxonomy.json"
        if not path.is_file():
            if explicit:
                raise FileNotFoundError(f"KQA Pro relation taxonomy not found: {path}")
            return None
        return path

    @staticmethod
    def _load_catalog(path: Optional[Path]) -> Dict[str, Any]:
        if path is None:
            return {}
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or not isinstance(value.get("roots"), list):
            raise ValueError(f"invalid KQA Pro relation taxonomy: {path}")
        return value

    def _build_catalog_specs(
        self,
        *,
        id_to_rel: Dict[str, str],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        catalog_leaf_budget = int(self.catalog.get("leaf_budget") or 0)
        if catalog_leaf_budget <= 0:
            raise ValueError("KQA Pro relation taxonomy has an invalid leaf_budget")
        if catalog_leaf_budget > self.leaf_budget:
            raise ValueError(
                "KQA Pro relation taxonomy leaf budget exceeds the runtime leaf budget: "
                f"{catalog_leaf_budget} > {self.leaf_budget}"
            )

        relation_to_ids: "OrderedDict[str, List[str]]" = OrderedDict()
        for rid, relation in id_to_rel.items():
            rid_s = str(rid or "").strip()
            relation_s = str(relation or "").strip()
            if rid_s and relation_s:
                relation_to_ids.setdefault(relation_s, []).append(rid_s)

        catalog_relations = {
            str(relation)
            for root in self.catalog.get("roots") or []
            if isinstance(root, dict)
            for relation in root.get("relations") or []
        }
        unknown = sorted(set(relation_to_ids) - catalog_relations)
        strict = str(os.getenv("KQAPRO_RELATION_TAXONOMY_STRICT", "1") or "1").strip().lower() not in {
            "0",
            "false",
            "off",
            "no",
        }
        if unknown and strict:
            raise ValueError(
                f"KQA Pro relation taxonomy is missing {len(unknown)} relations: {unknown[:8]}"
            )

        specs: List[Dict[str, Any]] = []
        for root in self.catalog.get("roots") or []:
            if not isinstance(root, dict):
                continue
            projected = self._project_catalog_node(root, relation_to_ids)
            if projected:
                specs.append(projected)

        grouped_relations = {
            str(relation)
            for root in self.catalog.get("roots") or []
            if isinstance(root, dict)
            for relation in root.get("relations") or []
            if str(relation) in relation_to_ids
        }
        diagnostics = {
            "protocol": "kqapro_frozen_semantic_taxonomy_v1",
            "backend": "rules",
            "input_relation_count": len(id_to_rel),
            "grouped_relation_count": sum(len(relation_to_ids[relation]) for relation in grouped_relations),
            "unique_grouped_relation_count": len(grouped_relations),
            "fallback_relation_count": len(unknown),
            "fallback_relations": unknown,
            "catalog_path": str(self.catalog_path or ""),
            "catalog_version": self.catalog.get("catalog_version"),
            "catalog_inventory_count": int(self.catalog.get("inventory_count") or 0),
            "catalog_leaf_budget": catalog_leaf_budget,
            "leaf_budget": self.leaf_budget,
            "max_depth": self.max_depth,
        }
        return specs, diagnostics

    def _project_catalog_node(
        self,
        node: Dict[str, Any],
        relation_to_ids: "OrderedDict[str, List[str]]",
    ) -> Optional[Dict[str, Any]]:
        relations = [
            str(relation)
            for relation in node.get("relations") or []
            if str(relation) in relation_to_ids
        ]
        if not relations:
            return None
        ids = [rid for relation in relations for rid in relation_to_ids[relation]]
        children = []
        for child in node.get("children") or []:
            if not isinstance(child, dict):
                continue
            projected = self._project_catalog_node(child, relation_to_ids)
            if projected:
                children.append(projected)
        if not children and len(ids) > self.leaf_budget:
            raise ValueError(
                f"projected KQA Pro taxonomy leaf {node.get('id')} exceeds leaf budget: "
                f"{len(ids)} > {self.leaf_budget}"
            )
        return {
            "label": str(node.get("label") or "").strip(),
            "description": str(node.get("description") or "").strip(),
            "ids": ids,
            "children": children,
            "catalog_category_id": str(node.get("id") or "").strip(),
        }

__all__ = ["KQAProRuleRelationGrouper"]
