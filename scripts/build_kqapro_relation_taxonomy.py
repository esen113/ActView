#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tot.ontology.kqapro_relation_taxonomy import (
    CachedJSONCaller,
    DEFAULT_ATOMIC_FALLBACK_FACTOR,
    KQAProTaxonomyBuilder,
    extract_kqapro_relation_inventory,
    validate_taxonomy,
    write_catalog_artifacts,
    write_inventory,
)


class LocalHFModel:
    def __init__(
        self,
        model_path: str,
        *,
        dtype: str,
        device_map: str,
        load_in_4bit: bool,
    ) -> None:
        os.environ.setdefault("TOT_ENABLE_THINKING", "0")
        os.environ.setdefault("TOT_DO_SAMPLE", "0")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from tot.llm_factory import get_llm

        self.wrapper = get_llm(
            "hf_chat",
            model_path=model_path,
            dtype=dtype,
            device_map=device_map,
            max_new_tokens=4096,
            load_in_4bit=load_in_4bit,
        )

    def invoke(self, prompt: str, *, expect_json: bool = False, **kwargs: Any) -> str:
        return self.wrapper.invoke(prompt, expect_json=expect_json, **kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a frozen, semantic KQA Pro relation taxonomy with a local chat model."
    )
    parser.add_argument("--kb", default="tot/data/KQAPro/kb.json")
    parser.add_argument(
        "--output-dir",
        default="tot/ontology/catalogs/kqapro_qwen3_8b_leaf8_v1",
    )
    parser.add_argument("--model-path", default="/models/Qwen3-8B")
    parser.add_argument("--model-name", default="Qwen3-8B")
    parser.add_argument("--leaf-budget", type=int, default=8)
    parser.add_argument("--max-children", type=int, default=12)
    parser.add_argument("--assignment-batch-size", type=int, default=64)
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--split-attempts", type=int, default=3)
    parser.add_argument(
        "--hierarchy-attempts",
        type=int,
        default=5,
        help="Maximum parent-level retries after a child subtree cannot be refined.",
    )
    parser.add_argument(
        "--atomic-fallback-max-relations",
        type=int,
        default=0,
        help=(
            "After all semantic split attempts fail, permit concrete one-relation leaves only "
            "for nodes at or below this size. 0 means 3 * leaf-budget."
        ),
    )
    parser.add_argument("--json-attempts", type=int, default=3)
    parser.add_argument("--expected-count", type=int, default=None)
    parser.add_argument("--only-role", choices=["rel", "attr", "qual", "pred"], default=None)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Deterministic evenly-spaced subset size for model smoke tests; 0 keeps the full inventory.",
    )
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    descriptors = extract_kqapro_relation_inventory(args.kb)
    subset_requested = bool(args.only_role) or int(args.limit or 0) > 0
    if args.only_role:
        descriptors = [item for item in descriptors if item.role == args.only_role]
    if int(args.limit or 0) > 0 and len(descriptors) > int(args.limit):
        limit = int(args.limit)
        selected_indices = [min(len(descriptors) - 1, (index * len(descriptors)) // limit) for index in range(limit)]
        descriptors = [descriptors[index] for index in dict.fromkeys(selected_indices)]
    expected_count = (
        int(args.expected_count)
        if args.expected_count is not None
        else (len(descriptors) if subset_requested else 1269)
    )
    role_counts: dict[str, int] = {}
    for descriptor in descriptors:
        role_counts[descriptor.role] = role_counts.get(descriptor.role, 0) + 1
    inventory_summary = {
        "inventory_count": len(descriptors),
        "role_counts": dict(sorted(role_counts.items())),
        "expected_count": expected_count,
    }
    print(json.dumps(inventory_summary, ensure_ascii=False, sort_keys=True), flush=True)
    if len(descriptors) != expected_count:
        raise SystemExit(
            f"inventory count mismatch: expected {expected_count}, found {len(descriptors)}"
        )
    write_inventory(output_dir / "inventory.jsonl", descriptors)
    if args.inventory_only:
        return 0

    if args.validate_only:
        catalog = json.loads((output_dir / "taxonomy.json").read_text(encoding="utf-8"))
        audit = validate_taxonomy(
            catalog,
            (descriptor.key for descriptor in descriptors),
            expected_count=expected_count,
        )
        (output_dir / "audit.json").write_text(
            json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(audit, ensure_ascii=False, sort_keys=True), flush=True)
        return 0

    model = LocalHFModel(
        args.model_path,
        dtype=args.dtype,
        device_map=args.device_map,
        load_in_4bit=args.load_in_4bit,
    )
    caller = CachedJSONCaller(
        model,
        output_dir / "llm_calls.jsonl",
        max_attempts=args.json_attempts,
    )
    builder = KQAProTaxonomyBuilder(
        descriptors,
        caller,
        output_dir,
        leaf_budget=args.leaf_budget,
        max_children=args.max_children,
        assignment_batch_size=args.assignment_batch_size,
        max_depth=args.max_depth,
        split_attempts=args.split_attempts,
        hierarchy_attempts=args.hierarchy_attempts,
        atomic_fallback_max_relations=(
            args.atomic_fallback_max_relations
            or (args.leaf_budget * DEFAULT_ATOMIC_FALLBACK_FACTOR)
        ),
    )
    catalog = builder.build(model_name=args.model_name, source_path=args.kb)
    audit = validate_taxonomy(
        catalog,
        (descriptor.key for descriptor in descriptors),
        expected_count=expected_count,
    )
    write_catalog_artifacts(output_dir, catalog, descriptors, audit)
    print(json.dumps(audit, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
