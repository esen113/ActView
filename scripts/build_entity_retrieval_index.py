#!/usr/bin/env python3
"""Build the current frozen retrieve-tree index; older versions require rebuilding."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tot.agent.entity_retrieval import build_index_from_source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--kqapro-kb", help="Complete frozen KQA Pro kb.json")
    source.add_argument("--entity-jsonl", help="Complete KG public-entity export; id/name/aliases and optional description per line")
    parser.add_argument("--output", required=True, help="New index directory; existing artifacts are never replaced")
    args = parser.parse_args()
    manifest = build_index_from_source(
        args.kqapro_kb or args.entity_jsonl, args.output,
        kind="kqapro" if args.kqapro_kb else "public_entity_jsonl",
    )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
