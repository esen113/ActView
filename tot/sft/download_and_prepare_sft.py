#!/usr/bin/env python3
"""
Utility script to fetch planner SFT batches from Hugging Face, merge them into a
single JSONL, and optionally convert each record into the chat-style format
expected by `train_qlora_sft.py`.

Example:
    python -m tot.sft.download_and_prepare_sft \
        --repo-id org/dataset \
        --allow-pattern "CWQ/batches/*.jsonl" \
        --download-dir data/downloads/cwq_plan_batches \
        --merged-jsonl tot/sft/freebase_plan_sft_all.jsonl \
        --chat-jsonl tot/sft/freebase_plan_sft_compress/chat.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import logging
import shutil
import random
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from huggingface_hub import snapshot_download

from tot.protocol.tokens import TOKEN_CONTRACT_VERSION, token_contract
from tot.protocol.dataset_identity import DatasetIdentityGuard, with_schema_dataset_identity


def _parse_mix_selector(selector: str) -> tuple[str, float | int]:
    """
    Parse the right-hand side of `--mix-source pattern::SELECTOR`.

    Supported SELECTOR forms (backward compatible):
      - float ratio in (0,1]         e.g. "0.5", "1.0"
      - "all"/"full"                 -> ratio=1.0
      - "n=<int>" / "count=<int>"    -> keep exactly N unique qids
      - "match=<idx>"                -> keep exactly the same number of qids as mix source <idx>
                                       (resolved later; value returned is the referenced idx)
    """
    raw = str(selector or "").strip()
    if not raw:
        raise ValueError("mix selector is empty")
    s = raw.strip()
    s_low = s.lower()

    if s_low in {"all", "full"}:
        return ("ratio", 1.0)

    for key in ("n=", "count=", "qids="):
        if s_low.startswith(key):
            num = s.split("=", 1)[1].strip()
            n = int(num)
            if n <= 0:
                raise ValueError(f"{key[:-1]} must be > 0, got {n}")
            return ("count", n)

    if s_low.startswith("match="):
        ref = s.split("=", 1)[1].strip()
        ref_idx = int(ref)
        if ref_idx < 0:
            raise ValueError(f"match index must be >= 0, got {ref_idx}")
        return ("match", ref_idx)

    # Default: treat as ratio (legacy behaviour)
    ratio = float(s)
    if ratio <= 0 or ratio > 1:
        raise ValueError(f"ratio must be in (0,1], got {ratio}")
    return ("ratio", ratio)


def download_batches(
    repo_id: str,
    *,
    download_dir: Path,
    repo_type: str = "dataset",
    allow_pattern: str | None = None,
) -> Path:
    """
    Download all files matching `allow_pattern` from Hugging Face and return the
    local directory path.
    """
    download_dir = download_dir.resolve()
    download_dir.mkdir(parents=True, exist_ok=True)
    logging.info(
        "Downloading from HF repo=%s repo_type=%s allow_pattern=%s -> %s",
        repo_id,
        repo_type,
        allow_pattern,
        download_dir,
    )
    snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        local_dir=str(download_dir),
        local_dir_use_symlinks=False,
        allow_patterns=allow_pattern,
    )
    return download_dir


def iter_jsonl_files(root: Path, pattern: str = "*.jsonl") -> List[Path]:
    """
    Return all JSONL files under `root`, sorted for deterministic merging.
    """
    files = sorted(root.rglob(pattern))
    logging.info("Found %d jsonl files under %s", len(files), root)
    return files


def merge_and_convert(
    files: Iterable[Path],
    *,
    merged_path: Path,
    chat_path: Path | None,
    system_text: str,
    write_merged: bool = True,
    skip_thoughts: bool = False,
) -> None:
    """
    Stream all JSONL lines from `files` into `merged_path`, while converting each
    record into the chat format and writing it to `chat_path` when provided.
    """
    files = tuple(files)
    identities = DatasetIdentityGuard()
    # Check before opening destinations: an incompatible input must not leave
    # a seemingly valid prefix or overwrite an existing converted dataset.
    for jsonl_file in files:
        with jsonl_file.open("r", encoding="utf-8") as fp:
            for line_number, line in enumerate(fp, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # Preserve the existing malformed-row handling.
                identities.observe(record, source=f"{jsonl_file}:{line_number}")
    merged_fp = None
    if write_merged:
        merged_path = merged_path.resolve()
        merged_path.parent.mkdir(parents=True, exist_ok=True)
        merged_fp = merged_path.open("w", encoding="utf-8")
    if chat_path is not None:
        chat_path = chat_path.resolve()
        chat_path.parent.mkdir(parents=True, exist_ok=True)

    total_lines = 0
    converted = 0
    skipped = 0

    chat_fp = chat_path.open("w", encoding="utf-8") if chat_path else None
    try:
        for jsonl_file in files:
            logging.info("Processing %s", jsonl_file)
            with jsonl_file.open("r", encoding="utf-8") as fp:
                for line in fp:
                    if not line.strip():
                        continue
                    if merged_fp:
                        merged_fp.write(line)
                    total_lines += 1
                    if not chat_fp:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        skipped += 1
                        continue
                    if skip_thoughts and (
                        record.get("step_kind") == "thought"
                        or record.get("phase") == "thought"
                    ):
                        skipped += 1
                        continue
                    user_text = record.get("state")
                    assistant_text = record.get("action")
                    if not user_text or not assistant_text:
                        skipped += 1
                        continue
                    atxt = str(assistant_text).strip()
                    convo = with_schema_dataset_identity(record, {
                        "conversations": [
                            {"from": "system", "value": system_text},
                            {"from": "user", "value": str(user_text)},
                            {"from": "assistant", "value": atxt},
                        ]
                    })
                    chat_fp.write(json.dumps(convo, ensure_ascii=False) + "\n")
                    converted += 1
    finally:
        if merged_fp:
            merged_fp.close()
        if chat_fp:
            chat_fp.close()

    if merged_fp:
        logging.info("Merged %d lines -> %s", total_lines, merged_path)
    if chat_path:
        logging.info(
            "Converted %d lines (skipped %d) -> %s", converted, skipped, chat_path
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_chat_episodes(
    files: Iterable[Path],
    *,
    chat_path: Path,
    tokenizer: Any,
    max_seq_len: int,
    system_text: str = "",
    skip_thoughts: bool = False,
    enable_thinking: Optional[bool] = None,
    manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Convert action rows with real-tokenizer, whole-QID admission.

    The first pass computes every eligible row length and makes one admission
    decision per QID.  The second pass writes only complete accepted QIDs.  A
    malformed or oversized row therefore cannot leave a trainable prefix or
    suffix of the same trajectory.
    """

    source_files = tuple(Path(path).resolve() for path in files)
    if not source_files:
        raise ValueError("sft_source_files_empty")
    maximum = int(max_seq_len)
    if maximum <= 0:
        raise ValueError("max_seq_len_must_be_positive")

    episode_lengths: "OrderedDict[str, List[int]]" = OrderedDict()
    episode_invalid: Dict[str, str] = {}
    identities = DatasetIdentityGuard()
    source_rows = 0
    eligible_rows = 0
    skipped_rows = 0

    def iter_records() -> Iterable[Tuple[Path, int, Dict[str, Any]]]:
        for source_path in source_files:
            with source_path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        value = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"invalid_jsonl:{source_path}:{line_number}:{exc.msg}"
                        ) from exc
                    if not isinstance(value, dict):
                        raise ValueError(
                            f"jsonl_row_not_mapping:{source_path}:{line_number}"
                        )
                    yield source_path, line_number, value

    for source_path, line_number, record in iter_records():
        source_rows += 1
        if skip_thoughts and token_contract.is_thought_record(record):
            skipped_rows += 1
            continue
        identities.observe(record, source=f"{source_path}:{line_number}")
        qid = _extract_qid(record)
        if not qid:
            raise ValueError(f"eligible_row_missing_qid:{source_path}:{line_number}")
        try:
            conversations = token_contract.training_conversations_from_record(
                record,
                system_text=system_text,
            )
        except ValueError as exc:
            episode_invalid.setdefault(qid, str(exc))
            episode_lengths.setdefault(qid, [])
            continue
        length = token_contract.training_example_length(
            tokenizer,
            conversations,
            enable_thinking=enable_thinking,
        )
        episode_lengths.setdefault(qid, []).append(int(length))
        eligible_rows += 1

    accepted_qids: Set[str] = set()
    rejections: List[Dict[str, Any]] = []
    accepted_lengths: List[int] = []
    for qid, lengths in episode_lengths.items():
        invalid_reason = episode_invalid.get(qid)
        if invalid_reason:
            rejections.append(
                {
                    "qid": qid,
                    "reason": invalid_reason,
                    "rows": len(lengths),
                    "max_tokens": max(lengths) if lengths else 0,
                }
            )
            continue
        admission = token_contract.admit_episode(
            lengths,
            max_seq_len=maximum,
        )
        if not admission.accepted:
            rejections.append(
                {
                    "qid": qid,
                    "reason": admission.reason,
                    "rows": len(lengths),
                    "max_tokens": admission.max_row_tokens,
                }
            )
            continue
        accepted_qids.add(qid)
        accepted_lengths.extend(lengths)

    chat_path = Path(chat_path).resolve()
    chat_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = chat_path.with_suffix(chat_path.suffix + ".tmp")
    written_rows = 0
    written_by_qid: Counter[str] = Counter()
    accepted_identities = DatasetIdentityGuard()
    with temporary.open("w", encoding="utf-8") as output:
        for _source_path, _line_number, record in iter_records():
            if skip_thoughts and token_contract.is_thought_record(record):
                continue
            qid = _extract_qid(record)
            if not qid or qid not in accepted_qids:
                continue
            chat = with_schema_dataset_identity(record, {
                "conversations": token_contract.training_conversations_from_record(
                    record,
                    system_text=system_text,
                )
            })
            chat["qid"] = qid
            accepted_identities.observe(chat, source=f"{_source_path}:{_line_number}")
            output.write(json.dumps(chat, ensure_ascii=False) + "\n")
            written_rows += 1
            written_by_qid[qid] += 1

    expected_by_qid = {
        qid: len(episode_lengths[qid]) for qid in accepted_qids
    }
    if dict(written_by_qid) != expected_by_qid:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            "episode_atomic_write_mismatch:"
            f"expected={expected_by_qid}:actual={dict(written_by_qid)}"
        )
    temporary.replace(chat_path)

    tokenizer_identity = token_contract.tokenizer_identity(tokenizer)
    reason_counts = Counter(str(item["reason"]) for item in rejections)
    report: Dict[str, Any] = {
        "schema_version": "actview_chat_episode_package_v1",
        "token_contract_version": TOKEN_CONTRACT_VERSION,
        "dataset_identity": accepted_identities.summary(),
        "input_dataset_identity": identities.summary(),
        "tokenizer": tokenizer_identity,
        "tokenizer_digest": token_contract.tokenizer_digest(tokenizer),
        "enable_thinking": enable_thinking,
        "max_seq_len": maximum,
        "skip_thoughts": bool(skip_thoughts),
        "system_text_sha256": hashlib.sha256(
            str(system_text or "").encode("utf-8")
        ).hexdigest(),
        "sources": [
            {
                "path": str(path),
                "sha256": _sha256_file(path),
                "size": path.stat().st_size,
            }
            for path in source_files
        ],
        "source_rows": source_rows,
        "eligible_rows": eligible_rows,
        "skipped_rows": skipped_rows,
        "input_episodes": len(episode_lengths),
        "accepted_episodes": len(accepted_qids),
        "accepted_rows": written_rows,
        "rejected_episodes": len(rejections),
        "rejection_reasons": dict(sorted(reason_counts.items())),
        "rejections": rejections,
        "accepted_max_row_tokens": max(accepted_lengths) if accepted_lengths else 0,
        "output": {
            "path": str(chat_path),
            "sha256": _sha256_file(chat_path),
            "size": chat_path.stat().st_size,
        },
    }
    target_manifest = (
        Path(manifest_path).resolve()
        if manifest_path is not None
        else chat_path.with_suffix(chat_path.suffix + ".manifest.json")
    )
    target_manifest.parent.mkdir(parents=True, exist_ok=True)
    target_manifest.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logging.info(
        "Token-contract package accepted %d/%d episodes and %d rows -> %s",
        len(accepted_qids),
        len(episode_lengths),
        written_rows,
        chat_path,
    )
    return report


def _collect_by_qid(files: Iterable[Path]) -> tuple[list[str], dict[str, list[str]]]:
    order: list[str] = []
    buckets: dict[str, list[str]] = {}
    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                qid = str(obj.get("qid") or obj.get("id") or obj.get("question_id") or "")
                if not qid:
                    continue
                if qid not in buckets:
                    buckets[qid] = []
                    order.append(qid)
                buckets[qid].append(line)
    return order, buckets


def _extract_qid(obj: dict) -> Optional[str]:
    qid = obj.get("qid") or obj.get("id") or obj.get("question_id")
    if not qid:
        return None
    s = str(qid).strip()
    return s or None


def _collect_unique_qids(files: Iterable[Path]) -> list[str]:
    """
    Collect unique QIDs in first-occurrence order.

    This is intentionally streaming and memory-light compared to `_collect_by_qid`,
    which stores all lines (can OOM on very large JSONL).
    """
    order: list[str] = []
    seen: Set[str] = set()
    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                qid = _extract_qid(obj)
                if not qid or qid in seen:
                    continue
                seen.add(qid)
                order.append(qid)
    return order


def _write_filtered_lines(files: Iterable[Path], *, keep_qids: Set[str], out_fp) -> int:
    """
    Stream lines from `files` and write those whose qid is in `keep_qids`.
    Returns number of lines written.
    """
    written = 0
    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                qid = _extract_qid(obj)
                if not qid or qid not in keep_qids:
                    continue
                out_fp.write(line if line.endswith("\n") else (line + "\n"))
                written += 1
    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download HF Plan-SFT batches, merge them, and convert to chat format."
    )
    parser.add_argument("--repo-id", required=True, help="HF dataset repo id.")
    parser.add_argument(
        "--repo-type",
        default="dataset",
        choices=("dataset", "model", "space"),
        help="HF repo type.",
    )
    parser.add_argument(
        "--allow-pattern",
        default="CWQ_test/cwq_train_plan.shard00.jsonl",
        help="Glob passed to snapshot_download.allow_patterns.",
    )
    parser.add_argument(
        "--mix-source",
        action="append",
        default=[],
        help=(
            "Optional multi-source mode: each entry 'pattern::SELECTOR'. Downloads that pattern, samples qids, "
            "and appends to final merged/chat. SELECTOR supports: ratio float in (0,1], 'all', 'n=<int>', or "
            "'match=<idx>' (0-based, match the kept-qid count of an earlier source). Example: "
            "WebQSP_train/webqsp_train_plan.all.jsonl::all "
            "CWQ_test_all_diff_fix_graphfunction/cwq_train_plan.all.jsonl::match=0"
        ),
    )
    parser.add_argument(
        "--mix-seed",
        type=int,
        default=42,
        help="Random seed for qid sampling in --mix-source mode.",
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=Path("data/downloads/cwq_plan_batches"),
        help="Local directory for HF snapshot.",
    )
    parser.add_argument(
        "--merged-jsonl",
        type=Path,
        default=Path("tot/sft/freebase_plan_sft_compress/raw.jsonl"),
        help="Path to write the merged raw JSONL.",
    )
    parser.add_argument(
        "--chat-jsonl",
        type=Path,
        default=Path("tot/sft/freebase_plan_sft_compress/chat.jsonl"),
        help="Path to write chat-format SFT data.",
    )
    parser.add_argument(
        "--system-text",
        default="",
        help="System prompt to place in each conversation.",
    )
    parser.add_argument(
        "--tokenizer",
        default="",
        help=(
            "Tokenizer/model path for v12 whole-QID token admission. When set, "
            "--max-seq-len is required and chat output is packaged atomically."
        ),
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=0,
        help="Maximum training sequence length for v12 whole-QID admission.",
    )
    parser.add_argument(
        "--thinking-mode",
        choices=("inherit", "on", "off"),
        default="inherit",
        help="Chat-template thinking flag recorded in the token manifest.",
    )
    parser.add_argument(
        "--token-manifest",
        type=Path,
        help="Optional output path for the v12 token-admission manifest.",
    )
    parser.add_argument(
        "--skip-thoughts",
        action="store_true",
        help="Skip records whose action starts with 'Thought:' when converting to chat.",
    )
    parser.add_argument(
        "--skip-merge",
        dest="skip_merge",
        action="store_true",
        help="Assume downloaded file(s) are already merged; copy the single file to --merged-jsonl "
        "and only run chat conversion. Use --force-merge to rebuild merged output.",
    )
    parser.add_argument(
        "--force-merge",
        dest="skip_merge",
        action="store_false",
        help="Force rewriting the merged JSONL even if files already merged.",
    )
    parser.set_defaults(skip_merge=True)
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Python logging level (e.g. INFO, DEBUG).",
    )
    return parser.parse_args()


def _convert_chat_output(
    files: Iterable[Path],
    *,
    args: argparse.Namespace,
) -> Optional[Dict[str, Any]]:
    if not args.chat_jsonl:
        return None
    tokenizer_path = str(getattr(args, "tokenizer", "") or "").strip()
    maximum = int(getattr(args, "max_seq_len", 0) or 0)
    if bool(tokenizer_path) != bool(maximum > 0):
        raise ValueError(
            "--tokenizer and a positive --max-seq-len must be supplied together"
        )
    if not tokenizer_path:
        merge_and_convert(
            files,
            merged_path=args.merged_jsonl,
            chat_path=args.chat_jsonl,
            system_text=args.system_text,
            skip_thoughts=args.skip_thoughts,
            write_merged=False,
        )
        return None

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        use_fast=False,
        trust_remote_code=True,
    )
    thinking_mode = str(getattr(args, "thinking_mode", "inherit") or "inherit")
    enable_thinking = token_contract.enable_thinking_for_mode(thinking_mode)
    return package_chat_episodes(
        files,
        chat_path=args.chat_jsonl,
        tokenizer=tokenizer,
        max_seq_len=maximum,
        system_text=args.system_text,
        skip_thoughts=args.skip_thoughts,
        enable_thinking=enable_thinking,
        manifest_path=getattr(args, "token_manifest", None),
    )


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )

    # -------- Mix mode: multiple sources with per-ratio sampling -----------
    if args.mix_source:
        rng = random.Random(args.mix_seed)
        final_raw = args.merged_jsonl.resolve()
        final_chat = args.chat_jsonl.resolve() if args.chat_jsonl else None
        final_raw.parent.mkdir(parents=True, exist_ok=True)
        if final_chat:
            final_chat.parent.mkdir(parents=True, exist_ok=True)

        mix_kept_qids: list[int] = []
        with final_raw.open("w", encoding="utf-8") as fout:
            for idx, spec in enumerate(args.mix_source):
                if "::" not in spec:
                    raise ValueError(f"--mix-source entry must be 'pattern::SELECTOR', got: {spec}")
                pattern, selector_raw = spec.split("::", 1)
                selector_kind, selector_val = _parse_mix_selector(selector_raw)
                sub_dir = args.download_dir / f"mix_{idx}"
                logging.info(
                    "Mix[%d] downloading pattern=%s selector=%s -> %s",
                    idx,
                    pattern,
                    selector_raw,
                    sub_dir,
                )
                dl_dir = download_batches(
                    args.repo_id,
                    download_dir=sub_dir,
                    repo_type=args.repo_type,
                    allow_pattern=pattern,
                )
                files = iter_jsonl_files(dl_dir)
                if not files:
                    raise FileNotFoundError(
                        f"No JSONL files found under {dl_dir}. Check pattern={pattern}"
                    )
                # Collect qids only (streaming) to avoid OOM on large JSONL.
                order = _collect_unique_qids(files)
                total_qids = len(order)

                if selector_kind == "ratio":
                    keep_n = max(1, math.ceil(total_qids * float(selector_val)))
                elif selector_kind == "count":
                    keep_n = int(selector_val)
                elif selector_kind == "match":
                    ref_idx = int(selector_val)
                    if ref_idx >= idx:
                        raise ValueError(
                            f"mix-source[{idx}] match={ref_idx} must reference an earlier source (<{idx})"
                        )
                    keep_n = int(mix_kept_qids[ref_idx])
                else:
                    raise RuntimeError(f"Unknown selector kind: {selector_kind}")

                keep_n = max(1, min(int(keep_n), total_qids))
                keep_set = set(order if keep_n >= total_qids else rng.sample(order, keep_n))
                written = _write_filtered_lines(files, keep_qids=keep_set, out_fp=fout)
                mix_kept_qids.append(len(keep_set))
                logging.info(
                    "Mix[%d] kept %d/%d qids (%.1f%%), wrote %d lines",
                    idx,
                    len(keep_set),
                    total_qids,
                    100.0 * len(keep_set) / max(1, total_qids),
                    written,
                )

        if final_chat:
            _convert_chat_output([final_raw], args=args)
        logging.info("Mix mode done. raw=%s chat=%s", final_raw, final_chat)
        return

    # -------- Single-source legacy path ------------------------------------
    download_dir = download_batches(
        args.repo_id,
        download_dir=args.download_dir,
        repo_type=args.repo_type,
        allow_pattern=args.allow_pattern,
    )
    files = iter_jsonl_files(download_dir)
    if not files:
        raise FileNotFoundError(
            f"No JSONL files found under {download_dir}. Check --allow-pattern."
        )
    if args.skip_merge:
        if len(files) != 1:
            raise ValueError(
                f"--skip-merge expected a single file, found {len(files)} under {download_dir}"
            )
        src = files[0]
        merged_path = args.merged_jsonl.resolve()
        merged_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, merged_path)
        logging.info("Copied merged dataset %s -> %s", src, merged_path)
        if args.chat_jsonl:
            _convert_chat_output([src], args=args)
    else:
        merge_and_convert(
            files,
            merged_path=args.merged_jsonl,
            chat_path=None,
            system_text=args.system_text,
            skip_thoughts=args.skip_thoughts,
        )
        if args.chat_jsonl:
            _convert_chat_output([args.merged_jsonl], args=args)
    logging.info("All done.")


if __name__ == "__main__":
    main()
