"""Freeze per-root question queries before retrieve_tree SFT or validation.

Inputs are JSON/JSONL rows with qid, question, plan (original linear PlanIR),
and optional labels {entity_id: public_name}. Use the existing validator's
--export-alignment-inputs to compile these through the normal plan pipeline.
Export prompts for an offline annotator, import its responses, or invoke the
existing model factory once per question. No KG search selects annotations.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from tot.sft.retrieval_query_alignment import (
    alignment_prompt, freeze_alignment, load_alignment_manifest, write_alignment_manifest,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--export-prompts", action="store_true")
    source.add_argument("--responses", type=Path, help="JSON/JSONL rows: {qid, response: {roots: [...]}}")
    source.add_argument("--llm-backend", choices=("openai", "hf_chat", "hf_local", "sglang"))
    parser.add_argument("--llm-config", type=Path, help="Existing get_llm constructor kwargs as JSON")
    parser.add_argument("--model", help="Annotator identity recorded with imported responses")
    parser.add_argument("--checkpoint-dir", type=Path,
                        help="Persist validated per-question records for interrupted annotation jobs.")
    parser.add_argument("--max-attempts", type=int, default=1,
                        help="Model annotation attempts after response validation errors.")
    parser.add_argument("--rejections-output", type=Path,
                        help="Record invalid whole questions and continue instead of aborting the batch.")
    args = parser.parse_args(argv)
    if args.max_attempts < 1:
        parser.error("--max-attempts must be positive")
    if args.output.exists() or (args.rejections_output and args.rejections_output.exists()):
        parser.error("Frozen output already exists; choose a new output path.")
    inputs = load_alignment_manifest(args.inputs)
    responses = load_alignment_manifest(args.responses) if args.responses else {}
    if args.responses and (not args.model or set(responses) != set(inputs)):
        parser.error("--responses requires --model and exactly the input QIDs")
    llm = None
    if args.llm_backend:
        if not args.llm_config:
            parser.error("--llm-backend requires --llm-config")
        from tot.llm_factory import get_llm
        config = json.loads(args.llm_config.read_text(encoding="utf-8"))
        llm = get_llm(args.llm_backend, **config)
        model = args.model or str(config.get("model") or config.get("model_path") or args.llm_backend)
    else:
        model = args.model
    counts = Counter()
    rejections = []
    def records():
        for qid, item in inputs.items():
            question, plan = item["question"], item["plan"]
            label_for = (item.get("labels") or {}).get
            prompt = alignment_prompt(question, plan, label_for)
            if args.export_prompts:
                record = {"qid": qid, "prompt": prompt}
            else:
                provenance = {"kind": "imported_llm_response" if llm is None else "model_factory",
                              "model": model, "input_scope": "question_and_gt_roots",
                              "retrieval_feedback_used": False}
                if args.llm_config:
                    provenance["llm_config_sha256"] = hashlib.sha256(args.llm_config.read_bytes()).hexdigest()
                if llm is not None:
                    provenance["generation"] = {
                        "enable_thinking": getattr(llm, "enable_thinking", None),
                        "max_new_tokens": getattr(llm, "max_new_tokens", 1800),
                        "do_sample": False,
                    }
                checkpoint = (args.checkpoint_dir / (hashlib.sha256(qid.encode()).hexdigest() + ".jsonl")
                              if args.checkpoint_dir else None)
                record = None
                if checkpoint and checkpoint.exists():
                    saved = load_alignment_manifest(checkpoint)
                    if set(saved) != {qid}:
                        raise ValueError("retrieval_query_alignment:checkpoint_qid_mismatch")
                    record = saved[qid]
                    if (any(record["provenance"].get(key) != value for key, value in provenance.items())
                            or freeze_alignment(qid, question, plan, record["raw_response"],
                                label_for=label_for, provenance=record["provenance"]) != record):
                        raise ValueError("retrieval_query_alignment:checkpoint_source_mismatch:" + qid)
                else:
                    model_prompt = prompt
                    for attempt in range(args.max_attempts if llm is not None else 1):
                        if llm is None:
                            reply = responses[qid]["response"]
                        elif args.llm_backend == "openai":
                            reply = llm.invoke(model_prompt, temperature=0.0)
                        else:
                            reply = llm.invoke(model_prompt, do_sample=False, temperature=0.0,
                                               max_new_tokens=provenance["generation"]["max_new_tokens"])
                        try:
                            record = freeze_alignment(qid, question, plan, reply, label_for=label_for,
                                provenance={**provenance, "validation_retry_count": attempt,
                                    "annotation_prompt_sha256": hashlib.sha256(model_prompt.encode()).hexdigest()})
                            break
                        except ValueError as exc:
                            if attempt + 1 == (args.max_attempts if llm is not None else 1):
                                if args.rejections_output is None:
                                    raise
                                rejections.append({"qid": qid, "status": "annotation_invalid",
                                    "reason": str(exc), "attempts": attempt + 1, "raw_response": reply})
                            else:
                                model_prompt = (prompt + "\nThe previous response failed validation: "
                                                + str(exc) + ". Return the required JSON; each aligned query "
                                                "must be copied exactly from a contiguous question span.")
                    if record is not None and checkpoint:
                        write_alignment_manifest(checkpoint, [record])
                if record is None:
                    continue
                counts.update(root["status"] for root in record["roots"])
            counts["questions_completed"] += 1
            print(json.dumps({"qid": qid, "status": "frozen"}), flush=True)
            yield record
    write_alignment_manifest(args.output, records())
    if args.rejections_output:
        write_alignment_manifest(args.rejections_output, rejections)
    completed = counts.pop("questions_completed", 0)
    print(json.dumps({"questions": completed, "input_questions": len(inputs), "rejected_questions": len(rejections),
                      "roots": dict(counts), "output": str(args.output)}))


if __name__ == "__main__":
    main()
