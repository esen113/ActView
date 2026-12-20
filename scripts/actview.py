"""Run the public recipes from the repository root. Model and graph logic live in tot."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILE = "train.action_only.chat.jsonl"
SPLITS = {
    "KQAPro": "val.json",
    "CWQ": "ComplexWebQuestions_dev.json",
    "WebQSP": "WebQSP.test.json",
    "GrailQA": "grailqa_v1.0_dev.json",
}


def demo(step, mini):
    if mini:
        from scripts.mini import play
        events = play(mini)
    else:
        case = json.loads((ROOT / "docs/assets/kqapro-example.json").read_text())
        print("ActView · recorded KQA Pro run ·", case["qid"])
        print(case["question"])
        events = ((e["action"], e["evidence"]) for e in case["events"])
    for n, (action, evidence) in enumerate(events, 1):
        print(f"\n{n:>2}  {action['name']}", json.dumps(action["args"], ensure_ascii=False))
        if step and sys.stdin.isatty():
            input("    Press Enter to reveal the observation ")
        for line in evidence:
            print("    →", line)
    if not mini:
        print("\nRun live with  ./actview eval KQAPro --pretrained --sample-size 1")


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def arguments():
    parser = argparse.ArgumentParser(prog="./actview", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("demo", help="replay a run or execute the tiny graph")
    show.add_argument("--mini", type=Path, nargs="?", metavar="KB",
                      const=ROOT / "docs/assets/mini-kb.json",
                      help="execute scripted actions on the included graph or an edited copy")
    show.add_argument("--step", action="store_true", help="pause before each observation")
    for cmd, help_text in [
        ("check", "check the environment and optional benchmark files"),
        ("fetch", "download a pinned LoRA adapter and verify its files"),
        ("synthesize", "execute reference programs and export action examples"),
        ("train", "train a new LoRA adapter"),
        ("eval", "evaluate an adapter on a held-out split"),
    ]:
        p = commands.add_parser(cmd, help=help_text)
        p.add_argument("dataset", choices=SPLITS, nargs="?" if cmd == "check" else None)
        if cmd == "check":
            p.add_argument("--stage", choices=["synthesize", "train", "eval"])
        elif cmd != "fetch":
            p.add_argument("--dry-run", action="store_true", help="print the recipe without loading data or weights")
        if cmd == "synthesize":
            p.add_argument("--limit", type=positive, help="number of source questions, default all")
            p.add_argument("--qids", type=Path, help="file of selected training IDs")
        if cmd == "train":
            p.add_argument("--gpus", type=positive, default=1, help="number of visible devices to use")
            p.add_argument("--epochs", type=positive, default=1)
            p.add_argument("--max-steps", type=positive, help="override epochs for a short test")
        if cmd == "eval":
            group = p.add_mutually_exclusive_group()
            group.add_argument("--pretrained", action="store_true", help="download the released adapter")
            group.add_argument("--adapter", type=Path, help="path to a local adapter")
            p.add_argument("--sample-size", type=positive, default=1000)
            p.add_argument("--steps", type=positive, default=200)
    args = parser.parse_args()
    if args.command == "check" and args.stage and not args.dataset:
        parser.error("select a dataset for --stage")
    return args


def release(dataset):
    path = ROOT / "scripts/releases.json"
    return json.loads(path.read_text()).get(dataset, {})


def fetch(dataset, run, dry=False):
    spec = release(dataset).get("model")
    if not spec:
        raise SystemExit(f"No published release for {dataset}. Use synthesize, then train.")
    directory = run / "downloads" / "model" / spec["revision"]
    if not dry:
        for filename, digest in spec["files"].items():
            path = directory / filename
            if not path.is_file():
                from huggingface_hub import hf_hub_download

                print(f"Downloading {spec['repo']} / {filename}", flush=True)
                hf_hub_download(repo_id=spec["repo"], revision=spec["revision"],
                                repo_type="model",
                                filename=filename, local_dir=directory)
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise SystemExit(f"Checksum mismatch. Remove {path} and fetch again.")
    return directory


def backend(dataset, data, synth):
    if dataset == "KQAPro":
        params = {"kg_backend": "kqapro", "kqapro_kb_path": data / "kb.json"}
    else:
        params = {
            "kg_backend": "freebase_sparql",
            "freebase_sparql_url": os.getenv("FREEBASE_SPARQL_URL", ""),
            "freebase_odbc_host": os.getenv("FREEBASE_SQL_HOST", "127.0.0.1"),
            "freebase_odbc_port": os.getenv("FREEBASE_SQL_PORT", "1111"),
        }
        if synth:
            params["freebase_snapshot_path"] = os.getenv("FREEBASE_SNAPSHOT_PATH", "")
    return [part for key, item in params.items()
            for part in ("--" + (key.replace("_", "-") if synth else key), str(item))]


def prerequisites(dataset, data, stage, run):
    if stage == "train":
        if not (run / TRAIN_FILE).is_file():
            yield f"Missing {run / TRAIN_FILE}. Run ./actview synthesize {dataset} first."
        return
    if stage == "synthesize":
        if not (ROOT / ".git").exists():
            yield "Synthesis needs a Git checkout. In Docker, mount the clone at /opt/actview."
        if not (data / "train.json").is_file():
            yield f"Place the training split at {data / 'train.json'}."
    elif not (data / SPLITS[dataset]).is_file():
        yield f"Missing evaluation split {data / SPLITS[dataset]}."
    if dataset == "KQAPro":
        if not Path(os.environ["KQAPRO_RELATION_TAXONOMY"]).is_file():
            yield "KQA Pro taxonomy missing from checkout."
        if not (data / "kb.json").is_file():
            yield f"Missing knowledge base {data / 'kb.json'}."
    else:
        if not os.getenv("FREEBASE_SPARQL_URL"):
            yield "Set FREEBASE_SPARQL_URL for the Freebase service."
        if stage == "synthesize" and not Path(os.getenv("FREEBASE_SNAPSHOT_PATH", "")).is_file():
            yield "Set FREEBASE_SNAPSHOT_PATH to the Virtuoso database file."


def check(dataset, data, stage, run=None):
    from importlib import metadata

    try:
        from packaging.requirements import Requirement
    except ImportError:
        raise SystemExit("Install requirements.txt first. See docs/installation.md.") from None

    if dataset and not stage:
        stage = "eval"
    problems = []
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        dependency = Requirement(line)
        try:
            version = metadata.version(dependency.name)
            if not dependency.specifier.contains(version, prereleases=True):
                problems.append(f"{line} requested, found {version}")
        except metadata.PackageNotFoundError:
            problems.append(f"missing {line}")
    print(f"Python {sys.version.split()[0]} · {sys.executable}")
    try:
        import torch
        print(f"PyTorch {torch.__version__} · {torch.cuda.device_count()} CUDA device(s)")
        if stage in ("train", "eval") and not torch.cuda.is_available():
            problems.append(f"{stage} requires a CUDA device")
    except (ImportError, OSError) as exc:
        problems.append(str(exc))
    if dataset:
        print(f"{dataset} · {stage} · {data}")
        problems.extend(prerequisites(dataset, data, stage, run))
        if dataset != "KQAPro" and stage != "train":
            try:
                import pyodbc
                if "Virtuoso" not in pyodbc.drivers():
                    problems.append("Register the Virtuoso ODBC driver.")
            except (ImportError, OSError) as exc:
                problems.append(str(exc))
    if problems:
        raise SystemExit("\n".join(f"  - {s}" for s in problems) + "\nSee docs/installation.md.")
    print("Checks passed. This offline check does not download weights or query a remote graph.")


def invoke(command, dry):
    # Keep connection URLs out of logs. They may include credentials.
    print(shlex.join(["$FREEBASE_SPARQL_URL" if str(x) == os.getenv("FREEBASE_SPARQL_URL")
                      else str(x) for x in command]), flush=True)
    if not dry:
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as exc:
            raise SystemExit(exc.returncode) from None


def synthesize(args, data, run, model):
    trajectories = run / "trajectories.jsonl"
    train = run / TRAIN_FILE
    if not args.dry_run and (trajectories.exists() or train.exists()):
        raise SystemExit("Synthesis output exists. Choose a fresh ACTVIEW_RUN.")
    invoke([sys.executable, "-u", "-m", "tot.sft.generate_freebase_plan_sft",
            "--dataset-name", args.dataset, "--data-dir", data, *backend(args.dataset, data, True),
            "--execution-contract", "online", "--relation-filter", "off",
            "--stage-budget", os.environ["SFT_STAGE_BUDGET"], "--llm_backend", "constant",
            "--hide-plan-in-prompt", "--answer-criterion", "exact", "--tokenizer", model,
            "--max-seq-len", os.environ["TOT_CLIP_PROMPT_TOKENS"], "--token-thinking-mode", "on",
            "--limit", str(args.limit or 0), "--question-timeout-seconds", "300",
            "--output", trajectories, "--warn-qids-output", run / "warnings.jsonl",
            "--filter-stats-output", run / "filter_stats.jsonl",
            "--validation-manifest-output", run / "synthesis_manifest.json",
            *(["--only-qids-file", args.qids] if args.qids else [])], args.dry_run)
    if args.dry_run:
        print(f"Package {trajectories} → {train}")
        return
    from transformers import AutoTokenizer
    from tot.sft.download_and_prepare_sft import package_chat_episodes

    manifest = package_chat_episodes(
        [trajectories], chat_path=train,
        tokenizer=AutoTokenizer.from_pretrained(model, use_fast=False, trust_remote_code=True),
        max_seq_len=int(os.environ["TOT_CLIP_PROMPT_TOKENS"]), system_text="",
        skip_thoughts=True, enable_thinking=True, manifest_path=run / "conversion_manifest.json")
    print(f"Accepted {manifest['accepted_episodes']} questions and {manifest['accepted_rows']} actions")
    if not manifest["accepted_rows"]:
        raise SystemExit(f"No training examples. Check {run / 'warnings.jsonl'}.")


def train(args, run, model):
    out = run / ("check-adapter" if args.max_steps else "adapter")
    if not args.dry_run and out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty. Choose a fresh ACTVIEW_RUN.")
    source = run / TRAIN_FILE
    launcher = [sys.executable]
    if args.gpus > 1:
        launcher += ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(args.gpus)]
    invoke([*launcher, "-m", "tot.sft.train_qlora_sft", "--model", model, "--data", source,
            "--out", out, "--epochs", str(args.epochs), "--batch", "1",
            "--grad_accum", "1" if args.max_steps else "12",
            "--max_seq_len", os.environ["TOT_CLIP_PROMPT_TOKENS"], "--thinking_mode", "on",
            "--seed", "42", "--lr", "1e-4", "--lora_r", "96", "--lora_alpha", "384",
            *(["--max_steps", str(args.max_steps)] if args.max_steps else [])], args.dry_run)


def evaluate(args, data, run, model):
    custom = args.adapter or os.getenv("ACTVIEW_ADAPTER")
    adapter = Path(custom) if custom else run / "adapter"
    if args.pretrained or (not custom and not adapter.exists()):
        adapter = fetch(args.dataset, run, args.dry_run)
    if not args.dry_run and not (adapter / "adapter_config.json").is_file():
        raise SystemExit(f"Missing adapter in {adapter}. Use --pretrained for a released model.")
    out = Path(os.getenv("ACTVIEW_EVAL", run / f"eval-{adapter.name}-{args.sample_size}-steps{args.steps}"))
    results = out / "predictions.jsonl"
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
    os.environ.update(TOT_FINAL_GUESS_ON_BUDGET="0", TOT_DO_SAMPLE="0")
    invoke([sys.executable, "-u", "-m", "tot.run", "--dataset", args.dataset,
            "--path", data, "--qa_file", data / SPLITS[args.dataset],
            *backend(args.dataset, data, False), "--skip-cwq-download",
            "--llm_backend", "hf_chat", "--model_path", model, "--lora_dir", adapter,
            "--planner", "linear-cwq", "--sample_size", str(args.sample_size),
            "--sample_seed", "42", "--max_steps", str(args.steps),
            "--stage_budget", os.environ["SFT_STAGE_BUDGET"], "--reason-max", "70",
            "--json-max", "80", "--relation-filter", "off", "--no_fallback_resolve",
            "--eval_mode", "exact", "--save_file", results], args.dry_run)
    if not args.dry_run:
        with results.open() as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if not rows:
            raise SystemExit("No saved predictions.")
        print(f"Questions {len(rows)} · Finish {sum(bool(r['finished']) for r in rows) / len(rows):.2%}"
              f" · mean exact_score {sum(float(r['exact_score']) for r in rows) / len(rows):.2%}")
        print(results)


def main():
    args = arguments()
    dataset = "KQAPro" if args.command == "demo" else args.dataset
    if dataset is None:
        return check(None, None, None)
    data = Path(os.getenv("ACTVIEW_DATA_DIR", ROOT / "data" / ("kqapro" if dataset == "KQAPro" else dataset)))
    run = Path(os.getenv("ACTVIEW_RUN", ROOT / "outputs" / f"actview-{dataset}"))
    # Match the prompt used to package this benchmark's training split.
    history = release(dataset).get("history")
    if history:
        os.environ["TOT_HISTORY_POLICY"] = history
    os.environ["TOT_STARTING_POINT_POLICY"] = "provided_roots_v1" if dataset == "GrailQA" else "catalog_v1"
    if dataset == "KQAPro":
        os.environ.update(KQAPRO_RELATION_TAXONOMY=str(ROOT / "tot/ontology/catalogs/kqapro_qwen3_8b_leaf8_v1/taxonomy.json"),
                          KQAPRO_RELATION_TAXONOMY_STRICT="1")
    if args.command == "demo":
        return demo(args.step, args.mini)
    if args.command == "check":
        return check(dataset, data, args.stage, run)
    if args.command == "fetch":
        print(fetch(dataset, run))
        return
    if args.dry_run:
        print(f"History {os.environ['TOT_HISTORY_POLICY']} · starts {os.environ['TOT_STARTING_POINT_POLICY']}")
    else:
        errors = list(prerequisites(dataset, data, args.command, run))
        if errors:
            raise SystemExit("\n".join(errors) + "\nSee docs/synthesis.md#benchmark-inputs.")
        run.mkdir(parents=True, exist_ok=True)
    model = os.environ["ACTVIEW_MODEL"]
    if args.command == "synthesize":
        synthesize(args, data, run, model)
    elif args.command == "train":
        train(args, run, model)
    else:
        evaluate(args, data, run, model)


if __name__ == "__main__":
    main()
