# Evaluate ActView

Load the [shared configuration](installation.md#shared-configuration) and
the [benchmark input block](synthesis.md#benchmark-inputs) used for training.
Set `ACTVIEW_RUN` to the same run directory. Keep the starting-point policy
and tokenizer consistent with the adapter's `data_manifest.json`.

## Choose the held-out split

For KQA Pro, place the official `val.json` alongside `kb.json`.

```bash
ACTVIEW_QA="$ACTVIEW_DATA_DIR/val.json"
eval_args=(--kg_backend kqapro --kqapro_kb_path "$ACTVIEW_DATA_DIR/kb.json")
```

For a Freebase dataset, choose one of the official labeled files below.
Keep the original annotations, which supply the configured starting points
and the references used for evaluation.

| Dataset | File | Starting-point policy |
| --- | --- | --- |
| CWQ | `ComplexWebQuestions_dev.json` | `catalog_v1` |
| WebQSP | `WebQSP.test.json` | `catalog_v1` |
| GrailQA | `grailqa_v1.0_dev.json` | `provided_roots_v1` |

```bash
# Change the filename for WebQSP or GrailQA.
ACTVIEW_QA="$ACTVIEW_DATA_DIR/ComplexWebQuestions_dev.json"
eval_args=(
  --kg_backend freebase_sparql
  --freebase_sparql_url "$FREEBASE_SPARQL_URL"
  --freebase_odbc_host "${FREEBASE_SQL_HOST:-127.0.0.1}"
  --freebase_odbc_port "${FREEBASE_SQL_PORT:-1111}"
)
```

## Run local inference

This recipe uses Hugging Face decoding on one GPU, greedy generation and
a fixed sample of 1,000 questions. It disables the final guess on budget
exhaustion. For a quick startup check, set `ACTVIEW_ADAPTER` to
`$ACTVIEW_RUN/check-adapter`, `ACTVIEW_SAMPLE_SIZE=1` and `ACTVIEW_STEPS=2`
first. Use a fresh output directory for each experiment. Reusing a prediction
file resumes its completed question IDs.

```bash
ACTVIEW_ADAPTER="${ACTVIEW_ADAPTER:-$ACTVIEW_RUN/adapter}"
ACTVIEW_SAMPLE_SIZE="${ACTVIEW_SAMPLE_SIZE:-1000}"
ACTVIEW_STEPS="${ACTVIEW_STEPS:-200}"
ACTVIEW_EVAL="${ACTVIEW_EVAL:-$ACTVIEW_RUN/eval-$ACTVIEW_SAMPLE_SIZE-steps$ACTVIEW_STEPS}"
mkdir -p "$ACTVIEW_EVAL"
export TOT_FINAL_GUESS_ON_BUDGET=0 TOT_DO_SAMPLE=0
CUDA_VISIBLE_DEVICES=0 python -u -m tot.run \
  --dataset "$ACTVIEW_DATASET" --path "$ACTVIEW_DATA_DIR" --qa_file "$ACTVIEW_QA" \
  "${eval_args[@]}" --skip-cwq-download \
  --llm_backend hf_chat --model_path "$ACTVIEW_MODEL" --lora_dir "$ACTVIEW_ADAPTER" \
  --planner linear-cwq --sample_size "$ACTVIEW_SAMPLE_SIZE" --sample_seed 42 \
  --max_steps "$ACTVIEW_STEPS" --stage_budget 50 --reason-max 70 --json-max 80 \
  --relation-filter off --no_fallback_resolve --eval_mode exact \
  --save_file "$ACTVIEW_EVAL/predictions.jsonl"
```

The JSONL output contains the question ID, prediction, reference answers,
completion flag and `exact_score`. The runner gives unfinished questions zero.
These are the repository's answer checks. Official leaderboard metrics may
use a different evaluator. The command above uses no remote model judge.

## Read the complete prediction file

```bash
python - "$ACTVIEW_EVAL/predictions.jsonl" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]
if not rows:
    raise SystemExit("No saved predictions")
print("Questions", len(rows))
print("Finish rate", sum(bool(r["finished"]) for r in rows) / len(rows))
print("Mean exact_score", sum(float(r["exact_score"]) for r in rows) / len(rows))
PY
```
