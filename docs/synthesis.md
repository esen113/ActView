# Synthesize action demonstrations

Start in the [configured environment](installation.md#shared-configuration).
Use one Bash session for the commands below.

The pipeline compiles the training split's SPARQL or KoPL reference programs,
executes the resulting actions through ActView, and checks the final answers
against the benchmark. Its output includes the evidence-disclosure actions,
such as `Expand`, that make subsequent queries possible. The reference
program guides the offline teacher. Each saved model input contains the
question, its configured starting points, and the public interaction history.

## Benchmark inputs

### KQA Pro

Download the dataset from the official release and extract `train.json`
and `kb.json` into `data/kqapro/`. Keep `val.json` there for evaluation.
The training rows need their original
`program` and `answer` fields. [KQA Pro download instructions](https://github.com/shijx12/KQAPro_Baselines#kqa-pro-baselines)

```bash
ACTVIEW_DATASET=KQAPro
ACTVIEW_DATA_DIR="${ACTVIEW_DATA_DIR:-$PWD/data/kqapro}"
export TOT_STARTING_POINT_POLICY=catalog_v1
export KQAPRO_RELATION_TAXONOMY="$PWD/tot/ontology/catalogs/kqapro_qwen3_8b_leaf8_v1/taxonomy.json"
export KQAPRO_RELATION_TAXONOMY_STRICT=1

backend_args=(
  --kg-backend kqapro
  --kqapro-kb-path "$ACTVIEW_DATA_DIR/kb.json"
)
```

KQA Pro uses its local knowledge base and the checked-in taxonomy. The
`catalog_v1` starting policy uses the public entity lookup and class catalog.

### CWQ, WebQSP, or GrailQA

Choose one dataset in the block below. Copy the train file from the
official release to `data/<dataset>/train.json`, preserving the reference
queries and answers.

| `ACTVIEW_DATASET` | Source train file | Starting points |
| --- | --- | --- |
| CWQ | `ComplexWebQuestions_train.json` ([download](https://github.com/alontalmor/WebAsKB)) | `catalog_v1` exposes starting entity IDs. |
| WebQSP | `WebQSP.train.json` ([download](https://www.microsoft.com/en-us/download/details.aspx?id=52763)) | `catalog_v1` exposes starting entity IDs. |
| GrailQA | `grailqa_v1.0_train.json` ([download](https://github.com/dki-lab/GrailQA)) | `provided_roots_v1` supplies linked entities and starting class IDs. |

Point the run at a Virtuoso instance loaded with the corresponding Freebase
snapshot. Use an existing database with the matching schema and snapshot. The client connects through HTTP
and ODBC. Install `pyodbc` and register the Virtuoso ODBC driver under the
name `Virtuoso` on the client. On Ubuntu the driver comes from the
`libvirtodbc0` package.

```bash
python -m pip install pyodbc
odbcinst -q -d -n Virtuoso
```

Supply the HTTP SPARQL URL (including the default graph URI if needed), the
SQL host and port, and the database file used to identify the snapshot in
the synthesis manifest. Set `FREEBASE_DBA_USER` and `FREEBASE_DBA_PASSWORD`
for instances that use custom SQL credentials.

```bash
ACTVIEW_DATASET=CWQ
ACTVIEW_DATA_DIR="$PWD/data/$ACTVIEW_DATASET"
export TOT_STARTING_POINT_POLICY=catalog_v1
# For ACTVIEW_DATASET=GrailQA, set TOT_STARTING_POINT_POLICY=provided_roots_v1.

backend_args=(
  --kg-backend freebase_sparql
  --freebase-sparql-url "${FREEBASE_SPARQL_URL:?Set the Virtuoso SPARQL URL}"
  --freebase-odbc-host "${FREEBASE_SQL_HOST:-127.0.0.1}"
  --freebase-odbc-port "${FREEBASE_SQL_PORT:-1111}"
  --freebase-snapshot-path "${FREEBASE_SNAPSHOT_PATH:?Set the Virtuoso database file path}"
)
```

## Execute the reference programs

`ACTVIEW_LIMIT=0` uses the full train file. Set `ACTVIEW_LIMIT=12` for
a small check, or pass `--only-qids-file` with a frozen list of question IDs
for a fixed cohort. Keep each cohort in its own output directory.

```bash
ACTVIEW_RUN="${ACTVIEW_RUN:-$PWD/outputs/actview-$ACTVIEW_DATASET}"
ACTVIEW_LIMIT="${ACTVIEW_LIMIT:-0}"
mkdir -p "$ACTVIEW_RUN"

python -u -m tot.sft.generate_freebase_plan_sft \
  --dataset-name "$ACTVIEW_DATASET" \
  --data-dir "$ACTVIEW_DATA_DIR" \
  "${backend_args[@]}" \
  --execution-contract online \
  --relation-filter off \
  --stage-budget 50 \
  --llm_backend constant \
  --hide-plan-in-prompt \
  --answer-criterion exact \
  --tokenizer "$ACTVIEW_MODEL" \
  --max-seq-len 20000 \
  --token-thinking-mode on \
  --limit "$ACTVIEW_LIMIT" \
  --question-timeout-seconds 300 \
  --output "$ACTVIEW_RUN/trajectories.jsonl" \
  --warn-qids-output "$ACTVIEW_RUN/warnings.jsonl" \
  --filter-stats-output "$ACTVIEW_RUN/filter_stats.jsonl" \
  --validation-manifest-output "$ACTVIEW_RUN/synthesis_manifest.json"
```

`trajectories.jsonl` contains the accepted executions. The summary and
warning files record how many source questions were retained and why the
others were excluded. The manifest records the effective options and
ontology identity.

## Package Action-only supervision

Convert each saved decision state and its next action into a chat training
example. The converter omits standalone Thought targets and retains the
input the model had at the action. If any Action example exceeds 20,000
tokens under the Qwen chat template, the converter excludes that entire
question's trajectory and records the reason in `conversion_manifest.json`.

```bash
python - "$ACTVIEW_MODEL" "$ACTVIEW_RUN" <<'PY'
import sys
from pathlib import Path

from transformers import AutoTokenizer

from tot.sft.download_and_prepare_sft import package_chat_episodes

model, run = sys.argv[1], Path(sys.argv[2])
tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False, trust_remote_code=True)
manifest = package_chat_episodes(
    [run / "trajectories.jsonl"],
    chat_path=run / "train.action_only.chat.jsonl",
    tokenizer=tokenizer,
    max_seq_len=20_000,
    system_text="",
    skip_thoughts=True,
    enable_thinking=True,
    manifest_path=run / "conversion_manifest.json",
)
print(f"Accepted {manifest['accepted_episodes']} questions and {manifest['accepted_rows']} Actions")
PY
```

Continue to [training](training.md) with the same `ACTVIEW_RUN`.
