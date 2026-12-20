# Reproducing an ActView run

The [paper results](../README.md#main-results) describe the original controlled
experiments. This release provides three updated LoRA adapters and an executable
workflow for new runs. The public instructions have been revised. The training
archives and original evaluation services are not required to run this workflow.

## Choose a comparison

| Benchmark | Public evaluation input | Released LoRA | What the command scores |
| --- | --- | --- | --- |
| CWQ | Development | Full | Complete answer set, with aliases scoped to each entity |
| WebQSP | Test | Full, trained directly on WebQSP | Same Freebase answer check |
| KQA Pro | Validation | 30k pool | Case-insensitive exact answer after whitespace normalization |
| GrailQA | Development | Bring a local adapter | GrailQA profile, benchmark-provided entity and class anchors |

The paper reports exact-match Hits@1 for Freebase tasks and exact-match accuracy
for KQA Pro. Its KQA Pro training pool had 10,000 questions. The public adapter
used 30,000 candidates, including 28,292 accepted questions. Running synthesis on
the entire official KQA Pro training split selects a larger pool again.

The public CLI prints **mean exact_score**, Finish rate and a predictions path.
In CWQ and WebQSP, if the complete gold set is A and B, returning A alone or
returning A, B and C both score zero. Entity aliases are resolved for scoring.
Unfinished runs score zero. See the [Freebase evaluator](../tot/protocol/parity.py)
and [KQA Pro evaluator](../tot/utils/kqapro_answer.py). A reader comparing to
the paper should establish the same checkpoint, examples and evaluator first.

## Run a fixed release

Clone with Git, then use [installation](installation.md) and
[benchmark setup](synthesis.md#benchmark-inputs). A single KQA Pro question
is the shortest path to live model inference.

```bash
git switch --detach v1.0.0
git rev-parse HEAD
./actview check KQAPro --stage eval
./actview eval KQAPro --pretrained --sample-size 1
```

For a longer run choose **one** benchmark. The [model inventory](../scripts/releases.json)
pins the adapter revisions and checksums. Set `ACTVIEW_MODEL` to a fixed local
Qwen3-8B snapshot to control the base model and tokenizer too.

```bash
./actview eval CWQ --pretrained
./actview eval WebQSP --pretrained
./actview eval KQAPro --pretrained
```

The defaults are seed 42, 1,000 sampled questions, greedy Hugging Face
generation and a 200-step loop budget. A loop step can be a neutral thought
or a graph action. For example, the recorded KQA Pro question uses nine
actions and 18 loop steps. The UI displays the actions. The `steps_used`
field counts loop steps. The CLI uses a two-observation detailed history with
v1 on CWQ and WebQSP and v2 on KQA Pro and GrailQA.

## Keep comparisons separate

Use a fresh `ACTVIEW_EVAL` directory for each distinct set of weights, question
file, graph snapshot or runtime configuration. The default directory uses the
adapter's last path component. Two local folders named `adapter` can collide.
The same directory resumes previously completed question IDs.

```bash
ACTVIEW_EVAL="$PWD/outputs/cwq-run-a" ./actview eval CWQ --adapter /models/run-a/adapter
ACTVIEW_EVAL="$PWD/outputs/cwq-run-b" ./actview eval CWQ --adapter /models/run-b/adapter
```

Record the code revision, model revisions, graph digest, input file hash,
command and configuration with your results. Seed 42 alone cannot establish
an identical sample if the input order changed. The following check compares
two local output files without sharing question text, answers or prompts.

```bash
python - outputs/cwq-run-{a,b}/predictions.jsonl <<'PY'
import json
import sys

def read(path):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    by_id = {row["qid"]: row for row in rows}
    if not rows or len(rows) != len(by_id):
        raise ValueError(f"Empty or duplicate IDs in {path}")
    return by_id

a, b = map(read, sys.argv[1:])
if a.keys() != b.keys():
    raise ValueError("Different question sets")
for label, run in [("A", a), ("B", b)]:
    print(label, len(run), "questions,", sum(r["finished"] for r in run.values()),
          "finished,", sum(r["exact_score"] for r in run.values()) / len(run), "mean exact_score")
PY
```

For a new training run, follow [synthesis](synthesis.md) and [training](training.md).
Keep the local synthesis, conversion and training manifests together. The CLI
reads your locally generated examples. It does not download training archives.
