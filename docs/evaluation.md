# Evaluate an adapter

Use the [Python or Docker environment](installation.md). See the
[reproduction guide](reproduction.md) for paper settings and score interpretation.
Place the original labeled split in the dataset directory, keeping all annotations.
These provide starting information and references for scoring.

| Dataset | Evaluation file | Graph |
| --- | --- | --- |
| KQAPro | `data/kqapro/val.json` | `data/kqapro/kb.json` |
| CWQ | `data/CWQ/ComplexWebQuestions_dev.json` | Freebase |
| WebQSP | `data/WebQSP/WebQSP.test.json` | Freebase |
| GrailQA | `data/GrailQA/grailqa_v1.0_dev.json` | Freebase |

See [benchmark sources and Freebase configuration](synthesis.md#benchmark-inputs).
Set `ACTVIEW_DATA_DIR` for a different directory. GrailQA uses linked entities
and starting class IDs from the annotated graph query, the paper's schema-oracle
setting. The other three tasks use `catalog_v1`.

## Evaluate a released adapter

```bash
./actview check KQAPro --stage eval
./actview eval KQAPro --pretrained --sample-size 1
```

The launcher downloads the pinned LoRA and verifies both files. You can prefetch
them with `./actview fetch KQAPro`. Model inference also needs Qwen3-8B.
To use a local snapshot, set `ACTVIEW_MODEL` to its directory.

```bash
./actview eval WebQSP --pretrained
./actview eval CWQ --pretrained
```

## Evaluate a local adapter

Pass a directory that contains `adapter_config.json` and `adapter_model.safetensors`.
The command below also works with a saved training checkpoint.

```bash
./actview eval CWQ --adapter outputs/actview-CWQ/adapter --sample-size 100
```

Without an explicit option, the launcher uses `ACTVIEW_ADAPTER` or the local
`$ACTVIEW_RUN/adapter`. If neither exists it downloads the published adapter
when available. GrailQA requires a local adapter.

## Interpret a run

The default command uses one GPU, greedy Hugging Face generation, seed 42,
1,000 questions and a 200-step budget. Use `--steps` to change the budget.
The agent can only use evidence the environment exposes. It cannot make a
final guess after its budget runs out. No remote model judge is required.

The terminal reports Finish rate, mean `exact_score` and the path to
`predictions.jsonl`. Each row includes `qid`, `model_answer`, `gt_answer`,
`finished` and `steps_used`. Unfinished questions score zero. These are the
repository's answer checks. Official leaderboard scoring may differ.

The default run directory is `outputs/actview-<dataset>`. Evaluations use a
subdirectory named for the adapter, sample size and step limit. Repeating a
command resumes completed IDs. Set `ACTVIEW_EVAL` to a fresh path when changing
the underlying weights, graph snapshot or question file. Different local adapters
with the same folder name share the default output path.
