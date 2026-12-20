# Synthesize action demonstrations

Start with [installation](installation.md). Synthesis runs the graph tools
on CPU and only needs the tokenizer from Qwen3-8B.

## Benchmark inputs

### KQA Pro

Download the [official dataset](https://github.com/shijx12/KQAPro_Baselines#kqa-pro-baselines).
Keep the original KoPL programs and answers. The local graph needs no server.

```text
data/kqapro/
├── kb.json
├── train.json
└── val.json
```

For evaluation alone, only `kb.json` and `val.json` are required.
ActView uses the public entity lookup, class catalog and the checked-in KQA Pro taxonomy.

### Freebase

Place the chosen train file at `data/<dataset>/train.json`. Keep the original
reference queries and answers. The [evaluation files](evaluation.md) go in the same directory.

| Dataset | Source file | Starting information |
| --- | --- | --- |
| CWQ | [ComplexWebQuestions_train.json](https://github.com/alontalmor/WebAsKB) | Linked entity IDs |
| WebQSP | [WebQSP.train.json](https://www.microsoft.com/en-us/download/details.aspx?id=52763) | Linked entity IDs |
| GrailQA | [grailqa_v1.0_train.json](https://github.com/dki-lab/GrailQA) | Linked entities and starting class IDs |

Use a Virtuoso instance loaded with the matching Freebase snapshot. The client connects
through HTTP and ODBC. On Ubuntu, install `unixodbc`, `odbcinst` and `libvirtodbc0`.
Register the installed driver as `Virtuoso`. The Docker image includes this client setup.

```bash
python -m pip install pyodbc
odbcinst -q -d -n Virtuoso
```

The following example assumes a local server with the indicated graph URI.
Change the ports, graph URI and snapshot path for your instance. Use
`FREEBASE_DBA_USER` and `FREEBASE_DBA_PASSWORD` for custom SQL credentials.
Synthesis reads the database file to identify the snapshot in the run manifest.
Evaluation needs the service endpoints only.

```bash
export FREEBASE_SPARQL_URL='http://127.0.0.1:8890/sparql?default-graph-uri=http://freebase.com'
export FREEBASE_SQL_HOST=127.0.0.1 FREEBASE_SQL_PORT=1111
export FREEBASE_SNAPSHOT_PATH=/path/to/virtuoso.db
./actview check CWQ --stage synthesize
```

## Run the compiler

The launcher reads the benchmark files from the paths above. Set `ACTVIEW_DATA_DIR`
to override the directory. Each experiment gets its own `ACTVIEW_RUN`. By default
that directory is `outputs/actview-<dataset>`.

```bash
ACTVIEW_RUN="$PWD/outputs/kqa-smoke" ./actview synthesize KQAPro --limit 4
```

Choose one of the following for a full training split. Keep small tests and full runs
in separate directories. Use `--qids FILE` to select a fixed list of training IDs.

```bash
./actview synthesize KQAPro
./actview synthesize CWQ
./actview synthesize WebQSP
./actview synthesize GrailQA
```

The compiler translates reference programs into tool calls. It executes the calls,
including `Expand` actions needed to make evidence visible, and checks the final
answer. The chat exporter then pairs each decision-time input with the next action.
If any action exceeds the 20,000-token limit under the Qwen chat template,
the exporter excludes the entire question.

| Output in the run directory | Use |
| --- | --- |
| `train.action_only.chat.jsonl` | Input to [training](training.md) |
| `trajectories.jsonl` | Accepted graph executions |
| `warnings.jsonl`, `filter_stats.jsonl` | Inspect rejected questions |
| `synthesis_manifest.json`, `conversion_manifest.json` | Configuration, source identity and admission counts |

Use `./actview synthesize CWQ --dry-run` to inspect the command. The launcher
uses two detailed observations with `linear_window_v1` on CWQ and WebQSP and
`linear_window_v2` on KQA Pro and GrailQA. The latter also retains read-only
summaries of earlier attempts. The released KQA Pro adapter was trained on a fixed
30,000-question pool. Running the entire official training split covers more questions.
