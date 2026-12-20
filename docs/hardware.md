# Hardware and storage

Choose the smallest setup that answers your question. The sizes below are
planning figures from one development machine. GPU memory varies with the
model loader, prompt length and batch size.

| Goal | Compute | Files to budget for |
| --- | --- | --- |
| [Browser replay](https://esen113.github.io/ActView/#demo) or `./actview demo` | Browser or Python 3, CPU | A recorded trace, no weights |
| `./actview demo --mini` | CPU, [lightweight environment](installation.md#tiny-graph-on-cpu) | Bundled 27-entity JSON graph and taxonomy |
| KQA Pro synthesis | CPU, Qwen tokenizer | Local KB and train JSON, about 161 MiB together, plus generated trajectories |
| KQA Pro inference | One CUDA GPU | KB and validation JSON, about 87 MiB together, plus model and logs |
| CWQ, WebQSP or GrailQA | Graph server and CPU for synthesis, CUDA for inference | [Freebase deployment](freebase.md), benchmark files, outputs |
| QLoRA training | One GPU for a small check, four for the documented recipe | Base model, local examples, Arrow cache, checkpoints |

## Model and run storage

- The local Qwen3-8B snapshot occupies about 16 GiB. Each adapter is about
  1 GiB. Cache the base once and reuse it with `ACTVIEW_MODEL`.
- A single RTX 5090 with 32 GB of VRAM completed a KQA Pro validation
  question and a separate one-update training check. Longer examples can
  need more memory. Treat this as one tested setup. Minimum requirements vary.
- The one-update run used about 4 GiB for the exported adapter and one
  optimizer checkpoint. Retaining more checkpoints increases that footprint.
- Start with a small `--limit` and measure the generated files. Trajectory
  sizes depend on relation counts and the number of tool calls. The one-step
  check does not measure the worst-case memory cost of 20,000 tokens.

```bash
df -h .
free -h
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
du -sh "${ACTVIEW_RUN:-outputs}" "${HF_HOME:-$HOME/.cache/huggingface}"
```

## Freebase

The [archived gzip](https://archive.org/details/freebase-rdf-latest) is roughly
29 GiB. Google's [description of the export](https://developers.google.com/freebase/index)
lists about 250 GB uncompressed. The two sources can reflect different versions.
The [streaming import](freebase.md) keeps compressed chunks and avoids an
additional decompressed copy.

For planning, one working Virtuoso database here occupies about 150 GiB.
An independently imported graph may have a different size. Allow space for
the download, compressed chunks, indexes, logs, temporary tables and checkpoints
at the same time. Start with **at least 350 GiB free on SSD** for the graph
as a planning estimate, monitor the first batches, and reserve model and
training space separately. Backups need a separate budget.

For a dedicated graph server, 64 GiB of host RAM is a reasonable starting
budget. Follow the [Virtuoso buffer sizing guide](https://docs.openlinksw.com/virtuoso/rdfperformancetuning/)
using the effective memory limit of the process. Each buffer accounts for
about 8 KiB plus overhead. A pool of 4,000,000 buffers occupies roughly 30.5 GiB
before overhead. For that example, `MaxDirtyBuffers = 3000000` keeps the dirty
page limit below the pool size. Leave room for joins, other services and the OS.
The 20,000-buffer starter configuration in the guide fits smoke tests. Increase
it on a dedicated machine before loading the full graph.
