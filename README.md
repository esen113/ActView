# ActView

**ActView: Policy-Controlled Evidence Exposure for Knowledge Graph Agents**

[Yifeng Chen](mailto:chenyf08@bu.edu) · AAAI 2027 · [MIT code license](LICENSE)

ActView trains a language model to choose which parts of a knowledge graph to inspect.
The model can open a category, read the relations it contains and query those relations.
The graph engine keeps the complete result of each query, even when the model sees a short preview.

[Try the demo](#try-the-demo) · [Pretrained models](#pretrained-models) · [Run a model](#run-a-model) · [Train](#train-an-adapter) · [Paper results](#paper-results) · [Docker](docs/installation.md#docker)

## Try the demo

With Git, Bash and Python 3, run a recorded KQA Pro example in your terminal.
It needs no GPU, graph server or model download.

```bash
git clone https://github.com/esen113/ActView.git
cd ActView
./actview demo --step
```

Press Enter to reveal each tool response. Use `./actview demo` to print the whole run.
The agent starts with 16,960 entities. It opens **Media and Content Metadata**, then
**Digital Resources and URLs**, to find the official website field. Matching the URL
identifies *The Flowers of War*. The agent reads its running time of 146 minutes and
answers **no** to a question asking whether it runs for less than 238.9 seconds.
The [recording](docs/assets/kqapro-example.json) pairs each real action with selected lines of evidence.
It adapts [KQA Pro](https://github.com/shijx12/KQAPro_Baselines) by Shulin Cao et al. under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

![A CWQ trajectory in which the agent expands the Location branch, selects a commercial emissions relation, and identifies Jefferson County.](docs/assets/actview-case-study.svg)

## Pretrained models

These LoRA adapters use [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B).
The [release list](scripts/releases.json) pins each model revision and the SHA-256 checksums
of its weights and configuration. Run `./actview fetch CWQ` to download an adapter on its own.

| Benchmark | LoRA adapter | Training questions | Supervised actions |
| --- | --- | ---: | ---: |
| CWQ | [Full](https://huggingface.co/YF0808/ActView-Qwen3-8B-CWQ) | 26,167 | 519,119 |
| WebQSP | [Full](https://huggingface.co/YF0808/ActView-Qwen3-8B-WebQSP) | 2,986 | 41,545 |
| KQA Pro | [30k](https://huggingface.co/YF0808/ActView-Qwen3-8B-KQAPro) | 28,292 | 224,339 |

The counts describe the training runs for these updated checkpoints.
WebQSP was trained directly on WebQSP. KQA Pro used a pool of 30,000 questions.
The public runtime uses revised instructions. To create your own training examples,
follow the [synthesis guide](docs/synthesis.md).

## Run a model

[Install the environment](docs/installation.md) and start with KQA Pro. It runs on a local JSON
graph. Put the official `kb.json` and `val.json` in `data/kqapro/`. The command below
downloads the adapter, loads Qwen3-8B and runs one live validation question.

```bash
./actview check KQAPro --stage eval
./actview eval KQAPro --pretrained --sample-size 1
```

For CWQ and WebQSP, [connect to Freebase](docs/synthesis.md#freebase) first.
The default evaluation samples 1,000 questions with seed 42 and writes predictions
under `outputs/`. See [evaluation](docs/evaluation.md) for split files and scoring.

```bash
./actview eval CWQ --pretrained
./actview eval WebQSP --pretrained
```

## Train an adapter

For a full CWQ run, [prepare the original benchmark and Freebase](docs/synthesis.md#freebase).
The first command runs the reference queries and prepares action examples locally.
The second trains a fresh adapter on four GPUs. The third evaluates it.

```bash
./actview synthesize CWQ
CUDA_VISIBLE_DEVICES=0,1,2,3 ./actview train CWQ --gpus 4
./actview eval CWQ
```

For a short test, put the official KQA Pro `train.json` beside the other
benchmark files. The following commands synthesize a small batch, train for one update
and evaluate that new adapter. Omit `--limit` and `--max-steps` for a full run in a fresh directory.

```bash
export ACTVIEW_RUN="$PWD/outputs/kqa-small"
./actview synthesize KQAPro --limit 4
./actview train KQAPro --max-steps 1
./actview eval KQAPro --adapter "$ACTVIEW_RUN/check-adapter" --sample-size 1
unset ACTVIEW_RUN
```

| Guide | What it covers |
| --- | --- |
| [Installation](docs/installation.md) | Python, Docker, environment checks and tests |
| [Synthesis](docs/synthesis.md) | Benchmark files, reference queries and evidence checks |
| [Training](docs/training.md) | Action-only supervision, QLoRA settings and artifacts |
| [Evaluation](docs/evaluation.md) | Loading adapters, running inference and reading predictions |

## Paper results

The paper compares Qwen3-8B systems on fixed 1,000-question subsets sampled with seed 42.
Scores are percentages. These measurements belong to the original experiments.
For example, the paper's KQA Pro experiment sampled 10,000 training questions.
The downloadable 30k adapter uses a larger pool.

| Benchmark | Paper metric | ActView |
| --- | --- | ---: |
| ComplexWebQuestions | Hits@1 | **87.5** |
| WebQSP | Hits@1 | **92.2** |
| GrailQA | Hits@1 | **91.3** |
| KQA Pro | Exact-match accuracy | **90.0** |

GrailQA uses benchmark-provided entity and class anchors. [Evaluation settings](docs/evaluation.md)

## Code map

- [Agent](tot/agent/) runs graph operations and manages the evidence shown at each step.
- [Ontology](tot/ontology/) provides catalogs for navigation. [Protocol](tot/protocol/) defines actions and evidence checks.
- [Planner](tot/planner/) compiles reference queries. [SFT](tot/sft/) executes, packages and trains on demonstrations.
- [Evaluation](tot/run.py) runs the agent on held-out questions. [Tests](tests/) cover the execution and data interfaces.

## Citation

```bibtex
@inproceedings{chen2027actview,
  title     = {{ActView}: Policy-Controlled Evidence Exposure for Knowledge Graph Agents},
  author    = {Chen, Yifeng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License and data

The original ActView code and documentation are available under the [MIT License](LICENSE).
Benchmark datasets, model weights and third-party graph resources retain their own terms.
See [data sources and attribution](docs/installation.md#data-sources-and-attribution).
