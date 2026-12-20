# ActView

**Policy-Controlled Evidence Exposure for Knowledge Graph Agents**

[Yifeng Chen](mailto:chenyf08@bu.edu) · AAAI 2027

[Abstract & citation](https://esen113.github.io/ActView/#paper) · [Project page](https://esen113.github.io/ActView/) · [Interactive demo](https://esen113.github.io/ActView/#demo) · [Models](#pretrained-models) · [Release](https://github.com/esen113/ActView/releases/tag/v1.0.0) · [MIT license](LICENSE)

ActView lets a language model choose which graph relations to inspect while the query engine computes over complete results.

![A CWQ example showing how the agent expands a category, selects a relation and queries all matching entities.](docs/assets/actview-case-study.svg)

**[Step through a real query →](https://esen113.github.io/ActView/#demo)**

The agent starts with 16,960 entities. Watch it uncover a website field, identify
a film and check its running time. Switch between the steps and the graph to see
which facts each tool call reveals.

[![Animated replay of a KQA Pro validation question with actions, disclosed facts and the final comparison.](docs/assets/actview-demo.gif)](https://esen113.github.io/ActView/#demo)

## News

- **December 2026** · [ActView v1.0.0](https://github.com/esen113/ActView/releases/tag/v1.0.0) includes three Qwen3-8B adapters, a browser replay and an editable local knowledge graph.
- **AAAI 2027** · ActView has been accepted. Read the [abstract](https://esen113.github.io/ActView/#paper) or copy the [citation](#citation).

## Main results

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

GrailQA uses benchmark-provided entity and class anchors. [Reproduction and scoring](docs/reproduction.md)

## Quick start

### Replay a validation run

With Git, Bash and Python 3, run the interactive recording without a model or GPU.

```bash
git clone https://github.com/esen113/ActView.git
cd ActView
./actview demo --step
```

Press Enter to reveal each observation. Omit `--step` for the full run. The
[recording](docs/assets/kqapro-example.json) pairs actions with selected evidence
from [KQA Pro](https://github.com/shijx12/KQAPro_Baselines) by Shulin Cao et al.
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

### Query a tiny graph on your CPU

After [installing the small CPU environment](docs/installation.md#tiny-graph-on-cpu),
run the real graph tools with a scripted sequence of six actions.

```bash
./actview demo --mini --step
```

The agent filters films by duration, expands a category, follows the director
relation and returns **Mira Lee**. [Edit the graph and rerun](docs/installation.md#tiny-graph-on-cpu)
to see the answer change. No Freebase server or model download is required.

### Run the trained agent

For live model inference, begin with [one KQA Pro question](#evaluation).
See [hardware](docs/hardware.md) and [installation](docs/installation.md) for
GPU and Docker options. For CWQ, WebQSP or GrailQA, see [Freebase](docs/freebase.md).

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

## Training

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

## Evaluation

[Install the environment](docs/installation.md) and start with [KQA Pro](docs/synthesis.md#kqa-pro). It runs on a local JSON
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

## Guides

| Guide | What it covers |
| --- | --- |
| [Hardware](docs/hardware.md) | GPU, memory and disk planning |
| [Freebase](docs/freebase.md) | Snapshot, Virtuoso import and connectivity checks |
| [Reproduction](docs/reproduction.md) | Evaluation protocol and checkpoint differences |
| [Troubleshooting](docs/troubleshooting.md) | Problems with downloads, setup and evaluation |
| [Installation](docs/installation.md) | Python, Docker, environment checks and tests |
| [Synthesis](docs/synthesis.md) | Benchmark files, reference queries and evidence checks |
| [Training](docs/training.md) | Action-only supervision, QLoRA settings and artifacts |
| [Evaluation](docs/evaluation.md) | Loading adapters, running inference and reading predictions |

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
