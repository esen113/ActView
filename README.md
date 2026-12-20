# ActView

**ActView: Policy-Controlled Evidence Exposure for Knowledge Graph Agents**

[Yifeng Chen](mailto:chenyf08@bu.edu) · AAAI 2027

ActView lets a language-model agent reveal knowledge-graph relations and fields
as it needs them, while graph operations run over complete intermediate
results. The same execution interface turns benchmark reference queries into
supervised examples of which evidence to request and how to use it.

## How it works

![A real CWQ trajectory in which the agent expands the Location branch, selects the commercial emissions relation, and identifies Jefferson County.](docs/assets/actview-case-study.svg)

In this CWQ example, the agent retrieves five regions that contain Littleton.
The emissions relation becomes visible after the agent opens the **Location**
branch with `Expand`. The backend filters the full set by the requested
emissions value and traces the matching record back to **Jefferson County**.


## Reproduce ActView

Start with **KQA Pro** for a local run. It uses a JSON knowledge base.
CWQ, WebQSP and GrailQA use Freebase through Virtuoso.

| Step | What you do | Main output |
| --- | --- | --- |
| [1. Install](docs/installation.md) | Clone this repository, install dependencies and select the Qwen tokenizer. | A shared runtime configuration |
| [2. Synthesize](docs/synthesis.md) | Execute reference programs, check answers and export one chat example per action. | `train.action_only.chat.jsonl` |
| [3. Train](docs/training.md) | Fine-tune Qwen3-8B with a rank-96 adapter. | `adapter/` |
| [4. Evaluate](docs/evaluation.md) | Run the adapter on a held-out split with the same evidence settings. | `predictions.jsonl` and tool traces |

For a short check, set `ACTVIEW_LIMIT=4` before synthesis and give the run
its own output directory. Set it to `0` for the full training split. The
guides use Bash and share variables across steps.

## Code map

- `tot/agent/` implements graph operations, the evidence shown at each step and the agent loop.
- `tot/ontology/` holds the catalogs and schema files used by the graph providers.
- `tot/protocol/` defines valid actions, available evidence and answer checks.
- `tot/planner/` compiles benchmark queries. `tot/sft/` executes, packages and trains on the demonstrations.
- `tot/run.py` runs evaluation. `scripts/` contains the shared configuration and index builders.
- `tests/` covers the public execution, data and model interfaces. See [running the tests](docs/installation.md#tests).

## License and data

The original ActView code and documentation are available under the
[MIT License](LICENSE). The benchmark datasets, model weights and third-party
graph resources retain their own terms. See [data sources and attribution](docs/installation.md#data-sources-and-attribution).
