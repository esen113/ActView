# Installation

Clone the repository with Git. Synthesis records the commit ID when validating
trajectories. A source ZIP omits that ID and fails the provenance check.

```bash
git clone https://github.com/esen113/ActView.git
cd ActView
git rev-parse HEAD
```

## Python environment

The commands below target Linux x86-64, Python 3.12 and CUDA 12.8.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.8.0 torchvision==0.23.0
python -m pip install -r requirements.txt
```

Synthesis uses the CPU and the [Qwen3-8B tokenizer](https://huggingface.co/Qwen/Qwen3-8B).
Training and model evaluation require a CUDA GPU. Set `ACTVIEW_MODEL` to a
local Qwen3-8B snapshot before sourcing the file to work offline. The default
model is `Qwen/Qwen3-8B`.

## Shared configuration

Run the following from the repository root in each new Bash session.

```bash
source .venv/bin/activate
source scripts/runtime_neutral_thinking_on_20k.env
```

The configuration retains the two most recent observations in detail and
summarizes earlier interactions. It enables the thinking chat template and
uses a 20,000-token input limit. Synthesis, training and evaluation share
the tokenizer and the same resource and category naming conventions.

Next, [choose one benchmark](synthesis.md#benchmark-inputs).

## Tests

```bash
python -m pytest -q tests
```

The full Freebase schema tests build the local catalog in memory and can
take several minutes. Tests requiring external benchmark files or a live
database may skip when those inputs are absent. To check the real KQA Pro
class catalog, set `KQAPRO_KB_PATH` to the extracted `kb.json` file. The CWQ checks use `data/CWQ/train.json` from the synthesis guide.

The database integration tests create and remove temporary RDF graphs and
tables. Only enable `TOT_TEST_VIRTUOSO=1` in a disposable test instance.
Set `FREEBASE_SQL_HOST`, `FREEBASE_SQL_PORT` and `TOT_TEST_VIRTUOSO_HTTP`
to the isolated instance and use the ODBC setup in the synthesis guide.

## Data sources and attribution

The repository includes schema files and indexes needed for tool navigation.
Download questions, graph snapshots and model weights separately.

- The Freebase resources in `tot/ontology/` derive from [Freebase](https://developers.google.com/freebase), a knowledge base developed by Metaweb and Google with community contributions. The structured data is available under [CC BY 2.5](https://creativecommons.org/licenses/by/2.5/). ActView extracts and organizes identifiers, types and property declarations for navigation.
- The KQA Pro catalog derives from the [KQA Pro release](https://github.com/shijx12/KQAPro_Baselines). Its source knowledge base is distributed by the dataset authors.
- See the [benchmark instructions](synthesis.md#benchmark-inputs) for the other original releases. Consult each distribution's terms before reuse.
