# Installation

Clone the repository with Git. Synthesis records the commit ID when validating
trajectories. A source ZIP omits that ID and fails the provenance check.

```bash
git clone https://github.com/esen113/ActView.git
cd ActView
git rev-parse HEAD
```

## Tiny graph on CPU

The recorded example works with just Python 3 and Bash. The live film graph
uses the regular graph executor with scripted actions. It needs a few Python
packages, no GPU, downloaded model or database service. From the clone on
Linux with Python 3.12, install the subset of the main requirements used by
this demo. If you have the full environment, skip straight to the last line.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
grep -E '^(numpy|inflect|langchain|requests)[=>]' requirements.txt | python -m pip install -r /dev/stdin
./actview demo --mini --step
```

The [fictional film graph](assets/mini-kb.json) has 27 entities. Filtering by
duration finds *The Last Tram*. Its 21 relations start as four categories.
Opening **Professional and Academic Relationships** exposes the director field.
The executor follows that edge and reads the name. To try a counterfactual,
change a credit on a copy of the graph.

```bash
mkdir -p outputs
sed 's/Mira Lee/Ren Vale/' docs/assets/mini-kb.json > outputs/edited-film.json
./actview demo --mini outputs/edited-film.json
```

The final answer changes from `Mira Lee` to `Ren Vale`. The action sequence is
fixed for this example, and the tool responses are computed on each run.
For a model that chooses its own actions, use the full installation below.

## Python environment

The commands below target Linux x86-64, Python 3.12 and CUDA 12.8.
Review [hardware requirements](hardware.md) and [troubleshooting](troubleshooting.md).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.8.0 torchvision==0.23.0
python -m pip install -r requirements.txt
```

Synthesis uses the CPU and the [Qwen3-8B tokenizer](https://huggingface.co/Qwen/Qwen3-8B).
Training and model evaluation require a CUDA GPU.

## Environment checks

Run commands from the clone. The `actview` launcher loads the shared settings for each command.

```bash
./actview check
./actview check KQAPro --stage synthesize
./actview check KQAPro --stage eval
./actview check CWQ --stage train
```

These checks target the full environment. The first check inspects package versions and reports the CUDA device count.
The stage checks also look for the relevant benchmark files or locally generated
training examples, a GPU for training or
evaluation, and ODBC support for a Freebase graph. They run offline. A successful
check does not establish remote database connectivity or GPU memory capacity.

For a machine without a GPU, run `./actview demo` or synthesize training examples.
For a local or offline model, set `ACTVIEW_MODEL` to a full Qwen3-8B snapshot.
The default is `Qwen/Qwen3-8B`. The launcher uses the base tokenizer with thinking
enabled and a 20,000-token input limit.

## Docker

Build on Linux x86-64. The image contains PyTorch for CUDA 12.8 and the Virtuoso
ODBC client. The demo works on CPU. Live inference and training require a compatible
NVIDIA driver and the NVIDIA Container Toolkit on the host.

```bash
docker build -t actview .
docker run --rm actview demo
docker run --rm --network none actview demo --mini
docker run --rm --gpus all actview check
```

To reuse a local image with the same PyTorch, CUDA, Ubuntu and Python versions,
pass `--build-arg PYTORCH_IMAGE=<image>` to `docker build`.

For live KQA Pro inference, [prepare the files](synthesis.md#kqa-pro) on the host.
This Bash example mounts the Git checkout and stores downloads and outputs outside
the container. It runs under your user ID.

```bash
mkdir -p outputs "$HOME/.cache/actview"
docker_args=(
  --rm --gpus all --shm-size=4g --user "$(id -u):$(id -g)"
  -e HOME=/tmp -e HF_HOME=/hf
  -v "$PWD:/opt/actview:ro"
  -v "$PWD/outputs:/opt/actview/outputs"
  -v "$HOME/.cache/actview:/hf"
)
docker run "${docker_args[@]}" actview check KQAPro --stage eval
docker run "${docker_args[@]}" actview eval KQAPro --pretrained --sample-size 1
```

Synthesis needs the mounted checkout so that its provenance check can read the Git
commit. To use a local Virtuoso on Linux, add `--network host`, pass the
[Freebase variables](synthesis.md#freebase) with `-e` and mount the snapshot
read-only at `FREEBASE_SNAPSHOT_PATH` when synthesizing. Avoid including secrets
in the image or command history.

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
- The [browser recording](assets/cwq-example.json) pairs one [ComplexWebQuestions](https://github.com/alontalmor/WebAsKB) development question by Alon Talmor and Jonathan Berant with selected Freebase evidence and ActView actions.
- The KQA Pro catalog and [terminal recording](assets/kqapro-example.json) adapt [KQA Pro](https://github.com/shijx12/KQAPro_Baselines) by Shulin Cao et al. They retain the [CC BY-SA 4.0 license](https://creativecommons.org/licenses/by-sa/4.0/). ActView groups fields into categories and records selected actions and observations.
- See the [benchmark instructions](synthesis.md#benchmark-inputs) for the other original releases. Consult each distribution's terms before reuse.
