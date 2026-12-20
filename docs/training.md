# Train an ActView adapter

[Install the environment](installation.md) and use a CUDA GPU. Each run creates
a fresh LoRA on [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B). The training objective
covers only the assistant's next-action tokens. The user input contains the evidence
available at decision time. The chat template enables thinking and the exporter
omits separate Thought targets.

## Train on locally generated examples

After [synthesis](synthesis.md), keep the same dataset and run directory.
The trainer reads `$ACTVIEW_RUN/train.action_only.chat.jsonl`.
Allow space for the loader's Arrow cache and the trainer's checkpoints.

```bash
./actview check CWQ --stage train
CUDA_VISIBLE_DEVICES=0,1,2,3 ./actview train CWQ --gpus 4
```

For a one-step check on a single GPU, use a small cohort. This runs the real
training loop, with one update and no gradient accumulation across batches.

```bash
export ACTVIEW_RUN="$PWD/outputs/kqa-check"
./actview synthesize KQAPro --limit 4
./actview train KQAPro --max-steps 1
./actview eval KQAPro --adapter "$ACTVIEW_RUN/check-adapter" --sample-size 1
unset ACTVIEW_RUN
```

## Recipe

| Setting | Default |
| --- | --- |
| Base | Qwen3-8B, loaded in 4 bits |
| LoRA rank / alpha | 96 / 384 |
| Epochs | 1, override with `--epochs` |
| Batch per GPU / gradient accumulation | 1 / 12 |
| GPUs | 1, select four with `--gpus 4` |
| Learning rate / maximum sequence length | 0.0001 / 20,000 tokens |
| Seed | 42 |

The four-GPU recipe uses 48 examples per optimizer update. A single GPU uses 12.
Inspect the exact invocation with `./actview train CWQ --gpus 4 --dry-run`.

The adapter and `data_manifest.json` go to `$ACTVIEW_RUN/adapter/`, or to
`check-adapter/` for a step-limited run. The default run directory is
`outputs/actview-<dataset>`. Use a new directory for another experiment.
Continue with [evaluation](evaluation.md).
