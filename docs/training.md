# Train a Qwen3-8B adapter

Run this step after [synthesis and chat conversion](synthesis.md) in the
same shell. For a new session, load the [shared configuration](installation.md#shared-configuration)
and set `ACTVIEW_RUN` to the directory containing `train.action_only.chat.jsonl`.

The training objective covers the target action tokens. The input contains
the evidence the agent saw before that action. The converter uses the
thinking-enabled chat template and skips standalone thought targets.

## Four-GPU training

This recipe initializes a fresh rank-96 LoRA on the 4-bit base model.
Training uses one epoch, a per-GPU batch size of one, and twelve gradient
accumulation steps.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun --standalone --nproc_per_node=4 \
  -m tot.sft.train_qlora_sft \
  --model "$ACTVIEW_MODEL" \
  --data "$ACTVIEW_RUN/train.action_only.chat.jsonl" \
  --out "$ACTVIEW_RUN/adapter" \
  --epochs 1 \
  --batch 1 \
  --grad_accum 12 \
  --max_seq_len 20000 \
  --thinking_mode on \
  --seed 42 \
  --lr 1e-4 \
  --lora_r 96 \
  --lora_alpha 384
```

The output directory contains the adapter weights and a `data_manifest.json`
with the training input and tokenizer identity. Keep it with the synthesis
and conversion manifests to identify the recipe used for the adapter.

## One-step check

Use a separate output directory for this single-GPU check. A successful run
writes `adapter_config.json`, adapter weights and `data_manifest.json`.

```bash
CUDA_VISIBLE_DEVICES=0 python -m tot.sft.train_qlora_sft \
  --model "$ACTVIEW_MODEL" --data "$ACTVIEW_RUN/train.action_only.chat.jsonl" \
  --out "$ACTVIEW_RUN/check-adapter" --max_steps 1 --batch 1 --grad_accum 1 \
  --max_seq_len 20000 --thinking_mode on --seed 42 --lr 1e-4 \
  --lora_r 96 --lora_alpha 384
```

Next, [evaluate the adapter](evaluation.md).
