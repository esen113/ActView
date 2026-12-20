from tot.sft.generate_freebase_plan_sft import (
    _compact_token_admission,
    _rollout_token_admission,
)


class _Tokenizer:
    name_or_path = "fake/qwen"
    vocab_size = 100
    eos_token_id = 1
    pad_token_id = 0
    chat_template = "fake-template"

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=None,
    ):
        suffix = "|assistant" if add_generation_prompt else ""
        return "|".join(message["content"] for message in messages) + suffix

    def __call__(self, text, **_kwargs):
        return {"input_ids": list(range(len(str(text))))}


def test_generator_token_admission_is_whole_episode_and_bounded_on_rows():
    tokenizer = _Tokenizer()
    identity = {
        "class": "_Tokenizer",
        "name_or_path": "fake/qwen",
    }
    records = [
        {"qid": "q1", "state": "short", "action": "a"},
        {"qid": "q1", "state": "x" * 300, "action": "b"},
    ]

    payload = _rollout_token_admission(
        records,
        tokenizer=tokenizer,
        max_seq_len=150,
        system_text="",
        enable_thinking=False,
        tokenizer_identity=identity,
        tokenizer_digest="digest",
    )
    compact = _compact_token_admission(payload)

    assert payload["accepted"] is False
    assert payload["reason"] == "episode_exceeds_max_seq_len"
    assert payload["eligible_record_count"] == 2
    assert len(payload["row_lengths"]) == 2
    assert "row_lengths" not in compact
    assert compact["row_lengths_sha256"] == payload["row_lengths_sha256"]
