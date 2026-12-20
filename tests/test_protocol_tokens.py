from tot.protocol.tokens import token_contract


class _Tokenizer:
    eos_token_id = 99

    def __init__(self):
        self.last_thinking = None

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=None,
    ):
        self.last_thinking = enable_thinking
        suffix = "<assistant>" if add_generation_prompt else ""
        think = "<think>" if enable_thinking else ""
        text = "".join(f"<{row['role']}>{row['content']}" for row in messages)
        return f"{text}{think}{suffix}"

    def __call__(self, text, *, add_special_tokens=False, return_attention_mask=False):
        return {"input_ids": [ord(char) % 97 for char in str(text)]}


class _LegacyTokenizer(_Tokenizer):
    def apply_chat_template(
        self,
        messages,
        *,
        tokenize=False,
        add_generation_prompt=True,
    ):
        return super().apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
        )


def test_runtime_and_training_chat_count_share_one_template_contract():
    tokenizer = _Tokenizer()
    messages = [{"role": "user", "content": "hello"}]

    ids = token_contract.chat_prompt_ids(
        tokenizer,
        messages,
        enable_thinking=True,
    )
    rendered = token_contract.render_chat_prompt(
        tokenizer,
        messages,
        enable_thinking=True,
    )

    assert len(ids) == len(token_contract.encode_text(tokenizer, rendered))
    assert tokenizer.last_thinking is True


def test_enable_thinking_falls_back_for_legacy_template():
    ids = token_contract.chat_prompt_ids(
        _LegacyTokenizer(),
        [{"role": "user", "content": "hello"}],
        enable_thinking=True,
    )

    assert ids


def test_budget_uses_smallest_real_context_and_generation_reserve():
    budget = token_contract.budget(
        model_context_limit=40_960,
        wrapper_context_limit=65_536,
        clip_limit=60_000,
        max_new_tokens=2_000,
    )

    assert budget.context_limit == 40_960
    assert budget.generation_reserve == 2_128
    assert budget.prompt_limit == 38_832


def test_answer_encoding_appends_one_eos():
    tokenizer = _Tokenizer()

    class _EndsWithEos(_Tokenizer):
        def __call__(self, text, *, add_special_tokens=False, return_attention_mask=False):
            return {"input_ids": [1, self.eos_token_id]}

    ids = token_contract.answer_ids(tokenizer, "answer")
    already_eos = token_contract.answer_ids(_EndsWithEos(), "answer")

    assert ids[-1] == tokenizer.eos_token_id
    assert ids.count(tokenizer.eos_token_id) == 1
    assert already_eos[-1] == tokenizer.eos_token_id


def test_head_tail_clipping_is_stable():
    assert token_contract.clip_head_tail(
        list(range(10)),
        limit=6,
        head_tokens=2,
    ) == [0, 1, 6, 7, 8, 9]
    assert token_contract.clip_window(
        10,
        limit=6,
        head_tokens=2,
    ) == (2, 4)


def test_training_example_uses_shared_prompt_and_answer_contract():
    tokenizer = _Tokenizer()
    conversations = [
        {"from": "system", "value": "system"},
        {"from": "user", "value": "state"},
        {"from": "assistant", "value": "action"},
    ]

    prompt_ids, answer_ids = token_contract.training_example_ids(
        tokenizer,
        conversations,
    )

    assert token_contract.training_example_length(tokenizer, conversations) == (
        len(prompt_ids) + len(answer_ids)
    )
    assert answer_ids[-1] == tokenizer.eos_token_id


def test_episode_admission_is_atomic():
    accepted = token_contract.admit_episode([10, 20, 30], max_seq_len=30)
    rejected = token_contract.admit_episode([10, 31, 20], max_seq_len=30)

    assert accepted.accepted is True
    assert accepted.row_lengths == (10, 20, 30)
    assert rejected.accepted is False
    assert rejected.reason == "episode_exceeds_max_seq_len"
    assert rejected.row_lengths == (10, 31, 20)


def test_raw_record_and_chat_record_share_the_same_training_length():
    tokenizer = _Tokenizer()
    raw = {
        "qid": "q1",
        "state": "visible state",
        "action": '{"name":"Finish","args":{"final answer":"A"}}',
    }
    conversations = token_contract.training_conversations_from_record(raw)

    assert token_contract.training_record_length(tokenizer, raw) == (
        token_contract.training_example_length(tokenizer, conversations)
    )


def test_training_record_episode_admission_rejects_the_complete_qid():
    tokenizer = _Tokenizer()
    records = [
        {"state": "short", "action": "a"},
        {"state": "x" * 300, "action": "b"},
        {"state": "short-again", "action": "c"},
    ]

    admission = token_contract.admit_training_records(
        tokenizer,
        records,
        max_seq_len=150,
        enable_thinking=False,
    )

    assert admission.accepted is False
    assert admission.reason == "episode_exceeds_max_seq_len"
    assert len(admission.row_lengths) == 3


def test_tokenizer_identity_digest_is_stable():
    tokenizer = _Tokenizer()

    assert token_contract.tokenizer_digest(tokenizer) == (
        token_contract.tokenizer_digest(tokenizer)
    )


class _CountedTokenizer(_Tokenizer):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return super().__call__(*args, **kwargs)


def test_exact_chat_encoding_reused_across_runtime_and_training_without_aliases():
    tok = _CountedTokenizer()
    messages = [{"role": "user", "content": "state"}]
    expected = token_contract.chat_prompt_ids(tok, messages, enable_thinking=True)
    result = token_contract.chat_prompt_ids(tok, messages, enable_thinking=True)
    result.clear()
    assert token_contract.chat_prompt_ids(tok, messages, enable_thinking=True) == expected
    assert tok.calls == 1
    conversation = [{"from": "user", "value": "state"}, {"from": "assistant", "value": "A"}]
    prompt, _answer = token_contract.training_example_ids(tok, conversation, enable_thinking=True)
    assert prompt == expected
    assert tok.calls == 2  # The assistant answer is a distinct encoding.


def test_chat_encoding_separates_role_content_template_and_thinking():
    tok = _CountedTokenizer()
    original = [{"role": "user", "content": "state"}]
    for messages, thinking, generation in (
        (original, True, True),
        (original, False, True),
        (original, False, False),
        ([{"role": "system", "content": "state"}], False, False),
        ([{"role": "system", "content": "other"}], False, False),
    ):
        result = token_contract.chat_prompt_ids(tok, messages, enable_thinking=thinking,
                                               add_generation_prompt=generation)
        assert result == [ord(c) % 97 for c in token_contract.render_chat_prompt(
            tok, messages, enable_thinking=thinking, add_generation_prompt=generation)]
    assert tok.calls == 5
    tok.chat_template = "changed"
    token_contract.chat_prompt_ids(tok, original, enable_thinking=True)
    assert tok.calls == 6
    token_contract.invalidate_tokenizer_cache(tok)
    token_contract.chat_prompt_ids(tok, original, enable_thinking=True)
    assert tok.calls == 7


def test_chat_cache_is_bounded_and_does_not_own_tokenizer(monkeypatch):
    import gc
    import weakref
    from tot.protocol.tokens import _ChatEncodingCache
    monkeypatch.setattr(_ChatEncodingCache, "max_entries", 2)
    tok = _CountedTokenizer()
    for text in ("first", "second", "third", "first"):
        token_contract.chat_prompt_ids(tok, [{"role": "user", "content": text}])
    assert tok.calls == 4
    cache = token_contract._chat_encoding_cache(tok)
    assert len(cache.entries) == 2 and cache.bytes <= cache.max_bytes
    ref = weakref.ref(tok)
    del tok
    gc.collect()
    assert ref() is None
