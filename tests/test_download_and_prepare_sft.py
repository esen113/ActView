from __future__ import annotations

import json
from pathlib import Path

import pytest

from tot.sft.download_and_prepare_sft import package_chat_episodes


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
        assert tokenize is False
        suffix = "|assistant" if add_generation_prompt else ""
        thinking = f"|thinking={enable_thinking}"
        return "|".join(message["content"] for message in messages) + suffix + thinking

    def __call__(self, text, **_kwargs):
        return {"input_ids": list(range(len(str(text))))}


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def _row(qid: str, state: str, action: str = '{"name":"Finish","args":{"final answer":"A"}}') -> dict:
    return {
        "qid": qid,
        "phase": "action",
        "state": state,
        "action": action,
    }


def test_clean_sft_packaging_rejects_a_complete_qid_atomically(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    output = tmp_path / "chat.jsonl"
    _write(
        source,
        [
            _row("keep", "short-a"),
            _row("drop", "short-b"),
            _row("keep", "short-c"),
            _row("drop", "x" * 300),
        ],
    )

    report = package_chat_episodes(
        [source],
        chat_path=output,
        tokenizer=_Tokenizer(),
        max_seq_len=150,
        enable_thinking=False,
    )

    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["qid"] for row in rows] == ["keep", "keep"]
    assert report["accepted_episodes"] == 1
    assert report["accepted_rows"] == 2
    assert report["rejected_episodes"] == 1
    assert report["rejection_reasons"] == {"episode_exceeds_max_seq_len": 1}
    assert report["enable_thinking"] is False
    assert report["token_contract_version"] == "actview_token_v1"
    assert output.with_suffix(".jsonl.manifest.json").is_file()


def test_packaging_fails_closed_when_an_eligible_row_has_no_qid(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    _write(source, [{"phase": "action", "state": "s", "action": "a"}])

    with pytest.raises(ValueError, match="eligible_row_missing_qid"):
        package_chat_episodes(
            [source],
            chat_path=tmp_path / "chat.jsonl",
            tokenizer=_Tokenizer(),
            max_seq_len=100,
        )


def test_skipped_thought_rows_do_not_break_action_episode_atomicity(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    output = tmp_path / "chat.jsonl"
    _write(
        source,
        [
            {"qid": "q1", "phase": "thought", "state": "s", "action": "Thought: x"},
            _row("q1", "action-state"),
        ],
    )

    report = package_chat_episodes(
        [source],
        chat_path=output,
        tokenizer=_Tokenizer(),
        max_seq_len=200,
        skip_thoughts=True,
    )

    assert report["source_rows"] == 2
    assert report["skipped_rows"] == 1
    assert report["accepted_rows"] == 1
