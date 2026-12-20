from types import SimpleNamespace

import pytest

from tot.sft import generate_freebase_plan_sft as generator


@pytest.mark.parametrize("total,selected", [
    (4, {"q0", "q1"}), (4, {"q3", "q8"}), (4, {"missing"}),
    (12, {"q9"}), (1, {"q1"}), (4, set()),
])
def test_pruning_preserves_original_shard_ids_order_and_selected_questions(monkeypatch, tmp_path, total, selected):
    samples = [SimpleNamespace(qid=f"q{i}") for i in range(10)]
    calls = []
    def loader(path, name, *, backend):
        calls.append((path, name, backend))
        return SimpleNamespace(items=samples)
    monkeypatch.setattr(generator, "_load_dataset", loader)
    launched = generator._coordinator_shard_ids(data_dir=tmp_path, dataset_name="fixture",
        backend="fixture_backend", total=total, only_qids=selected)
    shards = generator._split_samples(samples, total)
    expected = [(index, item.qid) for index, shard in enumerate(shards) for item in shard
                if generator._qid_selected(item.qid, selected)]
    actual = [(index, item.qid) for index in launched for item in shards[index]
              if generator._qid_selected(item.qid, selected)]
    assert actual == expected
    assert calls == ([(str(tmp_path), "fixture", "fixture_backend")] if selected else [])
    if selected:
        assert all(any(generator._qid_selected(item.qid, selected) for item in shards[index]) for index in launched)
    else:
        assert launched == list(range(total))


def test_allowlist_owner_preserves_empty_file_and_exact_qid_semantics(tmp_path):
    path = tmp_path / "only.txt"
    path.write_text(" \nq1\n q1 \n q9 \n")
    assert generator._load_qid_allowlist(path) == {"q1", "q9"}
    assert not generator._qid_selected(" q1", {"q1"})
    path.write_text("\n")
    assert generator._load_qid_allowlist(path) == set()
    assert generator._qid_selected("q1", generator._load_qid_allowlist(path))
    assert generator._load_qid_allowlist(None) == set()
    with pytest.raises(FileNotFoundError, match="Only-list not found"):
        generator._load_qid_allowlist(tmp_path / "missing")


def test_pruning_does_not_reassign_even_when_limits_or_resume_will_skip_work(monkeypatch, tmp_path):
    samples = [SimpleNamespace(qid=f"q{i}") for i in range(8)]
    monkeypatch.setattr(generator, "_load_dataset", lambda *a, **k: SimpleNamespace(items=samples))
    assert generator._coordinator_shard_ids(data_dir=tmp_path, dataset_name="fixture",
        backend="fixture", total=4, only_qids={"q6"}) == [3]
    # The coordinator deliberately does not inspect or modify old artifacts.
    assert list(tmp_path.iterdir()) == []
    assert generator._coordinator_shard_ids(data_dir=tmp_path, dataset_name="fixture",
        backend="fixture", total=4, only_qids={"q6"}, existing_shard_ids={1}) == [1, 3]


@pytest.mark.parametrize("stale", [False, True])
def test_real_coordinator_launches_only_needed_or_existing_shards(monkeypatch, tmp_path, stale):
    import json
    import sys

    data_dir = tmp_path / "input"
    data_dir.mkdir()
    (data_dir / "train.jsonl").write_text("".join(
        json.dumps({"qid": f"q{i}", "question": "fixture", "answer": []}) + "\n" for i in range(8)))
    only = tmp_path / "only.txt"
    only.write_text("q6\n")
    output = tmp_path / "output" / "trajectories.jsonl"
    output.parent.mkdir()
    if stale:
        generator._derive_shard_file(output, 1).write_text("stale\n")
    launched = []
    class Worker:
        def __init__(self, command, *, env):
            self.pid = 12345
            self.index = int(next(arg.split("=", 1)[1] for arg in command if arg.startswith("--parallel-index=")))
            launched.append(self.index)
            # Stand in only for a worker's output; no agent/backend is built.
            generator._derive_shard_file(output, self.index).write_text("")
        def poll(self):
            return 0
    monkeypatch.setattr(generator.subprocess, "Popen", Worker)
    monkeypatch.setattr(generator.time, "sleep", lambda _: None)
    monkeypatch.setattr(generator, "build_run_manifest", lambda **_: {})
    monkeypatch.delenv("TOT_SFT_VALIDATION_MANIFEST_PATH", raising=False)
    monkeypatch.setattr(sys, "argv", ["generate", "--dataset-name", "CWQ", "--data-dir", str(data_dir),
        "--output", str(output), "--only-qids-file", str(only), "--parallel-workers", "4",
        "--parallel-concurrency", "1", "--llm_backend", "constant"])
    generator.main()
    assert launched == ([1, 3] if stale else [3])
    assert output.read_text() == ""
