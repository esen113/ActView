import json
import os

import pytest

from tot.sft import generate_freebase_plan_sft as generator


def test_parallel_concurrency_is_not_forwarded_to_shard_workers():
    assert generator._strip_parallel_tokens(
        [
            "--parallel-workers=2",
            "--parallel-concurrency",
            "1",
            "--resume",
        ]
    ) == ["--resume"]


def test_known_backend_pid_death_overrides_lingering_ports(monkeypatch, tmp_path):
    lock_path = tmp_path / "virtuoso.lck"
    lock_path.write_text("VIRT_PID=123\n", encoding="utf-8")
    monkeypatch.setattr(generator, "_pid_is_alive", lambda _pid: False)
    monkeypatch.setattr(
        generator,
        "_tcp_endpoint_is_alive",
        lambda _host, port, timeout=0.5: {1111: False, 3010: False}[port],
    )

    health = generator._freebase_backend_health(
        odbc_host="localhost",
        odbc_port=1111,
        sparql_url="http://localhost:3010/sparql",
        lock_path=lock_path,
    )

    assert health["backend_pid"] == 123
    assert health["confirmed_process_died"] is True

    monkeypatch.setattr(
        generator,
        "_tcp_endpoint_is_alive",
        lambda _host, port, timeout=0.5: {1111: False, 3010: True}[port],
    )
    partial = generator._freebase_backend_health(
        odbc_host="localhost",
        odbc_port=1111,
        sparql_url="http://localhost:3010/sparql",
        lock_path=lock_path,
    )
    assert partial["confirmed_process_died"] is True
    assert (
        generator._QidArtifactCommitProtocol.backend_health_allows_promotion(partial)
        is False
    )


def test_missing_backend_pid_uses_dead_ports_as_fallback(monkeypatch, tmp_path):
    lock_path = tmp_path / "missing.lck"
    monkeypatch.setattr(generator, "_pid_is_alive", lambda _pid: None)
    monkeypatch.setattr(
        generator,
        "_tcp_endpoint_is_alive",
        lambda _host, port, timeout=0.5: {1111: False, 3010: False}[port],
    )

    dead = generator._freebase_backend_health(
        odbc_host="localhost",
        odbc_port=1111,
        sparql_url="http://localhost:3010/sparql",
        lock_path=lock_path,
    )
    assert dead["backend_pid"] is None
    assert dead["confirmed_process_died"] is True

    monkeypatch.setattr(
        generator,
        "_tcp_endpoint_is_alive",
        lambda _host, port, timeout=0.5: {1111: False, 3010: True}[port],
    )
    partial = generator._freebase_backend_health(
        odbc_host="localhost",
        odbc_port=1111,
        sparql_url="http://localhost:3010/sparql",
        lock_path=lock_path,
    )
    assert partial["confirmed_process_died"] is False


def test_live_backend_pid_with_dead_ports_is_partial_health(monkeypatch, tmp_path):
    lock_path = tmp_path / "virtuoso.lck"
    lock_path.write_text("VIRT_PID=123\n", encoding="utf-8")
    monkeypatch.setattr(generator, "_pid_is_alive", lambda _pid: True)
    monkeypatch.setattr(generator, "_tcp_endpoint_is_alive", lambda *_args, **_kwargs: False)

    health = generator._freebase_backend_health(
        odbc_host="localhost",
        odbc_port=1111,
        sparql_url="http://localhost:3010/sparql",
        lock_path=lock_path,
    )
    assert health["confirmed_process_died"] is False
    assert (
        generator._QidArtifactCommitProtocol.backend_health_allows_promotion(health)
        is False
    )


def test_backend_process_death_writes_resume_visible_exclusion(tmp_path):
    warnings_path = tmp_path / "warnings.shard0.jsonl"
    stats_path = tmp_path / "filter_stats.shard0.jsonl"
    heartbeat = {
        "status": "running",
        "pid": 456,
        "qid": "qid-risk",
        "question": "question",
        "question_template_key": "question",
        "stage": "rollout_run",
    }
    health = {
        "backend_pid": 123,
        "sql_alive": False,
        "http_alive": False,
    }

    generator._append_backend_process_died_artifacts(
        warn_path=warnings_path,
        filter_stats_path=stats_path,
        heartbeat=heartbeat,
        shard_id=0,
        incident_id="incident-1",
        health=health,
        pid=456,
    )

    warning = json.loads(warnings_path.read_text(encoding="utf-8"))
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert warning["qid"] == "qid-risk"
    assert warning["err_codes"] == ["backend_process_died"]
    assert warning["warning_steps"][0]["incident_id"] == "incident-1"
    assert stats["status"] == "excluded"
    assert stats["exclude_err_codes"] == ["backend_process_died"]
    assert stats["attribution"] == "single_active_worker"

    resume_qids, keys = generator._load_warning_resume_state(warnings_path)
    assert resume_qids == {"qid-risk"}
    assert keys == {("qid-risk", "backend_process_died")}


def test_retryable_resume_exclusions_are_removed_without_dropping_other_codes(tmp_path):
    path = tmp_path / "warnings.jsonl"
    records = [
        {
            "qid": "retry-me",
            "err_codes": ["question_timeout_hard"],
            "warning_steps": [{"err_code": "question_timeout_hard"}],
        },
        {
            "qid": "keep-me",
            "err_codes": ["backend_process_died", "question_timeout_hard"],
            "warning_steps": [
                {"err_code": "backend_process_died"},
                {"err_code": "question_timeout_hard"},
            ],
        },
    ]
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    retry_qids = generator._remove_retryable_resume_exclusions(
        path,
        retry_err_codes={"question_timeout_hard"},
    )

    remaining = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert retry_qids == {"retry-me", "keep-me"}
    assert remaining == [
        {
            "qid": "keep-me",
            "err_codes": ["backend_process_died"],
            "warning_steps": [{"err_code": "backend_process_died"}],
        }
    ]


def test_retryable_resume_exclusions_can_be_scoped_to_stale_heartbeat_qid(tmp_path):
    path = tmp_path / "warnings.jsonl"
    records = [
        {"qid": "stale-running", "err_codes": ["question_timeout_hard"]},
        {"qid": "unrelated-timeout", "err_codes": ["question_timeout_hard"]},
    ]
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    dry_run_qids = generator._remove_retryable_resume_exclusions(
        path,
        retry_err_codes={"question_timeout_hard"},
        eligible_qids={"stale-running"},
        dry_run=True,
    )
    assert dry_run_qids == {"stale-running"}
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2

    removed_qids = generator._remove_retryable_resume_exclusions(
        path,
        retry_err_codes={"question_timeout_hard"},
        eligible_qids={"stale-running"},
    )
    assert removed_qids == {"stale-running"}
    assert [
        json.loads(line)["qid"]
        for line in path.read_text(encoding="utf-8").splitlines()
    ] == ["unrelated-timeout"]


def _commit_fixture(tmp_path):
    paths = generator._QidArtifactCommitProtocol.artifact_paths(
        trajectories=tmp_path / "trajectories.jsonl",
        warnings=tmp_path / "warnings.jsonl",
        filter_stats=tmp_path / "filter_stats.jsonl",
        rejected_trajectories=tmp_path / "rejected.jsonl",
        expand_diagnostics=tmp_path / "expand.jsonl",
    )
    handles = {
        name: path.open("w", encoding="utf-8")
        for name, path in paths.items()
    }
    protocol = generator._QidArtifactCommitProtocol(
        candidate_path=tmp_path / "candidate.json",
        launch_token="launch-1",
        shard_id=0,
        artifact_paths=paths,
        artifact_handles=handles,
    )
    return protocol, paths, handles


def test_worker_publishes_baseline_then_complete_qid_offsets(tmp_path):
    protocol, paths, handles = _commit_fixture(tmp_path)
    try:
        baseline = protocol.publish_baseline()
        assert baseline["kind"] == "baseline"
        assert baseline["sequence"] == 0
        assert set(baseline["artifacts"]) == set(paths)

        for name, handle in handles.items():
            handle.write(json.dumps({"qid": "safe", "artifact": name}) + "\n")
        committed = protocol.publish_qid("safe", status="kept")
        assert committed["kind"] == "qid"
        assert committed["qid"] == "safe"
        assert committed["sequence"] == 1
        for name, entry in committed["artifacts"].items():
            assert entry["offset"] == paths[name].stat().st_size
            assert entry["st_ino"] == paths[name].stat().st_ino
    finally:
        for handle in handles.values():
            handle.close()

    sidecar = json.loads((tmp_path / "candidate.json").read_text(encoding="utf-8"))
    assert sidecar["qid"] == "safe"
    assert sidecar["worker_pid"] == os.getpid()


def test_candidate_is_promoted_only_with_exact_launch_and_healthy_pid(tmp_path):
    protocol, paths, handles = _commit_fixture(tmp_path)
    try:
        protocol.publish_baseline()
        candidate = generator._QidArtifactCommitProtocol.read_candidate(
            tmp_path / "candidate.json",
            expected_launch_token="launch-1",
            expected_worker_pid=os.getpid(),
            expected_shard_id=0,
            expected_artifact_paths=paths,
        )
        assert candidate is not None
        assert generator._QidArtifactCommitProtocol.read_candidate(
            tmp_path / "candidate.json",
            expected_launch_token="stale-launch",
            expected_worker_pid=os.getpid(),
            expected_shard_id=0,
            expected_artifact_paths=paths,
        ) is None
        healthy = {
            "confirmed_process_died": False,
            "pid_alive": True,
            "sql_alive": True,
            "http_alive": True,
        }
        promoted = generator._QidArtifactCommitProtocol.promote_candidate(
            candidate,
            health=healthy,
            previous=None,
        )
        assert promoted["sequence"] == 0
        with pytest.raises(RuntimeError, match="healthy backend"):
            generator._QidArtifactCommitProtocol.promote_candidate(
                candidate,
                health={**healthy, "pid_alive": None},
                previous=None,
            )
    finally:
        for handle in handles.values():
            handle.close()


def test_worker_baseline_ack_requires_matching_promoted_sidecar(tmp_path):
    protocol, paths, handles = _commit_fixture(tmp_path)
    try:
        baseline = protocol.publish_baseline()
        generator._atomic_write_json(tmp_path / "promoted.json", baseline)
        acknowledged = protocol.wait_for_baseline_promotion(
            tmp_path / "promoted.json",
            timeout_seconds=0.2,
        )
        assert acknowledged["kind"] == "baseline"
        assert acknowledged["sequence"] == 0
        assert set(acknowledged["artifacts"]) == set(paths)
    finally:
        for handle in handles.values():
            handle.close()


def test_rollback_uses_promoted_complete_qid_for_every_registered_artifact(tmp_path):
    protocol, paths, handles = _commit_fixture(tmp_path)
    try:
        protocol.publish_baseline()
        for name, handle in handles.items():
            handle.write(json.dumps({"qid": "safe", "artifact": name}) + "\n")
        commit = protocol.publish_qid("safe", status="kept")
    finally:
        for handle in handles.values():
            handle.close()

    safe_bytes = {name: path.read_bytes() for name, path in paths.items()}
    for path in paths.values():
        with path.open("ab") as fout:
            fout.write(b'{"qid":"inflight"}\n')

    generator._QidArtifactCommitProtocol.rollback(
        commit,
        expected_artifact_paths=paths,
    )
    assert {name: path.read_bytes() for name, path in paths.items()} == safe_bytes


def test_rollback_preflights_full_registry_before_first_truncate(tmp_path):
    protocol, paths, handles = _commit_fixture(tmp_path)
    try:
        commit = protocol.publish_baseline()
    finally:
        for handle in handles.values():
            handle.close()
    for path in paths.values():
        with path.open("ab") as fout:
            fout.write(b"uncommitted\n")
    first_path = paths[sorted(paths)[0]]
    missing_path = paths[sorted(paths)[-1]]
    missing_path.unlink()

    with pytest.raises(RuntimeError):
        generator._QidArtifactCommitProtocol.rollback(
            commit,
            expected_artifact_paths=paths,
        )
    assert first_path.read_bytes() == b"uncommitted\n"


def test_commit_registry_fails_closed_for_unknown_artifact(tmp_path):
    with pytest.raises(RuntimeError, match="unsupported"):
        generator._QidArtifactCommitProtocol._normalize_artifact_paths(
            {
                "trajectories": tmp_path / "out.jsonl",
                "warnings": tmp_path / "warn.jsonl",
                "invented_debug_stream": tmp_path / "debug.jsonl",
            }
        )
