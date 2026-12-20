import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tot.agent.analytics import StageAnalytics
from tot.utils.json_io import read_json
from tot.utils.trace_retention import (
    configure_trace_retention,
    persist_analysis_artifacts,
    persist_trace_artifact,
    summarize_trace_retention_manifest,
)
import tot.utils.trace_retention as trace_retention_module


def _analytics(
    *,
    category,
    qid="q1",
    visible_witness=False,
    evaluator_mode="exact",
    evaluator_backend="local",
    strict_attestation=None,
):
    agent = SimpleNamespace(
        _qid=qid,
        question="Which entity matches?",
        finished=category == "task_success",
        stopped=False,
        score=1.0 if category == "task_success" else 0.0,
        score_eval_mode=evaluator_mode,
        score_eval_backend=evaluator_backend,
        score_error=None,
        official_strict_evaluator_attestation=strict_attestation,
        terminal_outcome=(
            {"category": category, "code": "test"} if category else None
        ),
        compiler_status="executable",
        runtime_plan_status="executable",
    )
    analytics = StageAnalytics(agent)
    if visible_witness:
        action = {
            "name": "Filter",
            "args": {"from_set": "S0", "op": "=", "value": "bad"},
        }
        analytics.llm_events = [
            {
                "index": 1,
                "phase": "action",
                "parsed_action": action,
            }
        ]
        analytics.action_events_full = [
            {
                "index": 1,
                "phase": "action",
                "action_name": "Filter",
                "action_args": action["args"],
                "success": False,
                "error_code": "invalid_literal_type",
                "observation": "ERROR: invalid literal type",
                "observation_full": "ERROR: invalid literal type",
            }
        ]
    return analytics


def _clear_retention_env(monkeypatch):
    for key in (
        "TOT_TRACE_RETENTION_POLICY",
        "TOT_TRACE_SUCCESS_SAMPLE_RATE",
        "TOT_TRACE_COMPRESSION",
        "TOT_DROP_PROXY_SUCCESSES",
    ):
        monkeypatch.delenv(key, raising=False)


def test_unknown_terminal_outcome_is_retained_fail_closed(monkeypatch):
    _clear_retention_env(monkeypatch)
    summary = _analytics(category=None).compute_trace_retention_summary()

    assert summary["keep_full_trace"] is True
    assert summary["retention_reason"] == "terminal_outcome_unverified"


def test_certified_success_compacts_but_proxy_success_is_fail_closed(
    monkeypatch,
):
    _clear_retention_env(monkeypatch)
    certified = _analytics(
        category="task_success",
        strict_attestation={"evaluable": True, "exact_match": True},
    ).compute_trace_retention_summary()
    proxy = _analytics(category="task_success").compute_trace_retention_summary()

    assert certified["keep_full_trace"] is False
    assert certified["retention_reason"] == "task_success_not_sampled"
    assert proxy["keep_full_trace"] is True
    assert proxy["retention_reason"] == "success_uncertified_pending_strict_eval"

    monkeypatch.setenv("TOT_DROP_PROXY_SUCCESSES", "1")
    dropped = _analytics(category="task_success").compute_trace_retention_summary()
    assert dropped["keep_full_trace"] is False
    assert dropped["retention_reason"] == "success_proxy_drop_explicit"


def test_runtime_exact_and_local_semantic_scores_are_only_proxies(
    monkeypatch,
):
    _clear_retention_env(monkeypatch)
    exact = _analytics(
        category="task_success", evaluator_mode="exact"
    ).compute_trace_retention_summary()
    semantic = _analytics(
        category="task_success",
        evaluator_mode="gpt4",
        evaluator_backend="local",
    ).compute_trace_retention_summary()

    assert exact["success_certification"]["certified_correct"] is False
    assert exact["success_certification"]["kind"] == "runtime_proxy"
    assert semantic["success_certification"]["certified_correct"] is False
    assert semantic["success_certification"]["kind"] == "runtime_proxy"


def test_only_explicit_official_strict_attestation_certifies_success(
    monkeypatch,
):
    _clear_retention_env(monkeypatch)
    certified = _analytics(
        category="task_success",
        evaluator_mode="exact",
        strict_attestation={
            "evaluable": True,
            "exact_match": True,
            "evaluator": "official_webqsp_set_exact",
        },
    ).compute_trace_retention_summary()
    unevaluable = _analytics(
        category="task_success",
        strict_attestation={"evaluable": False, "exact_match": True},
    ).compute_trace_retention_summary()

    assert certified["success_certification"]["certified_correct"] is True
    assert certified["success_certification"]["kind"] == "official_strict"
    assert unevaluable["success_certification"]["certified_correct"] is False


def test_config_cli_values_override_environment_and_default_to_gzip():
    env = {}
    defaults = configure_trace_retention(environ=env)
    assert defaults["policy"] == "failures"
    assert defaults["success_sample_rate"] == 0.0
    assert defaults["compression"] == "gzip"

    env["TOT_TRACE_RETENTION_POLICY"] = "all"
    env["TOT_TRACE_COMPRESSION"] = "gzip"
    explicit = configure_trace_retention(
        policy="none",
        compression="none",
        success_sample_rate=0.25,
        environ=env,
    )
    assert explicit == {
        "policy": "none",
        "success_sample_rate": 0.25,
        "compression": "none",
        "drop_proxy_successes": False,
    }


def test_compact_manifest_does_not_delete_preexisting_trace(tmp_path, monkeypatch):
    _clear_retention_env(monkeypatch)
    monkeypatch.setenv("TOT_TRACE_RETENTION_POLICY", "failures")
    monkeypatch.setenv("TOT_TRACE_SUCCESS_SAMPLE_RATE", "0")
    monkeypatch.setenv("TOT_DROP_PROXY_SUCCESSES", "1")
    monkeypatch.setenv("TOT_TRACE_COMPRESSION", "none")
    analytics = _analytics(category="task_success")
    trace_path = tmp_path / "q1_trace.json"
    trace_path.write_text('{"legacy":true}', encoding="utf-8")
    manifest_path = tmp_path / "trace_retention_manifest.jsonl"

    record = persist_trace_artifact(
        analytics=analytics,
        trace_path=trace_path,
        manifest_path=manifest_path,
    )

    assert trace_path.read_text(encoding="utf-8") == '{"legacy":true}'
    assert record["artifact"]["full_trace_written"] is False
    assert record["artifact"]["preexisting_trace_path"] == str(trace_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["summary"]["qid"] == "q1"
    assert "llm_events" not in manifest
    assert summarize_trace_retention_manifest(manifest_path)["compact_only"] == 1


def test_selected_full_trace_is_gzipped_and_carries_exact_decision(
    tmp_path, monkeypatch
):
    _clear_retention_env(monkeypatch)
    monkeypatch.setenv("TOT_TRACE_RETENTION_POLICY", "failures")
    monkeypatch.setenv("TOT_TRACE_COMPRESSION", "gzip")
    analytics = _analytics(category="task_failure", visible_witness=True)
    manifest_path = tmp_path / "trace_retention_manifest.jsonl"

    record = persist_trace_artifact(
        analytics=analytics,
        trace_path=tmp_path / "q1_trace.json",
        manifest_path=manifest_path,
    )

    artifact_path = Path(record["artifact"]["full_trace_path"])
    assert artifact_path.suffix == ".gz"
    trace = read_json(artifact_path)
    assert trace["trace_retention"] == record["trace_retention"]
    assert trace["trace_retention"]["retention_reason"] == "terminal_failure"


def test_failed_atomic_replace_leaves_no_trace_or_misleading_manifest(
    tmp_path, monkeypatch
):
    _clear_retention_env(monkeypatch)
    monkeypatch.setenv("TOT_TRACE_RETENTION_POLICY", "failures")
    monkeypatch.setenv("TOT_TRACE_COMPRESSION", "gzip")
    analytics = _analytics(category="task_failure", visible_witness=True)
    trace_path = tmp_path / "q1_trace.json"
    manifest_path = tmp_path / "trace_retention_manifest.jsonl"

    def fail_replace(_source, _target):
        raise OSError("injected replace failure")

    monkeypatch.setattr(trace_retention_module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="injected replace failure"):
        persist_trace_artifact(
            analytics=analytics,
            trace_path=trace_path,
            manifest_path=manifest_path,
        )

    assert not trace_path.exists()
    assert not Path(str(trace_path) + ".gz").exists()
    assert not manifest_path.exists()
    assert not list(tmp_path.glob(".*.tmp.*"))


def test_skip_redundant_text_logs_keeps_analysis_json_without_rendering(tmp_path):
    class MustNotRender:
        def render_text(self, **_kwargs):
            raise AssertionError("render_text must not run when text logs are skipped")

    result = persist_analysis_artifacts(
        log_dir=tmp_path,
        qid="q1",
        analysis={"summary": {"qid": "q1"}},
        analytics=MustNotRender(),
        question="question",
        skip_redundant_text_logs=True,
    )

    assert (tmp_path / "q1_analysis.json").is_file()
    assert not (tmp_path / "q1_analysis.txt").exists()
    assert result["analysis_text_skipped"] is True


def test_analysis_text_is_written_when_redundant_logs_are_enabled(tmp_path):
    class Renderer:
        def render_text(self, *, question):
            return f"rendered: {question}"

    result = persist_analysis_artifacts(
        log_dir=tmp_path,
        qid="q2",
        analysis={"summary": {"qid": "q2"}},
        analytics=Renderer(),
        question="question",
        skip_redundant_text_logs=False,
    )

    assert (tmp_path / "q2_analysis.json").is_file()
    assert (tmp_path / "q2_analysis.txt").read_text(encoding="utf-8") == "rendered: question"
    assert result["analysis_text_skipped"] is False
