"""Offline checks for the public entry point and the release inventory."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from scripts import actview


def cli(tmp_path, *args, success=True):
    env = {k: v for k, v in os.environ.items() if not k.startswith("ACTVIEW_")}
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    env.update(ACTVIEW_RUN=str(tmp_path / "run with spaces"), ACTVIEW_DATA_DIR=str(tmp_path),
               HF_HUB_OFFLINE="1", FREEBASE_SPARQL_URL="http://example.invalid/private")
    result = subprocess.run([str(actview.ROOT / "actview"), *args], text=True,
                            capture_output=True, cwd=tmp_path, env=env)
    assert (result.returncode == 0) is success, result.stdout + result.stderr
    return result.stdout + result.stderr


def test_demo_is_offline_and_shows_the_disclosure_order(tmp_path):
    text = cli(tmp_path, "demo")
    assert "recorded" in text
    assert text.index("Digital Resources and URLs") < text.index("attr:official website") < text.index("MatchFact")
    assert text.index("146") < text.index("Compare") < text.index("Finish: no")
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("dataset", ["CWQ", "KQAPro", "WebQSP", "GrailQA"])
def test_synthesis_and_evaluation_select_matching_interfaces(tmp_path, dataset):
    synth = cli(tmp_path, "synthesize", dataset, "--limit", "4", "--dry-run")
    evaluate = cli(tmp_path, "eval", dataset, "--adapter", "/models/model", "--dry-run")
    first = synth.splitlines()[0]
    assert first == evaluate.splitlines()[0]
    assert ("provided_roots_v1" in first) == (dataset == "GrailQA")
    assert ("linear_window_v1" in first) == (dataset in ("CWQ", "WebQSP"))
    backend = "kqapro" if dataset == "KQAPro" else "freebase_sparql"
    assert f"--kg-backend {backend}" in synth
    assert f"--kg_backend {backend}" in evaluate
    assert "--limit 4" in synth and "--hide-plan-in-prompt" in synth
    assert "--sample_seed 42" in evaluate and "--max_steps 200" in evaluate
    assert "example.invalid" not in synth + evaluate
    assert not any(tmp_path.iterdir())


def test_training_variants_do_not_share_outputs(tmp_path):
    smoke = cli(tmp_path, "train", "CWQ", "--max-steps", "1", "--dry-run")
    assert "--grad_accum 1 " in smoke and "check-adapter" in smoke
    assert "train.action_only.chat.jsonl" in smoke
    full = cli(tmp_path, "train", "CWQ", "--gpus", "4", "--dry-run")
    assert "--nproc_per_node 4" in full and "--grad_accum 12" in full
    assert "--lora_r 96 --lora_alpha 384" in full and "--epochs 1" in full
    assert "train.action_only.chat.jsonl" in full and "--init_lora" not in full
    assert not any(tmp_path.iterdir())


def test_preflight_explains_missing_inputs(tmp_path):
    err = cli(tmp_path, "eval", "KQAPro", "--pretrained", success=False)
    assert "val.json" in err and "kb.json" in err
    assert "No published release" in cli(tmp_path, "fetch", "GrailQA", success=False)
    assert not any(tmp_path.iterdir())


def test_training_requires_local_synthesis(tmp_path):
    err = cli(tmp_path, "train", "CWQ", success=False)
    assert "train.action_only.chat.jsonl" in err and "./actview synthesize CWQ" in err
    assert not any(tmp_path.iterdir())


def test_fetch_verifies_cached_content(tmp_path, monkeypatch):
    content = b"fixture"
    spec = {"revision": "v1", "files": {"adapter_config.json": hashlib.sha256(content).hexdigest()}}
    monkeypatch.setattr(actview, "release", lambda _: {"model": spec})
    directory = actview.fetch("test", tmp_path, dry=True)
    directory.mkdir(parents=True)
    path = directory / "adapter_config.json"
    path.write_bytes(content)
    assert actview.fetch("test", tmp_path) == directory
    path.write_bytes(b"corrupt")
    with pytest.raises(SystemExit, match="Checksum mismatch"):
        actview.fetch("test", tmp_path)


@pytest.mark.parametrize("dataset", ["CWQ", "WebQSP", "KQAPro"])
def test_documented_downloads_are_pinned(tmp_path, dataset):
    readme = (actview.ROOT / "README.md").read_text()
    spec = actview.release(dataset)
    assert set(spec) == {"history", "model"}
    artifact = spec["model"]
    assert artifact["repo"] in readme
    assert re.fullmatch("[0-9a-f]{40}", artifact["revision"])
    assert set(artifact["files"]) == {"adapter_model.safetensors", "adapter_config.json"}
    assert all(re.fullmatch("[0-9a-f]{64}", h) for h in artifact["files"].values())
    cmd = cli(tmp_path, "eval", dataset, "--pretrained", "--sample-size", "1", "--dry-run")
    assert spec["model"]["revision"] in cmd and "--sample_size 1" in cmd


def test_mini_uses_the_graph_for_both_evidence_and_answer(tmp_path):
    text = cli(tmp_path, "demo", "--mini")
    assert text.index("Filter") < text.index(" 3  Expand") < text.index("rel:director |") < text.index(" 4  MatchFact")
    assert "Finish: Mira Lee" in text
    graph = json.loads((actview.ROOT / "docs/assets/mini-kb.json").read_text())
    graph["entities"]["Q15"]["name"] = "Ren Vale"
    edited = tmp_path / "edited graph.json"
    edited.write_text(json.dumps(graph))
    changed = cli(tmp_path, "demo", "--mini", str(edited))
    assert "Finish: Ren Vale" in changed and "Mira Lee" not in changed
