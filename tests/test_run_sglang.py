import json
import sys

import pytest

from tot import run


@pytest.mark.parametrize("extra", [
    ["--sglang-url","http://localhost:30000"],
    ["--llm_backend","sglang"],
    ["--llm_backend","sglang","--sglang-url","http://localhost:30000","--lora_dir","adapter"],
    ["--llm_backend","sglang","--sglang-url","http://localhost:30000","--load_in_4bit"],
    ["--llm_backend","sglang","--sglang-url","http://localhost:30000","--sglang-timeout","0"],
    ["--llm_backend","sglang","--sglang-url","http://localhost:30000","--parallel-gpu-groups","0;1"],
])
def test_sglang_misconfiguration_fails_before_loading_or_spawning(monkeypatch,tmp_path,extra):
    monkeypatch.setattr(sys,"argv",["tot.run","--model_path","fixture","--save_file",str(tmp_path/'out'),*extra])
    monkeypatch.setattr(run.subprocess,"Popen",lambda *a,**k:pytest.fail("must validate before spawning"))
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("backend", ["hf_chat", "hf_local", "sglang"])
def test_backend_switch_uses_existing_model_factory(monkeypatch,tmp_path,backend):
    from tot import llm_factory
    calls=[]
    class StopAfterFactory(Exception):
        pass
    def factory(selected,**kw):
        calls.append((selected,kw)); raise StopAfterFactory
    extra=["--sglang-url","http://localhost:30000","--sglang-lora","adapter_a"] if backend=="sglang" else []
    monkeypatch.setattr(sys,"argv",["tot.run","--model_path","fixture","--save_file",str(tmp_path/'out'),
        "--llm_backend",backend,"--skip-cwq-download",*extra])
    monkeypatch.setattr(llm_factory,"get_llm",factory)
    with pytest.raises(StopAfterFactory):
        run.main()
    assert calls[0][0] == backend
    assert calls[0][1]['model_path'] == 'fixture'
    if backend=='sglang':
        assert calls[0][1]['lora_path']=='adapter_a'


def test_parallel_clients_share_service_and_keep_existing_merge(monkeypatch,tmp_path):
    output=tmp_path/'out.jsonl'; launches=[]
    monkeypatch.setattr(sys,"argv",["tot.run","--model_path","fixture","--save_file",str(output),
        "--llm_backend","sglang","--sglang-url","http://localhost:30000","--parallel-workers","2"])
    class Worker:
        def __init__(self,command,*,env):
            launches.append(command)
            index=int(next(t.split('=',1)[1] for t in command if t.startswith('--parallel-index=')))
            shard,_=run._derive_worker_paths(str(output),index,2)
            with open(shard,'w') as f:
                f.write(json.dumps({'qid':str(index),'answer':[index]})+'\n')
        def wait(self):
            return 0
    monkeypatch.setattr(run.subprocess,'Popen',Worker)
    run.main()
    assert len(launches)==2
    assert all('http://localhost:30000' in command and 'sglang' in command for command in launches)
    assert [json.loads(line)['qid'] for line in output.read_text().splitlines()]==['0','1']


@pytest.mark.parametrize("backend", ["hf_local", "sglang"])
def test_starting_mode_mismatch_stops_before_model_factory(monkeypatch, tmp_path, backend):
    from tot import llm_factory
    manifest = tmp_path / "data_manifest.json"
    manifest.write_text(json.dumps({"dataset_identity": {"starting_point_policy": "catalog_v1"}}))
    monkeypatch.setenv("TOT_STARTING_POINT_POLICY", "provided_roots_v1")
    extra = ["--sglang-url", "http://localhost:30000", "--sglang-lora", "server_adapter"] if backend == "sglang" else []
    monkeypatch.setattr(sys, "argv", ["tot.run", "--model_path", "fixture", "--save_file", str(tmp_path/'out'),
        "--llm_backend", backend, "--skip-cwq-download", "--model-data-manifest", str(manifest), *extra])
    monkeypatch.setattr(llm_factory, "get_llm", lambda *a, **kw: pytest.fail("must reject before model loading"))
    with pytest.raises(ValueError, match="model_starting_point_policy_mismatch"):
        run.main()
