import json
import os
import sys

import pytest

from tot import run


@pytest.mark.parametrize('groups,total,visible,expected', [
    (None, 4, '3,5', None),
    ('0;1;2;3', 4, '0,1,2,3', ['0', '1', '2', '3']),
    (' 3, 5 ; 7,9 ', 2, '3,5,7,9', ['3,5', '7,9']),
    ('GPU-abc;GPU-def', 2, None, ['GPU-abc', 'GPU-def']),
    ('MIG-GPU-abc/1/0;MIG-GPU-def/2/0', 2, None, ['MIG-GPU-abc/1/0', 'MIG-GPU-def/2/0']),
])
def test_gpu_groups_preserve_explicit_device_namespace(groups, total, visible, expected):
    assert run._parallel_gpu_groups(groups, total, visible) == expected


@pytest.mark.parametrize('groups,total,visible', [
    ('0;1', 4, None), ('0;0', 2, None), ('0,0;1', 2, None),
    ('0,1;1,2', 2, None), ('0;', 2, None), ('0,;1', 2, None),
    ('-1;0', 2, None), ('0;1', 2, ''), ('0;1', 2, '4,5'),
    ('0', 1, None), ('00;1', 2, None),
])
def test_invalid_or_overlapping_gpu_assignment_is_rejected(groups, total, visible):
    with pytest.raises(ValueError):
        run._parallel_gpu_groups(groups, total, visible)


@pytest.mark.parametrize('inline', [False, True])
def test_real_parent_pins_each_worker_and_uses_existing_output_merge(monkeypatch, tmp_path, inline):
    output = tmp_path / 'result.json'
    launches = []
    groups = ['--parallel-gpu-groups=3;5'] if inline else ['--parallel-gpu-groups', '3;5']
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '3,5')
    monkeypatch.setenv('TOT_ENABLE_THINKING', '1')
    monkeypatch.setattr(sys, 'argv', ['tot.run', '--dataset', 'cwq', '--save_file', str(output),
        '--llm_backend', 'hf_chat', '--model_path', 'fixture', '--parallel-workers', '2', *groups])
    class Worker:
        def __init__(self, command, *, env):
            index = int(next(t.split('=', 1)[1] for t in command if t.startswith('--parallel-index=')))
            launches.append((command, env))
            shard_file, _ = run._derive_worker_paths(str(output), index, 2)
            with open(shard_file, 'w') as handle:
                handle.write(json.dumps({'qid': f'q{index}', 'answer': [index]}) + '\n')
        def wait(self):
            return 0
    monkeypatch.setattr(run.subprocess, 'Popen', Worker)
    run.main()
    assert len(launches) == 2
    assert [env['CUDA_VISIBLE_DEVICES'] for _, env in launches] == ['3', '5']
    assert [env['TOT_PARALLEL_SHARD'] for _, env in launches] == ['0', '1']
    assert all(env['TOT_ENABLE_THINKING'] == '1' for _, env in launches)
    assert all(not any('parallel-gpu-groups' in token for token in command) for command, _ in launches)
    assert all('--parallel-total=2' in command for command, _ in launches)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '3,5'
    assert [json.loads(line) for line in output.read_text().splitlines()] == [
        {'qid': 'q0', 'answer': [0]}, {'qid': 'q1', 'answer': [1]}]


def test_manual_shard_does_not_accept_parent_gpu_assignment(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, 'argv', ['tot.run', '--save_file', str(tmp_path / 'out.json'),
        '--parallel-index', '0', '--parallel-total', '2', '--parallel-gpu-groups', '0;1'])
    monkeypatch.setattr(run.subprocess, 'Popen', lambda *a, **k: pytest.fail('must fail before spawning'))
    with pytest.raises(SystemExit) as failure:
        run.main()
    assert failure.value.code == 2
