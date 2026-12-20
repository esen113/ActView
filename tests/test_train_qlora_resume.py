from __future__ import annotations

from dataclasses import dataclass

from tot.sft import train_qlora_sft


@dataclass
class _Parameter:
    size: int
    requires_grad: bool = False

    def numel(self) -> int:
        return self.size


class _Model:
    def __init__(self) -> None:
        self._parameters = {
            "base.weight": _Parameter(100),
            "layer.lora_A.default.weight": _Parameter(10),
            "layer.lora_B.default.weight": _Parameter(10),
        }

    def named_parameters(self):
        return self._parameters.items()

    def parameters(self):
        return self._parameters.values()


def test_load_trainable_lora_preserves_adapter_and_freezes_base(monkeypatch) -> None:
    loaded = _Model()
    calls = []

    def fake_from_pretrained(model, adapter_path, *, is_trainable):
        calls.append((model, adapter_path, is_trainable))
        loaded._parameters["layer.lora_A.default.weight"].requires_grad = True
        loaded._parameters["layer.lora_B.default.weight"].requires_grad = True
        return loaded

    monkeypatch.setattr(
        train_qlora_sft.PeftModel,
        "from_pretrained",
        fake_from_pretrained,
    )

    base = object()
    result = train_qlora_sft.load_trainable_lora(base, "/adapter")

    assert result is loaded
    assert calls == [(base, "/adapter", True)]
    assert not loaded._parameters["base.weight"].requires_grad
    assert loaded._parameters["layer.lora_A.default.weight"].requires_grad
    assert loaded._parameters["layer.lora_B.default.weight"].requires_grad


def test_qlora_training_device_map_pins_single_process_cuda(monkeypatch) -> None:
    monkeypatch.setattr(train_qlora_sft, "is_distributed", lambda: False)
    monkeypatch.setattr(train_qlora_sft.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(train_qlora_sft.torch.cuda, "current_device", lambda: 3)

    assert train_qlora_sft.qlora_training_device_map() == {"": 3}


def test_qlora_training_device_map_uses_local_rank_for_ddp(monkeypatch) -> None:
    monkeypatch.setattr(train_qlora_sft, "is_distributed", lambda: True)
    monkeypatch.setenv("LOCAL_RANK", "2")

    assert train_qlora_sft.qlora_training_device_map() == {"": 2}


def test_checkpoint_carries_the_same_training_manifest(tmp_path):
    from types import SimpleNamespace
    manifest = '{"dataset_identity":{"starting_point_policy":"provided_roots_v1"}}'
    (tmp_path / "data_manifest.json").write_text(manifest)
    checkpoint = tmp_path / "checkpoint-20"
    checkpoint.mkdir()
    train_qlora_sft.DataManifestCallback().on_save(
        SimpleNamespace(output_dir=str(tmp_path)),
        SimpleNamespace(is_world_process_zero=True, global_step=20), None)
    assert (checkpoint / "data_manifest.json").read_text() == manifest
