import pytest
import torch
from torch import nn

from peft import LoraConfig, get_peft_model


@pytest.mark.parametrize("bias", ["all", "lora_only"])
@pytest.mark.parametrize("first", [True, False])
def test_bias(bias, first):
    def config(b):
        return LoraConfig(target_modules=["0"], r=2, bias=b)

    net = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 4))
    model = get_peft_model(net, config(bias if first else "none"))
    model.add_adapter("other", config("none" if first else bias))
    for name in ("other", "default", "other"):
        model.set_adapter(name)
        enabled = (name == "default") == first
        assert net[0].base_layer.bias.requires_grad == enabled
        assert net[1].bias.requires_grad == (enabled and bias == "all")
        model.set_adapter(name, inference_mode=True)
        assert not any(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize("kind", ["OFTConfig", "VeraConfig", "LoraConfig", "BOFTConfig", "TinyLoraConfig"])
def test_other_tuners(kind):
    import peft

    cls = getattr(peft, kind)
    net = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 4))
    model = get_peft_model(net, cls(target_modules=["0"], bias="none"))
    model.add_adapter("b", cls(target_modules=["0"], bias="all"))
    model.set_adapter("b")
    assert net[0].base_layer.bias.requires_grad and net[1].bias.requires_grad
    model.set_adapter("default")
    assert not net[0].base_layer.bias.requires_grad and not net[1].bias.requires_grad


def test_inference_and_aux():
    net = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 4))
    model = get_peft_model(
        net, LoraConfig(target_modules=["0"], bias="all", inference_mode=True, modules_to_save=["1"])
    )
    assert not net[0].base_layer.bias.requires_grad
    model.set_adapter("default")
    assert net[0].base_layer.bias.requires_grad
    assert not net[1].original_module.bias.requires_grad
    assert net[1].modules_to_save["default"].bias.requires_grad
    model.add_adapter("b", LoraConfig(target_modules=["0"], bias="none", modules_to_save=["1"]))
    assert net[0].base_layer.bias.requires_grad
    model.set_adapter("b")
    assert net[1].modules_to_save["b"].bias.requires_grad
    assert not net[0].base_layer.bias.requires_grad


def test_mixed():
    net = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 4))
    model = get_peft_model(net, LoraConfig(target_modules=["0"], bias="all"), mixed=True)
    model.add_adapter("extra", LoraConfig(target_modules=["0"], bias="none"))
    model.set_adapter("extra")
    assert not net[0].base_layer.bias.requires_grad and not net[1].bias.requires_grad
    model.set_adapter("default")
    assert net[0].base_layer.bias.requires_grad and net[1].bias.requires_grad


def test_disjoint_targets():
    net = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 4))
    model = get_peft_model(net, LoraConfig(target_modules=["0"], bias="lora_only"))
    model.add_adapter("extra", LoraConfig(target_modules=["1"], bias="none"))
    model.set_adapter("default")
    assert net[0].base_layer.bias.requires_grad
    assert not net[1].base_layer.bias.requires_grad


def test_optimizer_step():
    net = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 4))
    model = get_peft_model(net, LoraConfig(target_modules=["0"], bias="all"))
    model.add_adapter("extra", LoraConfig(target_modules=["0"], bias="none"))
    model.set_adapter("extra")
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    before = net[1].bias.detach().clone()
    model(torch.randn(3, 8)).sum().backward()
    opt.step()
    assert torch.equal(net[1].bias, before)
