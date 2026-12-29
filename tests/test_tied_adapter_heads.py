from dataclasses import dataclass

import pytest
from torch import nn

from peft import LoraConfig, get_peft_model


@dataclass
class Config:
    tie_word_embeddings: bool = True


class Tied(nn.Module):
    def __init__(self, nested, mapping):
        super().__init__()
        self.config = Config()
        self.embed_tokens = nn.Embedding(16, 8)
        key = "cls.decoder" if nested else "lm_head"
        self._tied_weights_keys = {key + ".weight": "embed_tokens.weight"} if mapping else [key + ".weight"]
        head = nn.Linear(8, 16, bias=False)
        head.weight = self.embed_tokens.weight
        if nested:
            self.cls = nn.Module()
            self.cls.decoder = head
        else:
            self.lm_head = head

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.cls.decoder if hasattr(self, "cls") else self.lm_head


@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("mapping", [True, False])
def test_ties(nested, mapping):
    net = Tied(nested, mapping)

    def config():
        return LoraConfig(target_modules=["embed_tokens"], r=2, ensure_weight_tying=True)

    model = get_peft_model(net, config())
    model.add_adapter("extra", config())
    for name in ("default", "extra"):
        head = net.get_output_embeddings()
        assert head.lora_A[name].weight.data_ptr() == net.embed_tokens.lora_embedding_B[name].data_ptr()
        assert head.lora_B[name].weight.data_ptr() == net.embed_tokens.lora_embedding_A[name].data_ptr()
