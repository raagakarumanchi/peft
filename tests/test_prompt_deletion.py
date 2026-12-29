import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification

from peft import PromptTuningConfig, get_peft_model


@pytest.mark.parametrize("remove", ["default", "b", "c"])
def test_delete(remove):
    net = BertForSequenceClassification(
        BertConfig(vocab_size=20, hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
    )

    def config():
        return PromptTuningConfig(task_type="SEQ_CLS", num_virtual_tokens=2)

    model = get_peft_model(net, config())
    for name in ("b", "c"):
        model.add_adapter(name, config())
    model.set_adapter("c")
    model.delete_adapter(remove)
    expected = "default" if remove == "c" else "c"
    assert model.active_adapter == expected
    assert net.classifier.active_adapters == [expected]
    assert set(model.peft_config) == set(net.classifier.modules_to_save) == set(model.prompt_encoder)
    assert model(input_ids=torch.tensor([[1, 2]])).logits.shape == (1, 2)
