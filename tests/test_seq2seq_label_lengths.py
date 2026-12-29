import json
from pathlib import Path


def test_examples():
    root = Path("examples/conditional_generation")
    code = (root / "peft_adalora_seq2seq.py").read_text()
    assert "eval_loss / len(eval_dataloader)" in code
    assert "total_loss / len(train_dataloader)" in code
    for file in [root / "peft_adalora_seq2seq.py", *root.glob("peft_*seq2seq*.ipynb")]:
        if file.suffix == ".ipynb":
            code = "\n".join(
                "".join(c["source"]) for c in json.loads(file.read_text())["cells"] if c["cell_type"] == "code"
            )
        assert 'load_dataset("zeroshot/twitter-financial-news-sentiment")' in code
        assert "max_length=target_max_length" in code
