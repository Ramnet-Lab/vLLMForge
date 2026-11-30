"""Fail a modern serving build if its bundled libraries cannot read native Gemma exports."""
import importlib.metadata as metadata
import json
import tempfile
from pathlib import Path

from packaging.version import Version
from transformers import AutoConfig

if Version(metadata.version("vllm")) >= Version("0.34.0"):
    config = {"model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"],
              "text_config": {"model_type": "gemma4_text", "num_hidden_layers": 6,
                              "hidden_size": 5376, "num_attention_heads": 32,
                              "num_kv_shared_layers": 0, "attention_k_eq_v": True,
                              "layer_types": ["sliding_attention"] * 5 + ["full_attention"],
                              "head_dim": 256, "num_key_value_heads": 16,
                              "per_layer_config": {"5": {"head_dim": 512, "num_key_value_heads": 4}}}}
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "config.json").write_text(json.dumps(config))
        text = AutoConfig.from_pretrained(directory).text_config
        assert text.per_layer_config[0].head_dim == 256
        assert text.per_layer_config[5].head_dim == 512
        assert text.per_layer_config[5].num_key_value_heads == 4
    print("Native Gemma 4 per-layer config loads without overrides")
print({name: metadata.version(name) for name in ("vllm", "transformers", "xgrammar")})
