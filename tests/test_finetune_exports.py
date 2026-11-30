import json
import struct

import pytest
from pydantic import ValidationError

from app import catalog, finetune
from app.workers import finetune_exports as exports


def gemma_config():
    return {"model_type": "gemma4", "text_config": {"num_hidden_layers": 4,
            "layer_types": ["sliding_attention", "full_attention"] * 2,
            "head_dim": 256, "num_key_value_heads": 16,
            "per_layer_config": {"01": {"head_dim": 512, "num_key_value_heads": 4},
                                 "03": {"head_dim": 512, "num_key_value_heads": 4}}}}


def test_gemma_config_preserves_local_and_global_attention_geometry():
    source = gemma_config()
    result = exports.serving_config(source)["text_config"]
    assert "per_layer_config" not in result
    assert (result["head_dim"], result["num_key_value_heads"]) == (256, 16)
    assert (result["global_head_dim"], result["num_global_key_value_heads"]) == (512, 4)
    assert "per_layer_config" in source["text_config"]
    assert exports.serving_config(exports.serving_config(source))["text_config"] == result


@pytest.mark.parametrize('override', [{"head_dim": 128}, {"num_attention_heads": 2}])
def test_gemma_conversion_rejects_geometry_it_cannot_preserve(override):
    source = gemma_config()
    source["text_config"]["per_layer_config"]["00"] = override
    with pytest.raises(ValueError): exports.serving_config(source)


def test_gemma_global_layers_cannot_be_flattened_if_they_differ():
    source = gemma_config()
    source["text_config"]["per_layer_config"]["03"]["head_dim"] = 1024
    with pytest.raises(ValueError): exports.serving_config(source)


def test_other_model_families_keep_their_config():
    source = {"model_type": "other", "per_layer_config": {"0": {"head_dim": 512}}}
    assert exports.serving_config(source) == source


def write_model(path):
    (path / "config.json").write_text('{"model_type":"test"}')
    (path / "tokenizer_config.json").write_text('{}')
    (path / "tokenizer.json").write_text('{}')
    header = json.dumps({"weight": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}).encode()
    (path / "model.safetensors").write_bytes(struct.pack('<Q', len(header)) + header + b'\0' * 4)


@pytest.mark.parametrize('name', ['', '..', '../escape', '/tmp/model', 'has space', 'a' * 65, '.hidden'])
def test_reject_unsafe_names(name):
    with pytest.raises(ValueError):
        exports.validate_name(name)


def test_named_export_requires_standalone_format():
    with pytest.raises(ValidationError):
        finetune.FinetuneConfig(output_model_name='tron')
    assert finetune.FinetuneConfig(export='merged_16bit', output_model_name='tron-v1').output_model_name == 'tron-v1'


def test_publication_is_atomic_locked_and_never_overwrites(tmp_path):
    with exports.reserve_destination(tmp_path, 'tron') as destination:
        assert exports.list_models(tmp_path) == []
        with pytest.raises(ValueError, match='reserved'):
            exports.check_destination(tmp_path, 'tron')
        with pytest.raises(ValueError, match='reserved'), exports.reserve_destination(tmp_path, 'tron'):
            pass
        write_model(destination[0])
        result = exports.publish(destination, {'model': 'base', 'name': 'run'}, {'best_eval_loss': 1.2})
    assert result['path'] == '/outputs/models/tron'
    assert exports.list_models(tmp_path)[0]['validation']['best_eval_loss'] == 1.2
    with pytest.raises(ValueError, match='already exists'):
        exports.check_destination(tmp_path, 'tron')


def test_failed_export_is_not_visible_and_name_can_be_reused(tmp_path):
    with pytest.raises(ValueError), exports.reserve_destination(tmp_path, 'tron') as destination:
        write_model(destination[0])
        (destination[0] / 'model.safetensors').write_bytes(b'bad')
        exports.publish(destination, {'model': 'base'}, {})
    assert exports.list_models(tmp_path) == []
    assert not list((tmp_path / '.staging').iterdir())
    with exports.reserve_destination(tmp_path, 'tron'):
        pass


def test_index_cannot_reference_missing_shards(tmp_path):
    write_model(tmp_path)
    (tmp_path / 'model.safetensors.index.json').write_text('{"weight_map":{"weight":"missing.safetensors"}}')
    with pytest.raises(ValueError, match='index'):
        exports.validate_model(tmp_path)


def test_catalog_and_serve_resolve_named_models_without_job_history(tmp_path, monkeypatch):
    from dataclasses import replace
    settings = replace(catalog.settings, output_dir=tmp_path)
    for module in (catalog, finetune, finetune.servers):
        monkeypatch.setattr(module, 'settings', settings)
    with exports.reserve_destination(tmp_path / 'models', 'tron') as dest:
        write_model(dest[0])
        exports.publish(dest, {'model': 'base'}, {})
    assert catalog._saved_models()[0]['value'] == '/outputs/models/tron'
    job = {'spec': {'meta': {'run_dir': str(tmp_path), 'config': {'output_model_name': 'tron'}}}}
    plan = finetune.serve_plan(job, name='chat')
    assert plan['model'] == '/outputs/models/tron'
    assert plan['adapter'] is None
