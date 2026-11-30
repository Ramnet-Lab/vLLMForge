import copy
import json
from dataclasses import replace

import pytest

from app import finetune
from app.workers import nvfp4_plan as plans, nvfp4_export as worker, finetune_exports as exports
from app.workers.finetune_policy import split_indices
from test_finetune_exports import write_model


def catalog():
    base = {'model_type': 'llama', 'hidden_size': 64, 'num_hidden_layers': 2,
            'vision_config': {'hidden_size': 32, 'architectures': None}}
    return {'quant': {'repo': 'quant', 'revision': 'qsha', 'config': {**base,
                      'quantization_config': {'quant_method': 'modelopt', 'quant_algo': 'NVFP4'}}, 'base': 'original'},
            'original': {'repo': 'original', 'revision': 'bsha', 'config': copy.deepcopy(base), 'base': None}}


def plan(rows, **config):
    return plans.plan_merge({'model': 'quant', 'export': 'merged_16bit', **config},
                            fetch=lambda repo, **kw: copy.deepcopy(rows[repo]))


def test_automatic_export_pins_original_and_preserves_nvfp4():
    value = plan(catalog())
    assert (value['base'], value['base_revision'], value['format']) == ('original', 'bsha', 'nvfp4')
    assert plan(catalog(), merge_output_format='bf16')['format'] == 'merged_16bit'


def test_quantization_is_detected_from_metadata_not_name():
    assert plans.is_nvfp4({'quantization_config': {'format': 'nvfp4-pack-quantized'}})
    assert plans.is_nvfp4({}, {'quantization': {'quant_algo': 'NVFP4'}})
    assert not plans.is_nvfp4({'model_type': 'nvfp4-sounding-model'})
    assert plans.plan_merge({'export': 'adapter'}, fetch=lambda **kw: pytest.fail('must not fetch')) is None


@pytest.mark.parametrize('bad', [None, ['a', 'b'], 'quant'])
def test_unknown_or_ambiguous_lineage_does_not_guess(bad):
    rows = catalog(); rows['quant']['base'] = bad
    with pytest.raises(ValueError, match='original 16-bit base'):
        plan(rows)


def test_architecture_mismatch_rejected():
    rows = catalog(); rows['original']['config']['hidden_size'] = 128
    with pytest.raises(ValueError, match='hidden_size'):
        plan(rows)


def test_serialized_null_defaults_do_not_imply_architecture_mismatch():
    rows = catalog(); del rows['quant']['config']['vision_config']['architectures']
    assert plan(rows)['base'] == 'original'


def test_quantized_intermediates_are_followed():
    rows = catalog(); rows['middle'] = copy.deepcopy(rows['quant'])
    rows['middle']['repo'] = 'middle'; rows['middle']['config']['quantization_config']['quant_algo'] = 'FP8'
    rows['quant']['base'] = 'middle'
    assert plan(rows)['base'] == 'original'


def test_retry_uses_saved_adapter_not_training(tmp_path, monkeypatch):
    settings = replace(finetune.settings, output_dir=tmp_path, dataset_dir=tmp_path / 'data')
    settings.dataset_dir.mkdir()
    (settings.dataset_dir / 'original.jsonl').write_text('{"text":"hello"}\n')
    source = tmp_path / 'source'; (source / 'adapter').mkdir(parents=True)
    (source / 'adapter/adapter_model.safetensors').write_bytes(b'weights')
    (source / 'split.json').write_text('{}')
    (source / 'config.json').write_text(json.dumps({'model': 'quant', 'export': 'merged_16bit',
        'output_model_name': 'tron', 'dataset': {'source': 'local', 'reference': '/datasets/original.jsonl'}}))
    monkeypatch.setattr(finetune, 'settings', settings)
    monkeypatch.setattr(finetune.jobs, 'output_dir', lambda *args: (tmp_path / 'retry'))
    (tmp_path / 'retry').mkdir()
    monkeypatch.setattr(finetune, 'export_plan', lambda c: plan(catalog()))
    monkeypatch.setattr(finetune.hf, 'token', lambda: '')
    job = {'id': 'old', 'kind': 'finetune', 'status': 'failed', 'progress': {'best_eval_loss': .4},
           'spec': {'meta': {'run_dir': str(source)}}}
    spec = finetune.build_export_job(job, name='retry')
    assert spec.command == ['/worker/nvfp4_export.py', '/out/config.json']
    assert spec.meta['parent_job_id'] == 'old'
    assert spec.meta['config']['name'] == 'retry'
    payload = json.loads((tmp_path / 'retry/config.json').read_text())
    assert payload['export_source_dir'] == '/source'
    assert payload['export_receipt']['metrics']['best_eval_loss'] == .4
    job['status'] = 'running'
    with pytest.raises(ValueError, match='finished'):
        finetune.export_retry_config(job)
    job['status'] = 'failed'; job['progress'] = {}
    with pytest.raises(ValueError, match='validated'):
        finetune.export_retry_config(job)


def test_export_reuses_exact_holdout_and_rejects_modified_data(tmp_path):
    texts = ['training sample ' + str(i) for i in range(10)]
    (tmp_path / 'export-data.jsonl').write_text(''.join(json.dumps({'text': t}) + '\n' for t in texts))
    (tmp_path / 'split.json').write_text(json.dumps(split_indices(texts)[2]))
    loaded, train, val = worker.texts_and_split({}, tmp_path)
    assert loaded == texts and len(train) == 8 and len(val) == 2 and not set(train) & set(val)
    (tmp_path / 'export-data.jsonl').write_text((tmp_path / 'export-data.jsonl').read_text().replace('sample 1','changed 1'))
    with pytest.raises(ValueError, match='differs'):
        worker.texts_and_split({}, tmp_path)


def test_quantized_metadata_without_packed_weights_is_not_publishable(tmp_path):
    write_model(tmp_path)
    (tmp_path / 'config.json').write_text(json.dumps({'model_type': 'llama', 'quantization_config': {'quant_algo': 'NVFP4'}}))
    with pytest.raises(ValueError, match='packed weights'):
        exports.validate_model(tmp_path, expected_format='nvfp4')
    with pytest.raises(ValueError, match='16-bit'):
        exports.validate_model(tmp_path)


def test_retry_reuses_verified_intermediate_across_attempts(tmp_path, monkeypatch):
    monkeypatch.setattr(finetune, 'settings', replace(finetune.settings, output_dir=tmp_path))
    prior = tmp_path / 'prior'; merged = prior / 'merged-base'; merged.mkdir(parents=True)
    write_model(merged)
    resolved = plan(catalog())
    receipt = {'plan': resolved, 'adapter_sha256': 'saved-adapter-hash'}
    (prior / 'merge-complete.json').write_text(json.dumps(receipt))
    job = {'spec': {'meta': {'run_dir': str(tmp_path / 'retry'), 'export_resume_run_dir': str(prior)}}}
    assert finetune.export_intermediate(job, resolved) == (prior, receipt)
    assert finetune.export_intermediate(job, {**resolved, 'base_revision': 'changed'}) is None
    (merged / 'model.safetensors').unlink()
    with pytest.raises(ValueError):
        finetune.export_intermediate(job, resolved)


def test_resume_disk_check_does_not_reserve_another_full_merge(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    monkeypatch.setattr(finetune, 'settings', replace(finetune.settings, output_dir=tmp_path))
    budget = SimpleNamespace(total_bytes=100 * finetune.GIB, available_bytes=100 * finetune.GIB,
                             tenants=[], as_dict=lambda: {})
    async def current_budget(): return budget
    monkeypatch.setattr(finetune.safety, 'current_budget', current_budget)
    monkeypatch.setattr(finetune, 'export_plan', lambda c: plan(catalog()))
    monkeypatch.setattr(finetune, 'export_intermediate', lambda j, p: ('prior', {}))
    monkeypatch.setattr(finetune.shutil, 'disk_usage', lambda p: SimpleNamespace(free=60 * finetune.GIB))
    config = finetune.FinetuneConfig(model='test-31b', export='merged_16bit')
    assert not asyncio.run(finetune.check_memory(config))['ok']
    assert asyncio.run(finetune.check_memory(config, export_job={'id': 'old', 'spec': {'meta': {'run_dir': str(tmp_path / 'old')}}}))['ok']


def test_export_retry_keeps_training_revisions_after_hub_updates(tmp_path, monkeypatch):
    monkeypatch.setattr(finetune, 'settings', replace(finetune.settings, output_dir=tmp_path))
    source = tmp_path / 'source'; source.mkdir()
    pinned = plan(catalog())
    (source / 'export-receipt.json').write_text(json.dumps({'plan': pinned}))
    monkeypatch.setattr(finetune, 'export_plan', lambda c: pytest.fail('must reuse pinned training revisions'))
    job = {'spec': {'meta': {'run_dir': str(source)}}}
    config = finetune.FinetuneConfig(model='quant', export='merged_16bit')
    assert finetune.retry_export_plan(job, config) == pinned
    config.merge_output_format = 'bf16'
    assert finetune.retry_export_plan(job, config) == {**pinned, 'format': 'merged_16bit'}


def test_source_precision_exclusions_support_both_modelopt_metadata_formats():
    patterns = ['lm_head', 'model.layers.*.self_attn*']
    assert plans.quantization_exclusions({'quantization_config': {'ignore': patterns}}) == patterns
    assert plans.quantization_exclusions({}, {'quantization': {'exclude_modules': patterns}}) == patterns
    assert plans.quantization_exclusions({'quantization_config': {'ignore': patterns}},
                                        {'quantization': {'exclude_modules': patterns}}) == patterns
    with pytest.raises(ValueError, match='exclusion metadata'):
        plans.quantization_exclusions({'quantization_config': {'ignore': 'not-a-list'}})


@pytest.mark.parametrize('metadata,expected', [
    ({'kv_cache_scheme': {'dynamic': False, 'num_bits': 8, 'type': 'float'}}, 'fp8'),
    ({'kv_cache_quant_algo': 'FP8'}, 'fp8'),
    ({'kv_cache_quant_algo': 'NVFP4'}, 'nvfp4'),
    ({}, None),
])
def test_preserves_source_kv_cache_precision(metadata, expected):
    assert plans.source_kv_cache_format({'quantization_config': metadata}) == expected
    assert plans.source_kv_cache_format({}, {'quantization': metadata}) == expected


def test_unknown_kv_cache_precision_fails_instead_of_silently_changing_memory_needs():
    with pytest.raises(ValueError, match='KV-cache quantization'):
        plans.source_kv_cache_format({'quantization_config': {'kv_cache_quant_algo': 'INT8'}})
