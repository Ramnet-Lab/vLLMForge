"""Resolve NVFP4 export lineage without importing Torch or loading weights."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path


def is_nvfp4(config, extra=None):
    quant = config.get('quantization_config') or {}
    return 'nvfp4' in json.dumps([quant, extra or {}]).lower()


def quantization_exclusions(config, extra=None):
    """Retain the source checkpoint's deliberately unquantized modules."""
    values = []
    for section in (config.get('quantization_config') or {}, (extra or {}).get('quantization') or {}):
        for key in ('ignore', 'exclude_modules'):
            patterns = section.get(key) or []
            if not isinstance(patterns, list) or not all(isinstance(p, str) for p in patterns):
                raise ValueError('Unsupported source quantization exclusion metadata')
            values.extend(patterns)
    return sorted(set(values))


def source_kv_cache_format(config, extra=None):
    sections = [config.get('quantization_config') or {}, (extra or {}).get('quantization') or {}]
    for section in sections:
        value = section.get('kv_cache_scheme') or section.get('kv_cache_quant_algo')
        if not value:
            continue
        if isinstance(value, dict):
            value = {8: 'fp8', 4: 'nvfp4'}.get(value.get('num_bits')) if value.get('type') == 'float' else 'unsupported'
        value = str(value).lower()
        if value in {'fp8', 'nvfp4'}:
            return value
        raise ValueError(f'Unsupported source KV-cache quantization: {value}')
    return None


def structural_config(config):
    keys = {'model_type', 'architectures', 'hidden_size', 'intermediate_size', 'num_hidden_layers',
            'num_attention_heads', 'num_key_value_heads', 'head_dim', 'vocab_size', 'num_experts',
            'num_local_experts', 'expert_intermediate_size', 'layer_types', 'tie_word_embeddings',
            'text_config', 'vision_config', 'audio_config', 'per_layer_config'}
    return {k: structural_config(v) if isinstance(v, dict) else v
            for k, v in config.items() if k in keys and v is not None}


def compatible(source, base):
    # Some quantizers omit the top-level architecture while retaining all subconfigs.
    a, b = structural_config(source), structural_config(base)
    for key in a.keys() & b.keys():
        if a[key] != b[key]:
            raise ValueError(f'Original merge base differs from the trained model: {key}')
    if not a.get('model_type') or a.get('model_type') != b.get('model_type'):
        raise ValueError('Cannot verify the original merge base architecture')
    if base.get('quantization_config'):
        raise ValueError('Merge base must contain original unquantized 16-bit weights')


@lru_cache(maxsize=128)
def metadata(repo, cache_dir=None, token=None, revision=None):
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    local = Path(repo)
    if local.is_dir():
        cfg = json.loads((local / 'config.json').read_text())
        extra = local / 'hf_quant_config.json'
        return {'repo': repo, 'revision': None, 'config': cfg,
                'quant': json.loads(extra.read_text()) if extra.exists() else {}, 'base': None}
    info = HfApi(token=token).model_info(repo, revision=revision)
    pinned = info.sha
    def read(name, optional=False):
        try:
            path = hf_hub_download(repo, name, revision=pinned, cache_dir=cache_dir, token=token)
            return json.loads(Path(path).read_text())
        except EntryNotFoundError:
            if optional:
                return {}
            raise
    card = info.card_data.to_dict() if info.card_data else {}
    base = card.get('base_model')
    if isinstance(base, list):
        base = base[0] if len(base) == 1 else None
    return {'repo': repo, 'revision': pinned, 'config': read('config.json'),
            'quant': read('hf_quant_config.json', True), 'base': base}


def plan_merge(cfg, cache_dir=None, token=None, fetch=metadata):
    if cfg.get('export') not in {'merged_16bit', 'merged_4bit', 'gguf'}:
        return None
    source = fetch(cfg['model'], cache_dir=cache_dir, token=token)
    if not is_nvfp4(source['config'], source.get('quant')):
        return None
    if cfg.get('export') != 'merged_16bit':
        raise ValueError('NVFP4 bases require standalone merge export; select merged_16bit. Output is automatically re-quantized to NVFP4.')
    current = source
    override = cfg.get('merge_base_model', '').strip()
    visited = {cfg['model']}
    for _ in range(8):
        base = override or current.get('base')
        override = ''
        if not isinstance(base, str) or not base or base in visited:
            raise ValueError('Cannot identify one original 16-bit base for this NVFP4 model. Set merge_base_model to its original checkpoint; no model name will be guessed.')
        visited.add(base)
        current = fetch(base, cache_dir=cache_dir, token=token)
        if not current['config'].get('quantization_config') and not current.get('quant'):
            break
    else:
        raise ValueError('NVFP4 model lineage is too deep; specify its original merge base')
    compatible(source['config'], current['config'])
    return {'source': source['repo'], 'source_revision': source['revision'],
            'base': current['repo'], 'base_revision': current['revision'],
            'format': 'merged_16bit' if cfg.get('merge_output_format') == 'bf16' else 'nvfp4',
            'base_structure': structural_config(current['config'])}
