"""Export saved LoRA through its original base, then calibrate and repack NVFP4.

Runs in fresh processes so training, CPU merge and GPU quantization never retain
one another's model allocations. The original adapter and checkpoints stay intact.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path

try:
    from finetune_policy import split_indices
    from nvfp4_plan import structural_config, metadata, quantization_exclusions, source_kv_cache_format
    import finetune_exports
except ModuleNotFoundError:
    from app.workers.finetune_policy import split_indices
    from app.workers.nvfp4_plan import structural_config, metadata, quantization_exclusions, source_kv_cache_format
    from app.workers import finetune_exports


def phase(name, **metrics):
    print('[export] ' + name, flush=True)
    print('@@PROGRESS@@ ' + json.dumps({'phase': name, **metrics}), flush=True)


def write(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def chown_tree(path, cfg):
    for p in [path, *path.rglob('*')]:
        with contextlib.suppress(OSError):
            os.chown(p, cfg.get('uid', -1), cfg.get('gid', -1))


def texts_and_split(cfg, source):
    data = source / 'export-data.jsonl'
    if data.exists():
        texts = [json.loads(line)['text'] for line in data.read_text().splitlines() if line.strip()]
    elif cfg['dataset']['source'] == 'local':
        # Legacy Grid runs already uploaded rendered text; verify the saved split below.
        rows = [json.loads(line) for line in Path(cfg['dataset']['reference']).read_text().splitlines() if line.strip()]
        limit = cfg['dataset'].get('max_rows', 0)
        texts = [r[cfg['dataset'].get('text_field') or 'text'] for r in (rows[:limit] if limit else rows)]
    else:
        raise ValueError('This older run has no frozen export data; cannot reconstruct its validation split')
    train, validation, split = split_indices(texts)
    recorded = json.loads((source / 'split.json').read_text())
    if split != recorded:
        raise ValueError('Export data differs from the original training/validation snapshot')
    return texts, train, validation


def model_class(config):
    import transformers
    for name in config.architectures or []:
        cls = getattr(transformers, name, None)
        if cls is not None and hasattr(cls, 'from_pretrained'):
            return cls
    raise ValueError('This model architecture has no installed Transformers loader for NVFP4 export')


def configure_gpu_transfers():
    """Probe peer copies; some virtualized GPU hosts silently corrupt CUDA P2P.

    The fallback is confined to this export process and preserves tensor values
    by staging cross-device Tensor.to calls through host memory.
    """
    import torch
    architectures = sorted({'.'.join(map(str, torch.cuda.get_device_capability(i)))
                            for i in range(torch.cuda.device_count())})
    # The training image lists every GPU architecture; JIT only for this host.
    os.environ['TORCH_CUDA_ARCH_LIST'] = ';'.join(architectures)
    if Path('/hf').is_dir():
        os.environ.setdefault('TORCH_EXTENSIONS_DIR',
            f'/hf/forge-kernels/{torch.__version__}-cu{torch.version.cuda}/' + '-'.join(architectures))
    if getattr(torch.Tensor.to, '_forge_host_staged', False):
        return
    broken = False
    for source in range(torch.cuda.device_count()):
        for target in range(torch.cuda.device_count()):
            if source == target:
                continue
            expected = torch.linspace(-1, 1, 4096, dtype=torch.bfloat16)
            actual = expected.to(f'cuda:{source}').to(f'cuda:{target}').cpu()
            if not torch.equal(expected, actual):
                broken = True
    if not broken:
        return
    phase('GPU peer-copy check failed; using verified host-staged transfers')
    original_to = torch.Tensor.to
    def host_staged_to(tensor, *args, **kwargs):
        destination = kwargs.get('device', args[0] if args else None)
        if isinstance(destination, torch.Tensor):
            destination = destination.device
        if isinstance(destination, int):
            destination = torch.device('cuda', destination)
        elif isinstance(destination, str):
            destination = torch.device(destination)
        if (tensor.is_cuda and isinstance(destination, torch.device) and destination.type == 'cuda'
                and tensor.device.index != (destination.index if destination.index is not None else torch.cuda.current_device())):
            tensor = original_to(tensor, device='cpu', non_blocking=False)
        return original_to(tensor, *args, **kwargs)
    host_staged_to._forge_host_staged = True
    torch.Tensor.to = host_staged_to
    for source in range(torch.cuda.device_count()):
        for target in range(torch.cuda.device_count()):
            if source != target:
                expected = torch.linspace(-1, 1, 4096, dtype=torch.bfloat16)
                actual = expected.to(f'cuda:{source}').to(f'cuda:{target}').cpu()
                if not torch.equal(expected, actual):
                    raise ValueError('GPU transfer integrity check failed even with host staging')


def load_plain(path, device):
    import torch
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(path, trust_remote_code=False)
    if getattr(config, 'quantization_config', None):
        raise ValueError('Original merge base is still quantized')
    placement = {'device_map': {'': 'cpu'}}
    if device == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('NVFP4 calibration needs a CUDA GPU')
        configure_gpu_transfers()
        placement = {'device_map': 'balanced', 'max_memory': {
            **{i: int(torch.cuda.mem_get_info(i)[0] * .72) for i in range(torch.cuda.device_count())}, 'cpu': 0}}
    attention = 'sdpa'
    # Gemma 4's heterogeneous wide-head SDPA path can return NaNs on this
    # Torch/Transformers stack. Eager text attention avoids that kernel; the
    # multimodal towers retain their own mask-compatible SDPA implementation.
    if config.model_type == 'gemma4':
        attention = {'text_config': 'eager', 'vision_config': 'sdpa', 'audio_config': 'sdpa'}
    elif config.model_type == 'gemma4_text':
        attention = 'eager'
    model = model_class(config).from_pretrained(
        path, config=config, dtype=torch.bfloat16, **placement,
        low_cpu_mem_usage=True, trust_remote_code=False, attn_implementation=attention,
    )
    if device == 'cuda' and any(parameter.device.type != 'cuda' for parameter in model.parameters()):
        raise ValueError('Original model does not fit across the available GPUs with calibration headroom')
    return model


def merge(cfg, source, out):
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoTokenizer
    plan = cfg['merge_plan']
    phase('loading original 16-bit merge base')
    base = plan['base']
    if not Path(base).is_dir():
        base = snapshot_download(base, revision=plan['base_revision'], token=os.getenv('HF_TOKEN'),
                                 ignore_patterns=['*.bin', '*.gguf', '*.h5', '*.msgpack', '*.ot'])
    raw = json.loads((Path(base) / 'config.json').read_text())
    if structural_config(raw) != plan['base_structure'] or raw.get('quantization_config'):
        raise ValueError('Pinned merge base config changed or contains quantized weights')
    if shutil.disk_usage(out).free < sum(p.stat().st_size for p in Path(base).glob('*.safetensors')) * 1.6:
        raise ValueError('Insufficient disk for the merged model and NVFP4 export; saved adapter is retained')
    adapter = source / 'adapter'
    model = load_plain(base, 'cpu')
    phase('merging saved LoRA into original 16-bit base')
    # Verify every adapted layer exists, before PEFT can ignore an unexpected key.
    from safetensors import safe_open
    modules = dict(model.named_modules())
    with safe_open(str(adapter / 'adapter_model.safetensors'), framework='pt') as weights:
        for key in weights.keys():
            if '.lora_A.' in key or '.lora_B.' in key:
                name = key.split('.lora_', 1)[0].removeprefix('base_model.model.')
                if name not in modules:
                    raise ValueError(f'Adapter layer is missing from the original merge base: {name}')
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model = model.merge_and_unload(safe_merge=True)
    merged = out / 'merged-base'
    merged.mkdir(exist_ok=True)
    phase("writing merged 16-bit intermediate")
    model.save_pretrained(merged, safe_serialization=True, max_shard_size='2GB')
    tokenizer = AutoTokenizer.from_pretrained(adapter, trust_remote_code=False)
    tokenizer.save_pretrained(merged)
    for name in ('processor_config.json', 'preprocessor_config.json', 'chat_template.jinja'):
        src = adapter / name
        if src.exists():
            shutil.copyfile(src, merged / name)
        elif (Path(base) / name).exists():
            shutil.copyfile(Path(base) / name, merged / name)
    finetune_exports.validate_model(merged)
    write(out / 'merge-complete.json', {'plan': plan, 'adapter_sha256': file_sha(adapter / 'adapter_model.safetensors')})
    chown_tree(out, cfg)
    phase('16-bit merge complete; releasing memory before quantization')


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def evaluate(model, tokenizer, texts, indices, max_length):
    import torch
    total = 0.0
    model.eval()
    with torch.inference_mode():
        for n, i in enumerate(indices, 1):
            batch = tokenizer(texts[i], return_tensors='pt', truncation=True,
                              max_length=max_length, add_special_tokens=False).to(model.get_input_embeddings().weight.device)
            loss = float(model(**batch, labels=batch['input_ids'], use_cache=False).loss)
            if not math.isfinite(loss):
                raise ValueError('Export evaluation produced a nonfinite loss; model will not be published')
            total += loss
            if n % 10 == 0 or n == len(indices):
                phase(f'validating exported model: {n}/{len(indices)}')
    return total / len(indices)


def quantize_and_publish(cfg, source, out):
    import copy
    import torch
    from transformers import AutoTokenizer
    texts, train, validation = texts_and_split(cfg, source)
    plan = cfg['merge_plan']
    receipt = json.loads((source / 'export-receipt.json').read_text()) if (source / 'export-receipt.json').exists() else cfg['export_receipt']
    metrics = dict(receipt['metrics'])
    previous = metrics.get('best_eval_loss')
    if not isinstance(previous, (int, float)) or not math.isfinite(previous):
        raise ValueError('Saved run has no finite validation result; refusing to publish')
    merged = Path(cfg.get('export_resume_dir', out / 'merged-base'))
    phase('loading merged model across available GPUs')
    model = load_plain(str(merged), 'cuda')
    tokenizer = AutoTokenizer.from_pretrained(source / 'adapter', trust_remote_code=False)
    phase('checking merged model numerics before quantization')
    probe_loss = evaluate(model, tokenizer, texts, validation[:1], min(512, cfg['max_seq_length']))
    phase(f'merged-model numerical check passed (probe loss {probe_loss:.6f})')
    if plan['format'] == 'nvfp4':
        import modelopt.torch.quantization as mtq
        from modelopt.torch.export import export_hf_checkpoint
        phase('calibrating merged model for NVFP4')
        quant_cfg = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
        source_meta = metadata(plan['source'], cache_dir='/hf/hub', token=os.getenv('HF_TOKEN'), revision=plan['source_revision'])
        exclusions = quantization_exclusions(source_meta['config'], source_meta.get('quant'))
        import fnmatch
        import re
        excluded = [name for name, _ in model.named_modules() if any(
            re.fullmatch(pattern[3:], name) if pattern.startswith('re:') else fnmatch.fnmatchcase(name, pattern)
            for pattern in exclusions)]
        quant_cfg['quant_cfg'].extend({'quantizer_name': name + '.*', 'enable': False} for name in excluded)
        phase(f'preserving source precision exclusions ({len(excluded)} modules)')
        kv_format = source_kv_cache_format(source_meta['config'], source_meta.get('quant'))
        if kv_format:
            kv_cfg = mtq.FP8_KV_CFG if kv_format == 'fp8' else mtq.NVFP4_KV_CFG
            quant_cfg = mtq.update_quant_cfg_with_kv_cache_quant(quant_cfg, kv_cfg['quant_cfg'])
            phase(f'calibrating source {kv_format.upper()} KV-cache precision')
        quant_cfg['quant_cfg'].extend({'quantizer_name': pattern, 'enable': False}
            for pattern in ('*vision*', '*audio_tower*', '*audio_encoder*', '*audio_model*', '*embed_audio*'))
        # Keep the vision/audio towers and lm_head unquantized. Calibration
        # draws only from training rows; the held-out 20% never tunes the quantizers.
        def calibrate(current):
            current.eval()
            with torch.inference_mode():
                for n, i in enumerate(train[:128]):
                    batch = tokenizer(texts[i], return_tensors='pt', truncation=True,
                                      max_length=cfg['max_seq_length'], add_special_tokens=False)
                    # Cover openings, tool schemas and answers, rather than only
                    # the shared system-prompt prefix in every calibration example.
                    width = min(512, cfg['max_seq_length'])
                    start = (n % 3) * max(0, batch['input_ids'].shape[1] - width) // 2
                    batch = {k: v[:, start:start + width].to(current.get_input_embeddings().weight.device)
                             for k, v in batch.items()}
                    current(**batch, use_cache=False)
                    if (n + 1) % 16 == 0:
                        phase(f'calibrating NVFP4: {n + 1}/{min(128, len(train))}')
        model = mtq.quantize(model, quant_cfg, forward_loop=calibrate)
    phase('validating merged export on held-out entries')
    loss = evaluate(model, tokenizer, texts, validation, cfg['max_seq_length'])
    metrics.update(export_eval_loss=loss, export_validation_rows=len(validation),
                   export_format=plan['format'], merge_base_model=plan['base'])
    phase('export evaluation complete', export_eval_loss=loss)
    write(out / 'export-metrics.json', metrics)
    # Prevent an obvious export regression from automatically replacing inference.
    limit = previous * 1.25 + 0.05
    if loss > limit:
        raise ValueError(f'Export eval loss {loss:.5f} exceeds {limit:.5f} (training best ×1.25 +0.05); saved adapter and merge retained')
    reservation = finetune_exports.reserve_destination(cfg['model_store_dir'], cfg['output_model_name']) if cfg.get('output_model_name') else contextlib.nullcontext(None)
    with reservation as destination:
        target = destination[0] if destination else out / plan['format']
        if plan['format'] == 'nvfp4':
            phase('writing standalone NVFP4 model')
            export_hf_checkpoint(model, export_dir=target, max_shard_size='2GB')
            tokenizer.save_pretrained(target)
            for name in ('processor_config.json', 'preprocessor_config.json', 'chat_template.jinja'):
                src = merged / name
                if src.exists():
                    shutil.copyfile(src, target / name)
        else:
            shutil.copytree(merged, target, dirs_exist_ok=True)
        finetune_exports.validate_model(target, expected_format=plan['format'])
        result = {'model': cfg['model'], 'metrics': metrics, 'export': plan['format'],
                  'adapter_dir': str(source / 'adapter'), 'merge_base_model': plan['base']}
        if destination:
            result['model_store'] = finetune_exports.publish(destination, {**cfg, 'actual_export_format': plan['format']}, metrics)
            result['merged_dir'] = result['model_store']['path']
            chown_tree(destination[1], cfg)
        else:
            result['merged_dir'] = str(target)
        write(out / 'export-result.json', result)
        print('@@RESULT@@ ' + json.dumps(result), flush=True)
    # This is a reproducible intermediate; the original base and adapter remain.
    if not cfg.get('export_resume_dir'):
        with contextlib.suppress(OSError):
            shutil.rmtree(out / 'merged-base')


def main():
    config_path = Path(sys.argv[1])
    cfg = json.loads(config_path.read_text())
    out = Path(cfg['output_dir'])
    source = Path(cfg.get('export_source_dir', cfg['output_dir']))
    out.mkdir(parents=True, exist_ok=True)
    try:
        texts_and_split(cfg, source)  # Verify original holdout before any expensive work.
        receipt = json.loads((source / 'export-receipt.json').read_text()) if (source / 'export-receipt.json').exists() else cfg['export_receipt']
        phase('preparing saved adapter export', **{k: v for k, v in receipt['metrics'].items()
              if k in {'best_eval_loss', 'train_rows', 'validation_rows', 'best_checkpoint'}})
        if cfg.get('export_resume_dir'):
            receipt = cfg['merge_resume_receipt']
            if receipt['plan'] != cfg['merge_plan'] or receipt['adapter_sha256'] != file_sha(source / 'adapter/adapter_model.safetensors'):
                raise ValueError('Saved intermediate does not match this adapter and pinned base')
            finetune_exports.validate_model(Path(cfg['export_resume_dir']))
        elif '--quantize' not in sys.argv:
            merge(cfg, source, out)
            os.execv(sys.executable, [sys.executable, __file__, str(config_path), '--quantize'])
        quantize_and_publish(cfg, source, out)
    finally:
        chown_tree(out, cfg)


if __name__ == '__main__':
    main()
