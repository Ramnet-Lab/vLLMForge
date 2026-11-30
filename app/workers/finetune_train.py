"""Unsloth SFT/QLoRA trainer — runs inside the finetune image, never on the host.

Everything the run needs arrives in one JSON file (argv[1]) that the dashboard
writes next to the outputs, so the router never assembles a shell command and a
run can be reproduced by hand with `docker run ... python /worker/finetune_train.py
/out/config.json`.

Two lines are contracts with `app.finetune`'s log parser: `@@PROGRESS@@ {json}`
once per trainer log event, and a single closing `@@RESULT@@ {json}`. tqdm's own
bars still go to stdout for the log pane, but nothing structured is scraped from
them — they are carriage-return redraws and interleave badly.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# isort: off
# Unsloth patches trl/transformers/peft at import time and warns then silently
# deoptimises if it loses the race, so it goes first and stays first.
import unsloth  # noqa: F401
from unsloth import FastLanguageModel
from datasets import load_dataset
from transformers import EarlyStoppingCallback, TrainerCallback
from trl import SFTConfig, SFTTrainer
# isort: on

try:  # Direct container entrypoint vs package imports in tests.
    from finetune_policy import split_indices
    import finetune_exports
    from nvfp4_plan import plan_merge
except ModuleNotFoundError:
    from app.workers.finetune_policy import split_indices
    from app.workers import finetune_exports
    from app.workers.nvfp4_plan import plan_merge

PROGRESS = "@@PROGRESS@@"
RESULT = "@@RESULT@@"

SHAREGPT_KEYS = ("from", "value")
MESSAGE_COLUMNS = ("messages", "conversations", "conversation", "chat")


def emit(tag: str, payload: dict[str, Any]) -> None:
    print(f"{tag} {json.dumps(payload)}", flush=True)


def phase(name: str) -> None:
    print(f"[finetune] {name}", flush=True)
    emit(PROGRESS, {"phase": name})


def load_model(cfg: dict[str, Any]):
    dtype = cfg.get("dtype") or "auto"
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model"],
        revision=(cfg.get("merge_plan") or {}).get("source_revision") or "main",
        max_seq_length=int(cfg["max_seq_length"]),
        dtype=None if dtype == "auto" else dtype,
        load_in_4bit=bool(cfg.get("load_in_4bit", True)),
        full_finetuning=bool(cfg.get("full_finetuning", False)),
        token=os.environ.get("HF_TOKEN") or None,
    )
    if cfg.get("chat_template_override") is not None:
        tokenizer.chat_template = cfg["chat_template_override"]
    if cfg.get("full_finetuning"):
        return model, tokenizer
    model = FastLanguageModel.get_peft_model(
        model,
        r=int(cfg["r"]),
        target_modules=list(cfg["target_modules"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]),
        bias=cfg.get("bias", "none"),
        use_gradient_checkpointing=cfg.get("use_gradient_checkpointing", "unsloth"),
        random_state=int(cfg["seed"]),
        use_rslora=bool(cfg.get("use_rslora", False)),
        max_seq_length=int(cfg["max_seq_length"]),
    )
    return model, tokenizer


def _standardize(dataset):
    """ShareGPT from/value rows -> role/content, under whichever name unsloth uses."""
    from unsloth import chat_templates

    standardize = getattr(chat_templates, "standardize_data_formats", None)
    if standardize is None:
        standardize = chat_templates.standardize_sharegpt
    return standardize(dataset)


def build_dataset(cfg: dict[str, Any], tokenizer):
    spec = cfg["dataset"]
    split = spec.get("split") or "train"
    if spec["source"] == "local":
        dataset = load_dataset("json", data_files=spec["reference"], split=split)
    else:
        dataset = load_dataset(spec["reference"], spec.get("config") or None, split=split)

    limit = int(spec.get("max_rows") or 0)
    if limit and limit < len(dataset):
        dataset = dataset.select(range(limit))

    columns = list(dataset.column_names)
    text_field = spec.get("text_field") or "text"
    if text_field in columns:
        phase(f"dataset ready: {len(dataset)} rows, plain text column '{text_field}'")
        return dataset, text_field

    messages_field = spec.get("messages_field") or next(
        (c for c in MESSAGE_COLUMNS if c in columns), ""
    )
    if messages_field not in columns:
        raise SystemExit(
            f"dataset has no '{text_field}' column and no conversation column; "
            f"available columns: {', '.join(columns)}"
        )

    first = dataset[0][messages_field]
    if first and isinstance(first[0], dict) and all(k in first[0] for k in SHAREGPT_KEYS):
        if messages_field != "conversations":
            dataset = dataset.rename_column(messages_field, "conversations")
        dataset = _standardize(dataset)
        messages_field = "conversations"
        columns = list(dataset.column_names)

    if cfg.get("chat_template"):
        from unsloth.chat_templates import get_chat_template

        tokenizer = get_chat_template(tokenizer, chat_template=cfg["chat_template"])
    if not getattr(tokenizer, "chat_template", None):
        raise SystemExit(
            "the dataset is conversational but the tokenizer has no chat template; "
            "set chat_template in the config"
        )

    def render(batch: dict[str, list]) -> dict[str, list]:
        return {
            "text": [
                tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False)
                for convo in batch[messages_field]
            ]
        }

    dataset = dataset.map(render, batched=True, remove_columns=columns)
    phase(f"dataset ready: {len(dataset)} rows, chat template applied to '{messages_field}'")
    return dataset, "text"


class ProgressCallback(TrainerCallback):
    """One structured line per trainer log event; elapsed lets the host compute an ETA."""

    def __init__(self) -> None:
        self.started = time.monotonic()

    def on_train_begin(self, args, state, control, **kwargs) -> None:
        self.started = time.monotonic()

    def on_epoch_end(self, args, state, control, **kwargs) -> None:
        if control.should_evaluate:
            phase("validating")

    def on_log(self, args, state, control, logs=None, **kwargs) -> None:
        emit(
            PROGRESS,
            {
                "step": state.global_step,
                "total_steps": state.max_steps,
                "elapsed": round(time.monotonic() - self.started, 2),
                **(logs or {}),
            },
        )


def train(cfg: dict[str, Any], model, tokenizer, dataset, text_field: str, out: Path):
    # Enforce here as well as in the API: replayed/older configs cannot disable it.
    if cfg.get("validation_split", 0.2) != 0.2 or cfg.get("split_seed", 3407) != 3407:
        raise ValueError("Training requires the fixed 80/20 validation policy")
    train_ids, val_ids, split = split_indices(dataset[text_field])
    (out / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    emit(PROGRESS, {"phase": "training", **{key: split[key] for key in
         ("train_rows", "validation_rows", "validation_split")}})
    max_steps = int(cfg.get("max_steps") or 0)
    args = SFTConfig(
        output_dir=str(out / "checkpoints"),
        per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(cfg["gradient_accumulation_steps"]),
        warmup_steps=int(cfg["warmup_steps"]),
        max_steps=max_steps if max_steps > 0 else -1,
        num_train_epochs=float(cfg["num_train_epochs"]),
        learning_rate=float(cfg["learning_rate"]),
        optim=cfg["optim"],
        weight_decay=float(cfg["weight_decay"]),
        lr_scheduler_type=cfg["lr_scheduler_type"],
        seed=int(cfg["seed"]),
        logging_steps=int(cfg["logging_steps"]),
        max_length=int(cfg["max_seq_length"]),
        dataset_text_field=text_field,
        eval_strategy="epoch",
        per_device_eval_batch_size=1,
        eval_accumulation_steps=1,
        prediction_loss_only=True,
        save_strategy="epoch",
        save_total_limit=2,
        save_only_model=True,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset.select(train_ids),
        eval_dataset=dataset.select(val_ids),
        args=args,
        callbacks=[ProgressCallback(), EarlyStoppingCallback(
            early_stopping_patience=max(1, int(cfg.get("early_stopping_patience", 3)))
        )],
    )
    result = trainer.train()
    if (trainer.state.best_metric is None or not math.isfinite(trainer.state.best_metric)
            or not trainer.state.best_model_checkpoint):
        raise RuntimeError("Training ended without a validated best checkpoint; refusing to export")
    validation = {
        "train_rows": split["train_rows"], "validation_rows": split["validation_rows"],
        "validation_split": 0.2, "split_seed": 3407,
        "best_eval_loss": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "stopped_early": trainer.state.global_step < trainer.state.max_steps,
    }
    result.metrics.update(validation)
    emit(PROGRESS, validation)
    return result


def save(cfg: dict[str, Any], model, tokenizer, out: Path, destination=None, metrics=None) -> dict[str, Any]:
    """Write the artefacts the export option asks for.

    adapter and merged_16bit have both been run on this box. merged_4bit and
    gguf are wired from Unsloth's documented API but are NOT verified here, and
    gguf additionally needs llama.cpp, which the NGC base image does not ship —
    Unsloth would have to fetch and build it at save time on aarch64.
    """
    artefacts: dict[str, Any] = {}
    export = cfg.get("export", "adapter")

    if cfg.get("full_finetuning"):
        target = out / "model"
        model.save_pretrained(str(target))
        tokenizer.save_pretrained(str(target))
        return {"model_dir": str(target), "export": "full"}

    adapter = out / "adapter"
    model.save_pretrained(str(adapter))
    tokenizer.save_pretrained(str(adapter))
    artefacts["adapter_dir"] = str(adapter)
    config_path = adapter / "adapter_config.json"
    if config_path.exists():
        adapter_config = json.loads(config_path.read_text())
        # The base recorded here is the bnb-4bit repo unsloth actually loaded;
        # vLLM cannot serve that, which is the whole reason the host surfaces it.
        artefacts["adapter_base_model"] = adapter_config.get("base_model_name_or_path", "")
        artefacts["lora_rank"] = adapter_config.get("r")

    if export in ("merged_16bit", "merged_4bit"):
        phase(f"exporting {export}")
        merged = destination[0] if destination else out / export
        model.save_pretrained_merged(str(merged), tokenizer, save_method=export, maximum_memory_usage=0.5)
        if destination:
            phase("publishing model to Forge")
            artefacts["model_store"] = finetune_exports.publish(destination, cfg, metrics or {})
            chown_tree(destination[1], int(cfg.get("uid", -1)), int(cfg.get("gid", -1)))
        artefacts["merged_dir"] = artefacts.get("model_store", {}).get("path", str(merged))
    elif export == "gguf":
        phase("exporting gguf")
        gguf = out / "gguf"
        model.save_pretrained_gguf(
            str(gguf), tokenizer, quantization_method=cfg.get("gguf_quant", "q4_k_m")
        )
        artefacts["gguf_dir"] = str(gguf)
        artefacts["gguf_files"] = sorted(p.name for p in gguf.glob("*.gguf"))

    artefacts["export"] = export
    return artefacts


def chown_tree(path: Path, uid: int, gid: int) -> None:
    """Containers run as root here, so hand the artefacts back to the dashboard user."""
    if uid < 0 or gid < 0:
        return
    for root, dirs, files in os.walk(path):
        for name in (*dirs, *files):
            with contextlib.suppress(OSError):
                os.chown(os.path.join(root, name), uid, gid)
    with contextlib.suppress(OSError):
        os.chown(path, uid, gid)


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: finetune_train.py <config.json>", file=sys.stderr)
        return 2
    cfg = json.loads(Path(sys.argv[1]).read_text())
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    # Resolve the original base before spending GPU time on training.
    plan = cfg.get("merge_plan") or plan_merge(cfg, cache_dir="/hf/hub", token=os.getenv("HF_TOKEN"))
    if plan:
        cfg["merge_plan"] = plan
        Path(sys.argv[1]).write_text(json.dumps(cfg, indent=2))
    try:
        phase(f"loading {cfg['model']}")
        model, tokenizer = load_model(cfg)
        phase("preparing dataset")
        dataset, text_field = build_dataset(cfg, tokenizer)
        phase("training")
        result = train(cfg, model, tokenizer, dataset, text_field, out)
        phase("saving")
        if plan:
            # Save the validated best adapter before changing model precision.
            save({**cfg, "export": "adapter"}, model, tokenizer, out)
            with (out / "export-data.jsonl").open("w") as stream:
                for text in dataset[text_field]:
                    stream.write(json.dumps({"text": text}) + "\n")
            (out / "export-receipt.json").write_text(json.dumps({"metrics": result.metrics, "plan": plan}, indent=2))
            chown_tree(out, int(cfg.get("uid", -1)), int(cfg.get("gid", -1)))
            # exec releases all training allocations, including compiled-model references.
            os.execv(sys.executable, [sys.executable, str(Path(__file__).with_name("nvfp4_export.py")), sys.argv[1]])
        reservation = (finetune_exports.reserve_destination(cfg["model_store_dir"], cfg["output_model_name"])
                       if cfg.get("output_model_name") else contextlib.nullcontext(None))
        with reservation as destination:
            artefacts = save(cfg, model, tokenizer, out, destination, result.metrics)
            emit(RESULT, {"model": cfg["model"], "metrics": dict(result.metrics or {}), **artefacts})
    finally:
        chown_tree(out, int(cfg.get("uid", -1)), int(cfg.get("gid", -1)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
