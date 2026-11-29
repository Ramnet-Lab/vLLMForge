"""Holdout leakage, API enforcement, and validation result transport."""
import json

import pytest
from pydantic import ValidationError

from app.finetune import FinetuneConfig, parse_progress
from app.workers.finetune_policy import split_indices


@pytest.mark.parametrize("count,validation", [(5, 1), (6, 2), (10, 2), (100, 20), (101, 21)])
def test_partition_is_complete_disjoint_and_twenty_percent(count, validation):
    texts = [f"Distinct example {i}" for i in range(count)]
    train, val, manifest = split_indices(texts)
    assert len(val) == validation
    assert len(train) == count - validation
    assert not set(train) & set(val)
    assert sorted(train + val) == list(range(count))
    assert not set(manifest["train_sha256"]) & set(manifest["validation_sha256"])


def test_reordering_or_retraining_does_not_move_examples_between_partitions():
    texts = [f"Distinct example {i}" for i in range(100)]
    original = split_indices(texts)
    reordered = split_indices(list(reversed(texts)))
    assert original[2] == reordered[2]
    assert original == split_indices(texts)


def test_whitespace_duplicate_cannot_leak_into_validation():
    with pytest.raises(ValueError, match="duplicate"):
        split_indices(["Repeated example", "Repeated  example", "a", "b", "c"])


@pytest.mark.parametrize("texts", [[], ["a", "b", "c", "d"], ["a", "b", "c", "d", " "]])
def test_invalid_or_too_small_datasets_are_rejected(texts):
    with pytest.raises(ValueError):
        split_indices(texts)


@pytest.mark.parametrize("override", [
    {"validation_split": 0}, {"validation_split": 0.1}, {"split_seed": 42},
    {"eval_strategy": "no"}, {"early_stopping_patience": 0},
])
def test_api_cannot_disable_validation(override):
    with pytest.raises(ValidationError):
        FinetuneConfig(**override)


def test_old_recipes_get_mandatory_validation_defaults():
    cfg = FinetuneConfig(model="test/model").model_dump()
    assert cfg["validation_split"] == 0.2
    assert cfg["eval_strategy"] == "epoch"
    assert cfg["early_stopping_patience"] == 3


def test_validation_history_is_separate_from_training_loss_and_tracks_best():
    progress = {"loss": 0.1, "loss_history": [[1, 0.1]], "best_eval_loss": 1.2}
    update = parse_progress('@@PROGRESS@@ ' + json.dumps({"step": 2, "eval_loss": 1.5}), progress)
    assert "loss" not in update and "loss_history" not in update
    assert update["eval_loss_history"] == [[2, 1.5]]
    assert update["best_eval_loss"] == 1.2
    progress.update(update)
    update = parse_progress('@@PROGRESS@@ {"step": 3, "eval_loss": 1.1}', progress)
    assert update["best_eval_loss"] == 1.1
    assert update["eval_loss_history"] == [[2, 1.5], [3, 1.1]]


def test_split_and_early_stop_metadata_survive_job_parser():
    data = {"train_rows": 80, "validation_rows": 20, "validation_split": 0.2,
            "best_eval_loss": 1.2, "best_checkpoint": "/out/checkpoints/checkpoint-10", "stopped_early": True}
    assert parse_progress('@@PROGRESS@@ ' + json.dumps(data), {}) == data
