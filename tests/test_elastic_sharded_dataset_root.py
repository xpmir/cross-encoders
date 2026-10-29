"""Tests for root ShardedIterableDataset: error contracts, warnings, and elastic sharding."""

import logging
import pytest
import numpy as np
import torch
from unittest.mock import MagicMock
from xpm_torch.datasets import (
    ShardedIterableDataset,
    IndexedDataset,
    InfiniteDataset,
    TransformDataset,
)
from xpm_torch.trainers import LossTrainer


def dummy_collate(batch):
    return batch


# --- Error and Warning Contract Tests ---


def test_missing_implementation_raises_not_implemented():
    """Child class without source and without iter_shard must raise NotImplementedError."""
    class EmptyChildDataset(ShardedIterableDataset):
        pass

    ds = EmptyChildDataset()
    with pytest.raises(NotImplementedError) as exc_info:
        it = ds.iter_shard(shard_id=0, num_shards=1)
        next(it)
    assert "does not implement `iter_shard(shard_id, num_shards)`" in str(exc_info.value)


def test_invalid_global_batch_size_raises_value_error():
    """global_batch_size <= 0 must raise ValueError."""
    with pytest.raises(ValueError, match="`global_batch_size` must be a positive integer"):
        ShardedIterableDataset(source=[1, 2, 3], global_batch_size=0)

    ds = ShardedIterableDataset(source=[1, 2, 3], global_batch_size=4)
    with pytest.raises(ValueError, match="`global_batch_size` must be positive"):
        ds.global_batch_size = -1


def test_empty_source_raises_value_error():
    """Empty source (len=0) must raise ValueError."""
    ds = ShardedIterableDataset(source=[])
    with pytest.raises(ValueError, match="Cannot shard an empty dataset"):
        it = ds.iter_shard(shard_id=0, num_shards=1)
        next(it)


def test_non_indexable_source_raises_type_error():
    """Non-indexable source (e.g. set or generator) must raise TypeError."""
    ds = ShardedIterableDataset(source={1, 2, 3})
    with pytest.raises(TypeError, match="must be an indexable sequence"):
        it = ds.iter_shard(shard_id=0, num_shards=1)
        next(it)


def test_invalid_sharding_bounds_raise_value_error():
    """num_shards <= 0 or shard_id out of range must raise ValueError."""
    ds = ShardedIterableDataset(source=[1, 2, 3, 4])
    with pytest.raises(ValueError, match="`num_shards` must be >= 1"):
        ds.decompose_shard(shard_id=0, num_shards=0)

    with pytest.raises(ValueError, match="`shard_id` .* out of bounds"):
        ds.decompose_shard(shard_id=2, num_shards=2)

    with pytest.raises(ValueError, match="`shard_id` .* out of bounds"):
        ds.decompose_shard(shard_id=-1, num_shards=2)


def test_custom_iter_shard_without_step_update_warns(caplog):
    """Custom streaming subclass that yields items without updating _current_step must warn on state_dict."""
    class CustomStreamingDataset(ShardedIterableDataset):
        def iter_shard(self, shard_id: int, num_shards: int):
            for i in range(10):
                yield i

    ds = CustomStreamingDataset()
    # Iterate through __iter__ so _items_yielded is incremented
    it = iter(ds)
    for _ in range(5):
        next(it)

    with caplog.at_level(logging.WARNING):
        sd = ds.state_dict()

    assert "Yielded 5 items, but `self._current_step` was never updated" in caplog.text
    assert sd == {"step": 0}


def test_load_state_dict_validation_and_warnings(caplog):
    """load_state_dict must validate dict type and warn when 'step' is missing."""
    ds = ShardedIterableDataset(source=[1, 2, 3])

    with pytest.raises(TypeError, match="Expected state to be a dict"):
        ds.load_state_dict("invalid")

    with caplog.at_level(logging.WARNING):
        ds.load_state_dict({"other_key": 123})

    assert "`step` key missing in loaded state dict" in caplog.text


# --- Root Elastic Sharding Functionality Tests ---


def test_root_sharded_iterable_dataset_direct_multi_gpu():
    """Test ShardedIterableDataset instantiated directly with source produces exact elastic multi-GPU batches."""
    data = list(range(100))
    GBS = 8

    # 2 GPUs, 2 ranks
    ds0 = ShardedIterableDataset(source=data, global_batch_size=GBS)
    ds1 = ShardedIterableDataset(source=data, global_batch_size=GBS)

    it0 = ds0.iter_shard(shard_id=0, num_shards=2)
    it1 = ds1.iter_shard(shard_id=1, num_shards=2)

    seen_phase1 = []
    for _ in range(3):
        b0 = [next(it0) for _ in range(4)]
        b1 = [next(it1) for _ in range(4)]
        seen_phase1.extend(b0 + b1)

    assert seen_phase1 == list(range(24))

    # Resume at step 3 on 4 GPUs
    ds_4gpus = []
    for r in range(4):
        d = ShardedIterableDataset(source=data, global_batch_size=GBS)
        d.set_resume_step(3)
        ds_4gpus.append(d.iter_shard(shard_id=r, num_shards=4))

    seen_phase2 = []
    for _ in range(3, 6):
        for it in ds_4gpus:
            seen_phase2.extend([next(it) for _ in range(2)])

    assert seen_phase2 == list(range(24, 48))


def test_root_sharded_iterable_dataset_with_numpy_and_sample_builder():
    """Test with NumPy array and sample builder function."""
    arr = np.arange(50)
    builder = lambda x: f"item_{x}"
    ds = ShardedIterableDataset(source=arr, sample_builder=builder, global_batch_size=4)
    it = ds.iter_shard(shard_id=0, num_shards=1)
    batch = [next(it) for _ in range(4)]
    assert batch == ["item_0", "item_1", "item_2", "item_3"]


def test_indexed_dataset_elastic():
    """Test IndexedDataset inherits elastic sharding from ShardedIterableDataset."""
    data = list(range(100))
    ds = IndexedDataset(source=data, global_batch_size=4)
    ds.set_resume_step(10)
    it = ds.iter_shard(shard_id=0, num_shards=1)
    batch = [next(it) for _ in range(4)]
    assert batch == [40, 41, 42, 43]


def test_wrapper_global_batch_size_propagation():
    """Test InfiniteDataset and TransformDataset propagate global_batch_size to inner dataset."""
    raw = ShardedIterableDataset(source=list(range(50)), global_batch_size=4)
    inf = InfiniteDataset(raw)
    trans = TransformDataset(inf, transform=lambda x: x)

    assert trans.global_batch_size == 4
    trans.global_batch_size = 16
    assert raw.global_batch_size == 16
    assert inf.global_batch_size == 16


def test_loss_trainer_auto_configures_global_batch_size():
    """Test LossTrainer._create_dataloader automatically configures dataset.global_batch_size."""
    raw = ShardedIterableDataset(source=list(range(50)), global_batch_size=1)
    inf = InfiniteDataset(raw)

    class ConcreteLossTrainer(LossTrainer):
        def train_batch(self, records):
            pass

    trainer = ConcreteLossTrainer()
    trainer.batch_size = 32
    trainer.num_workers = 0

    trainer._create_dataloader(inf, collate_fn=dummy_collate)
    assert raw.global_batch_size == 32
