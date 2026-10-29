"""Unit and integration tests for elastic pointwise distillation dataset resumption."""

import os
import pytest
import logging
import torch
from unittest.mock import MagicMock
from torch.utils.data import DataLoader
from torchdata.stateful_dataloader import StatefulDataLoader

from xpmir.letor.distillation.pointwise import PreShuffledPointwiseDataset
from xpm_torch.datasets import InfiniteDataset, TransformDataset
from xpm_torch.trainers import LossTrainer
from xpm_torch.trainers.context import TrainerContext, TrainState


class DummyRecordBuilder:
    def _build_sample(self, record):
        return record


def dummy_collate(batch):
    return batch


class ConcreteLossTrainer(LossTrainer):
    def train_batch(self, records):
        pass


def test_elastic_resumption_continuous_samples_multi_gpu():
    """Verify that multi-GPU pointwise iteration yields contiguous, non-overlapping global batches,

    and changing GPU topology (2 GPUs -> 4 GPUs -> 1 GPU) resumes with zero duplicates and zero skips.
    """
    total_samples = 500
    data = list(range(total_samples))
    GBS = 8
    builder = DummyRecordBuilder()

    # --- Phase 1: 2 GPUs (ranks 0, 1), GBS=8, local_bs=4 ---
    ds_rank0 = PreShuffledPointwiseDataset(data, builder, global_batch_size=GBS)
    ds_rank1 = PreShuffledPointwiseDataset(data, builder, global_batch_size=GBS)

    # Shard 0/2 is rank 0, Shard 1/2 is rank 1
    it0 = ds_rank0.iter_shard(shard_id=0, num_shards=2)
    it1 = ds_rank1.iter_shard(shard_id=1, num_shards=2)

    seen_phase1 = []
    for step in range(5):
        b0 = [next(it0) for _ in range(4)]
        b1 = [next(it1) for _ in range(4)]
        seen_phase1.extend(b0 + b1)

    # In 5 steps of GBS=8, exactly samples 0..39 must be consumed
    assert seen_phase1 == list(range(40))

    # --- Phase 2: Relaunch from step 5 on 4 GPUs (ranks 0, 1, 2, 3), GBS=8, local_bs=2 ---
    checkpoint_step = 5
    iterators_4gpus = []
    for r in range(4):
        ds_r = PreShuffledPointwiseDataset(data, builder, global_batch_size=GBS)
        ds_r.set_resume_step(checkpoint_step)
        iterators_4gpus.append(ds_r.iter_shard(shard_id=r, num_shards=4))

    seen_phase2 = []
    for step in range(5, 8):
        combined_batch = []
        for it in iterators_4gpus:
            batch_r = [next(it) for _ in range(2)]
            combined_batch.extend(batch_r)
        seen_phase2.extend(combined_batch)

    # Steps 5, 6, 7 must produce exactly samples 40..63 with zero duplicate or skipped samples
    assert seen_phase2 == list(range(40, 64))

    # --- Phase 3: Relaunch from step 8 on 1 GPU, GBS=8, local_bs=8 ---
    ds_1gpu = PreShuffledPointwiseDataset(data, builder, global_batch_size=GBS)
    ds_1gpu.set_resume_step(8)
    it_1gpu = ds_1gpu.iter_shard(shard_id=0, num_shards=1)

    seen_phase3 = []
    for step in range(8, 11):
        b = [next(it_1gpu) for _ in range(8)]
        seen_phase3.extend(b)

    # Steps 8, 9, 10 must produce exactly samples 64..87
    assert seen_phase3 == list(range(64, 88))


def test_preshuffled_dataset_logging(caplog):
    """Verify that worker initialization logs rank, worker, global step, and sample offset."""
    data = list(range(1000))
    builder = DummyRecordBuilder()
    ds = PreShuffledPointwiseDataset(data, builder, global_batch_size=16)
    ds.set_resume_step(347536)

    with caplog.at_level(logging.INFO):
        it = ds.iter_shard(shard_id=1, num_shards=2)
        # Yield one sample to trigger iter_shard
        next(it)

    assert "[PreShuffledPointwiseDataset] Initialized worker" in caplog.text
    assert "resuming at global step 347536" in caplog.text
    # init_offset: (347536 * 16 + 1 * 8) % 1000 = (5560576 + 8) % 1000 = 584
    assert "sample index 584 / 1000" in caplog.text


def test_wrapper_dataset_delegation():
    """Verify that InfiniteDataset and TransformDataset forward set_resume_step."""
    data = list(range(100))
    builder = DummyRecordBuilder()
    raw_ds = PreShuffledPointwiseDataset(data, builder, global_batch_size=8)
    inf_ds = InfiniteDataset(raw_ds)
    trans_ds = TransformDataset(inf_ds, transform=lambda x: x)

    trans_ds.set_resume_step(42)
    assert raw_ds.start_step == 42


def test_loss_trainer_state_dict_and_elastic_reload(tmp_path):
    """Verify LossTrainer state_dict saves global_step, world_size, num_workers,

    and load_state_dict gracefully handles topology changes and seed offsets.
    """
    data = list(range(100))
    builder = DummyRecordBuilder()
    raw_ds = PreShuffledPointwiseDataset(data, builder, global_batch_size=8)

    trainer = ConcreteLossTrainer()
    trainer.batch_size = 8
    trainer.num_workers = 2

    # Mock TrainerContext
    mock_context = MagicMock()
    mock_state = MagicMock()
    mock_state.steps = 1500
    mock_context.state = mock_state
    mock_context.fabric = None
    mock_context.get_local_batch_size = lambda bs: bs
    trainer.context = mock_context

    trainer._create_dataloader(raw_ds, collate_fn=dummy_collate)

    # 1. Test state_dict
    sd = trainer.state_dict()
    assert sd["global_step"] == 1500
    assert sd["num_workers"] == 2
    assert "dataloader" in sd

    # 2. Test load_state_dict on fresh trainer with SAME topology
    trainer2 = ConcreteLossTrainer()
    trainer2.batch_size = 8
    trainer2.num_workers = 2
    trainer2.context = mock_context
    raw_ds2 = PreShuffledPointwiseDataset(data, builder, global_batch_size=8)
    trainer2._create_dataloader(raw_ds2, collate_fn=dummy_collate)

    trainer2.load_state_dict(sd)
    assert raw_ds2.start_step == 1500

    # 3. Test load_state_dict with CHANGED topology (e.g. world_size 2 -> 4)
    sd_changed = dict(sd)
    sd_changed["world_size"] = 2
    sd_changed["global_step"] = 2000

    trainer3 = ConcreteLossTrainer()
    trainer3.batch_size = 8
    trainer3.num_workers = 2
    trainer3.context = mock_context
    raw_ds3 = PreShuffledPointwiseDataset(data, builder, global_batch_size=8)
    trainer3._create_dataloader(raw_ds3, collate_fn=dummy_collate)

    # Simulate running on world_size 4
    os.environ["WORLD_SIZE"] = "4"
    try:
        trainer3.load_state_dict(sd_changed)
        # Dataset must still receive global_step=2000 despite topology change
        assert raw_ds3.start_step == 2000
    finally:
        os.environ.pop("WORLD_SIZE", None)

    # 4. Test legacy checkpoint without global_step in state dict
    legacy_sd = {"dataloader": {}}
    mock_context.state.steps = 347536
    trainer4 = ConcreteLossTrainer()
    trainer4.batch_size = 8
    trainer4.num_workers = 2
    trainer4.context = mock_context
    raw_ds4 = PreShuffledPointwiseDataset(data, builder, global_batch_size=8)
    trainer4._create_dataloader(raw_ds4, collate_fn=dummy_collate)

    trainer4.load_state_dict(legacy_sd)
    assert raw_ds4.start_step == 347536
    raw_ds4 = PreShuffledPointwiseDataset(data, builder, global_batch_size=8)
    trainer4._create_dataloader(raw_ds4, collate_fn=lambda x: x)

    trainer4.load_state_dict(legacy_sd)
    assert raw_ds4.start_step == 347536


def test_trainstate_loads_info_json_first(tmp_path):
    """Verify TrainState.load loads info.json before trainer.load_state_dict,

    so self.steps is available during dataloader restoration.
    """
    save_dir = tmp_path / "epoch-00000200"
    save_dir.mkdir()

    # Write info.json with steps=347536
    import json
    with (save_dir / "info.json").open("wt") as fp:
        json.dump({"epoch": 200, "steps": 347536}, fp)

    # Create model dir
    (save_dir / "model").mkdir()

    # Save mock trainer.pth and optimizer.pth
    torch.save({"dataloader": {}}, save_dir / "trainer.pth")
    torch.save({"optimizers": [], "scaler": None, "scheduler_steps": 347536}, save_dir / "optimizer.pth")

    observed_steps_during_trainer_load = []

    class MockTrainer:
        def __init__(self, trainstate_ref):
            self.trainstate_ref = trainstate_ref

        def load_state_dict(self, sd):
            observed_steps_during_trainer_load.append(self.trainstate_ref[0].steps)

        def state_dict(self):
            return {}

    class MockOptimizer:
        def load_state_dict(self, sd):
            pass

        def state_dict(self):
            return {}

    class MockModel:
        def load_model(self, path):
            pass

        def load_state_dict(self, sd):
            pass

        def save_model(self, path):
            pass

    ref = []
    trainer = MockTrainer(ref)
    state = TrainState(MockModel(), trainer, MockOptimizer())
    ref.append(state)

    state.load(save_dir)

    assert state.steps == 347536
    assert observed_steps_during_trainer_load == [347536], (
        f"Expected steps to be 347536 during trainer.load_state_dict, but was {observed_steps_during_trainer_load}"
    )
