import pytest
import torch
import torch.nn as nn
from unittest.mock import MagicMock
from pathlib import Path

from MICE.experiments.micev2_training import MiceV2_FineTuning, get_name_from_tags
from MICE.modeling.mice_v2.modernbert_xpm import (
    InitMICEV2FromCheckpoint,
    InitMiceWithSAE,
    InitMiceFromSlideOn,
    ValidationSparsityListener,
    EvalSparsityAccumulator,
)
from MICE.modeling.mice_v2.utility_xpm import UtilityRegularizer
from training_utils import FreezeParameterHook


class DummyUtilityPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 1)
        self.register_buffer("temperature", torch.tensor(1.0))


class DummyHFModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.utility_predictor = DummyUtilityPredictor()
        self.config = MagicMock(hard_prune_threshold=0.5, compress_dim=1.0)
        self.bottleneck = nn.Linear(16, 16)

    def freeze_utility(self):
        for p in self.utility_predictor.parameters():
            p.requires_grad = False


class DummyScorer:
    def __init__(self):
        self._initialized = True
        self.hf_model = DummyHFModel()
        self.eval_sparsity_tracker = None
        self.hard_prune_threshold = 0.5
        self.compress_dim = 1.0
        self.compress_init_option = "seed"
        self.sae_config = None

    def freeze_utility(self):
        self.hf_model.freeze_utility()

    def freeze_bottom_layers(self):
        pass

    def freeze_top_layers(self):
        pass


def test_micev2_finetuning_config_freeze_utility():
    cfg = MiceV2_FineTuning(freeze_utility=True)
    assert cfg.freeze_utility is True

    cfg_default = MiceV2_FineTuning()
    assert cfg_default.freeze_utility is False


def test_get_name_from_tags_freeze_utility():
    cfg = MiceV2_FineTuning(freeze_utility=True)
    tags = {"freeze_utility": True, "base": "ettin-150m"}
    name = get_name_from_tags(tags, cfg)
    assert "-freezeutility" in name

    tags_nofreeze = {"freeze_utility": False, "base": "ettin-150m"}
    name_nofreeze = get_name_from_tags(tags_nofreeze, cfg)
    assert "-freezeutility" not in name_nofreeze


def test_freeze_parameter_hook_utility_predictor():
    model = DummyHFModel()
    assert all(p.requires_grad for p in model.parameters())

    context = MagicMock()
    context.model = model

    hook = FreezeParameterHook.C(pattern=r"utility_predictor")
    hook.before(context)

    assert all(not p.requires_grad for p in model.utility_predictor.parameters())


def test_build_mice_v2_with_freeze_utility():
    from MICE.experiments.micev2_training import build_mice_v2

    cfg = MiceV2_FineTuning()
    cfg.from_experiment = "VictorMorand/MiceV2-l10p4-ettin-68m"
    cfg.freeze_utility = True

    scorer, init_tasks = build_mice_v2(cfg)

    assert len(init_tasks) == 1
    init_task = init_tasks[0]
    assert isinstance(init_task, InitMICEV2FromCheckpoint)
    assert init_task.freeze_utility is True


def test_init_mice_v2_from_checkpoint_freeze_utility(tmp_path):
    scorer = DummyScorer()
    assert all(p.requires_grad for p in scorer.hf_model.parameters())

    ckpt_file = tmp_path / "model.safetensors"
    ckpt_file.touch()

    loader = MagicMock()
    loader.path = str(ckpt_file)

    task = InitMICEV2FromCheckpoint.__new__(InitMICEV2FromCheckpoint)
    task.scorer = scorer
    task.checkpoint_loader = loader
    task.freeze_utility = True
    task.freeze_bottom_layers = False
    task.freeze_top_layers = False

    # Scorer mock has load_model
    scorer.load_model = MagicMock()
    task.execute()

    assert all(not p.requires_grad for p in scorer.hf_model.utility_predictor.parameters())


def test_init_mice_with_sae_freeze_utility(tmp_path):
    scorer = DummyScorer()
    scorer.bottleneck = None
    assert all(p.requires_grad for p in scorer.hf_model.parameters())

    # Create dummy files
    mice_dir = tmp_path / "mice"
    mice_dir.mkdir()
    sae_dir = tmp_path / "sae"
    sae_dir.mkdir()
    sae_file = sae_dir / "sae.safetensors"
    import safetensors.torch
    safetensors.torch.save_file({}, str(sae_file))

    task = InitMiceWithSAE.__new__(InitMiceWithSAE)
    task.scorer = scorer
    task.mice_source = str(mice_dir)
    task.sae_source = str(sae_file)
    task.freeze_utility = True
    task.freeze_bottom_layers = False
    task.freeze_top_layers = False
    task.freeze_sae = False

    # Mock load_model
    scorer.load_model = MagicMock()
    task.execute()

    assert all(not p.requires_grad for p in scorer.hf_model.utility_predictor.parameters())


def test_validation_sparsity_listener():
    scorer = DummyScorer()
    listener = ValidationSparsityListener.C(threshold=0.5, validation_interval=2)

    learner = MagicMock()
    learner.model = scorer

    context = MagicMock()
    context.fabric = None
    context.is_global_zero.return_value = True
    # In real TrainerContext, step is a method: @contextmanager def step(self, metrics)
    context.step = lambda metrics: None
    metrics_logger = MagicMock()
    context.metrics_logger = metrics_logger

    listener.initialize(learner, context)
    assert scorer.eval_sparsity_tracker is not None

    # Epoch 1: not validation interval
    state_ep1 = MagicMock(epoch=1, step=50)
    # Simulate forward passes in eval
    u = torch.tensor([[0.2, 0.8], [0.1, 0.9]])
    scorer.eval_sparsity_tracker.update(u)
    listener(state_ep1)
    metrics_logger.log_scalar.assert_not_called()

    # Epoch 2: validation interval reached
    state_ep2 = MagicMock(epoch=2, step=100)
    listener(state_ep2)
    assert metrics_logger.log_scalar.call_count == 2
    metrics_logger.log_scalar.assert_any_call("validation/sparsity", 0.5, 100)
    metrics_logger.log_scalar.assert_any_call("validation/mean_utility", 0.5, 100)
    # Tracker should be reset
    assert scorer.eval_sparsity_tracker.total_tokens == 0


def test_eval_sparsity_accumulator_hard_concrete_zeros():
    # Hard Concrete models set threshold=0.0 where pruned tokens have exact 0.0 utility
    acc = EvalSparsityAccumulator(threshold=0.0)
    # 4 tokens: two zeros (pruned in HC), two active
    u = torch.tensor([[0.0, 0.0], [0.4, 0.6]])
    acc.update(u)
    stats, ok = acc.compute()
    assert ok is True
    assert stats["total_tokens"] == 4
    assert stats["pruned_tokens"] == 2
    assert stats["sparsity"] == 0.5
    assert stats["mean_utility"] == 0.25


def test_check_allocated_ignores_small_files(tmp_path):
    from xpm_torch.trainers.checkpoints import _check_allocated

    # Create small 1965-byte file (like trainer.pth)
    small_file = tmp_path / "trainer.pth"
    small_file.write_bytes(b"x" * 1965)

    problems = []
    _check_allocated(small_file, problems)
    assert len(problems) == 0


def test_utility_regularizer_zero_lambda():
    hook = UtilityRegularizer.C(lambda_reg=0.0, sparsity_threshold=0.5)

    info = MagicMock()
    info.metrics = MagicMock()
    model = DummyHFModel()

    utilities = torch.tensor([[0.2, 0.8], [0.3, 0.7]])
    hook(info, utilities, hf_model=model)

    # No loss should be added
    info.add_loss.assert_not_called()

    # Metrics should be added
    metric_keys = [call[0][0].key for call in info.metrics.add.call_args_list]
    assert "utility/mean" in metric_keys
    assert "utility/sparsity" in metric_keys
    assert "utility_reg" not in metric_keys
