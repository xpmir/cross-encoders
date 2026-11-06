"""Unit and integration tests for SAE integration within micev2_training."""

from unittest.mock import MagicMock, patch

import yaml
from experimaestro.experiments.grid import generate_grid
from experimaestro.utils.config import validate_attrs
from xpm_torch.configuration import FabricConfiguration
from experimaestro import RunMode

from MICE.experiments.micev2_training import MiceV2_FineTuning, build_mice_v2
from MICE.experiments.sae_training import train_mice_sae
from MICE.modeling.mice import MICEQueryDocTokenizer
from MICE.modeling.mice_v2.modernbert_xpm import (
    InitMiceWithSAE,
    ModernBertMiceScorer,
    SaeConfig as ModernBertSaeConfig,
)
from MICE.sae.config import SAERecipeConfig, SAERecipeTaskConfig, SaeConfig
from MICE.sae.tasks import SAETokenCache, TrainSAE


def test_sae_config_build_sae_config():
    """Verify that unified SaeConfig produces a valid ModernBertSaeConfig."""
    cfg = SaeConfig(features=16384, k=16, backend="native", normalize_reconstruction=True)
    model_sae = cfg.build_sae_config()

    assert isinstance(model_sae, ModernBertSaeConfig)
    assert model_sae.features == 16384
    assert model_sae.k == 16
    assert model_sae.backend == "native"
    assert model_sae.normalize_reconstruction is True

    # Default should be False
    cfg_default = SaeConfig()
    model_sae_default = cfg_default.build_sae_config()
    assert model_sae_default.normalize_reconstruction is False


def test_sae_recipe_config_to_task_config():
    """Verify that SAERecipeConfig converts cleanly to task-level SAERecipeTaskConfig."""
    recipe = SAERecipeConfig(
        dataset_source="custom.corpus",
        max_cached_tokens=50_000,
        batch_size=512,
        lr=1e-4,
        epochs=5,
    )
    task_config = recipe.to_task_config(
        load_from_experiment="test_checkpoint",
        sae_config=ModernBertSaeConfig.C(features=4096, k=16),
    )

    assert isinstance(task_config, SAERecipeTaskConfig)
    assert task_config.load_from_experiment == "test_checkpoint"
    assert task_config.dataset_source == "custom.corpus"
    assert task_config.max_cached_tokens == 50_000
    assert task_config.batch_size == 512
    assert task_config.lr == 1e-4
    assert task_config.epochs == 5
    assert task_config.sae.features == 4096
    assert task_config.sae.k == 16


def test_build_mice_v2_with_sae_source(tmp_path):
    """Verify build_mice_v2 creates InitMiceWithSAE when sae_source and sae config are provided."""
    dummy_token_cache = SAETokenCache.C(
        path=tmp_path / "cache",
        d_model=768,
        total_tokens=1000,
    )
    dummy_train_sae = TrainSAE.C(
        token_cache=dummy_token_cache,
        recipe=SAERecipeTaskConfig.C(load_from_experiment="dummy_model"),
        fabric_config=FabricConfiguration.C(),
    )

    cfg = MiceV2_FineTuning(
        base="dummy-backbone",
        freeze_bottom_layers=True,
        freeze_sae=True,
        sae=SaeConfig(features=8192, k=16),
    )

    dummy_scorer = ModernBertMiceScorer.C(
        hf_id="dummy",
        tokenizer=MICEQueryDocTokenizer.C(),
        n_contextualization_layers=12,
    )
    with patch("MICE.experiments.micev2_training.get_default_max_len", return_value=512), \
         patch("MICE.experiments.micev2_training.mice_v2_scorer", return_value=(dummy_scorer, [])):
        scorer, init_tasks = build_mice_v2(cfg, sae_source=dummy_train_sae)

    assert scorer is dummy_scorer
    assert len(init_tasks) == 1
    init_task = init_tasks[0]
    assert isinstance(init_task, InitMiceWithSAE)
    assert init_task.sae_source is dummy_train_sae
    assert init_task.freeze_bottom_layers is True
    assert init_task.freeze_sae is True


def test_train_mice_sae_signature_and_tags(tmp_path):
    """Verify train_mice_sae executes and returns a properly tagged TrainSAE task."""
    dummy_token_cache = MagicMock(spec=SAETokenCache)

    helper = MagicMock()
    helper.xp.run_mode = RunMode.NORMAL

    recipe = SAERecipeConfig(
        dataset_source="custom.dataset",
        max_cached_tokens=10_000,
        batch_size=256,
    )

    launcher_mock = MagicMock()
    mock_task = MagicMock()
    mock_task.tag.return_value = mock_task
    mock_task.submit.return_value = mock_task
    mock_task.logpath = tmp_path / "train_sae_log"

    with patch("MICE.experiments.sae_training.TrainSAE.C", return_value=mock_task) as mock_train_sae_c:
        train_task = train_mice_sae(
            helper=helper,
            recipe=recipe,
            tokens_task=dummy_token_cache,
            load_from_experiment="mice_base_checkpoint",
            model_loader=None,
            sae_model_config=ModernBertSaeConfig.C(features=4096, k=16),
            fabric_config=FabricConfiguration.C(),
            launcher=launcher_mock,
            cfg_tags={"sae.k": 16, "sae.features": 4096},
        )

    assert train_task is mock_task
    mock_train_sae_c.assert_called_once()
    mock_task.tag.assert_any_call("model", "mice_base_checkpoint")
    mock_task.tag.assert_any_call("sae.k", "16")
    mock_task.tag.assert_any_call("sae.features", "4096")
    mock_task.submit.assert_called_once_with(launcher=launcher_mock)
    helper.tensorboard_service.add.assert_called_once_with(mock_task, mock_task.logpath)




def test_micev2_sae_joint_yaml_validation():
    """Verify that experiments/mice_v2/micev2_ettin_150m_sparse_sae.yaml validates cleanly."""
    from pathlib import Path

    yaml_path = (
        Path(__file__).parent.parent
        / "experiments"
        / "mice_v2"
        / "micev2_ettin_150m_sparse_sae.yaml"
    )
    assert yaml_path.exists(), f"YAML file not found at {yaml_path}"

    with open(yaml_path) as f:
        data = yaml.safe_load(f)

    raw_cfg = validate_attrs(MiceV2_FineTuning, data)
    configs, tags = generate_grid(raw_cfg)

    assert len(configs) >= 1
    assert len(tags) >= 1

    # Verify each configuration has proper SAE settings
    for cfg in configs:
        assert cfg.sae is not None
        assert cfg.sae.train is True
        assert cfg.sae.features == 32768
        assert cfg.sae.recipe.batch_size == 4096
        assert cfg.sae.recipe.lr == 3.0e-4
        assert cfg.sae.recipe.epochs == 10
        assert cfg.freeze_sae is True
        assert cfg.freeze_bottom_layers is True
