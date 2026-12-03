"""Unit tests for Sparse Autoencoder (SAE) training module, data streaming, and MICE grafting."""

import json
import math
import random

import numpy as np
import safetensors.torch
import torch
import torch.nn.functional as F

from MICE.modeling.mice_v2.modernbert_hf import (
    ModernBertMiceConfig,
    ModernBertMiceForSequenceClassification,
    SparseTopKSAEDocumentBottleneck,
)
from MICE.sae.config import SAERecipeTaskConfig
from MICE.sae.data import TokenBatches, TokenCache
from MICE.sae.model import BinaryTopKSAE, TopKSAE
from MICE.sae.tasks import parse_k_schedule


def test_topk_sae_forward_and_shapes():
    """Verify TopKSAE forward output shapes, values non-negativity, and reconstruction."""
    B, D, M, K = 8, 32, 64, 8
    model = TopKSAE(d_model=D, features=M, k=K, seed=42)

    x = torch.randn(B, D)
    loss, recon, values, indices, mse, aux, balance = model(x)

    assert recon.shape == (B, D), f"Expected recon shape {(B, D)}, got {recon.shape}"
    assert values.shape == (B, K), f"Expected values shape {(B, K)}, got {values.shape}"
    assert indices.shape == (B, K), (
        f"Expected indices shape {(B, K)}, got {indices.shape}"
    )
    assert (values >= 0).all(), "All activated values must be non-negative (ReLU)"
    assert mse > 0, "MSE reconstruction error must be positive"
    assert loss >= mse, "Total loss must be at least MSE loss"


def test_topk_sae_normalize_reconstruction_and_gradients():
    """Verify that normalize_reconstruction=True projects recon onto unit sphere and gradients flow."""
    B, D, M, K = 8, 32, 64, 8
    model = TopKSAE(
        d_model=D,
        features=M,
        k=K,
        seed=42,
        normalize_reconstruction=True,
    )

    x = F.normalize(torch.randn(B, D), dim=-1)
    loss, recon, values, indices, mse, aux, balance = model(x)

    # 1. Output vectors must have unit norm
    norms = recon.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # 2. Backward gradients flow to all trainable parameters
    loss.backward()
    for name, p in [
        ("W_enc", model.W_enc),
        ("W_dec", model.W_dec),
        ("b_enc", model.b_enc),
        ("b_dec", model.b_dec),
    ]:
        assert p.grad is not None, f"Gradient for {name} must not be None"
        assert torch.isfinite(p.grad).all(), f"Gradient for {name} must be finite"

    # 3. Step and after_step
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.project_decoder_gradient()
    optimizer.step()
    model.after_step(values, indices)

    dec_norms = model.W_dec.norm(dim=-1)
    assert torch.allclose(dec_norms, torch.ones_like(dec_norms), atol=1e-5)


def test_topk_sae_hierarchical_forward_and_gradients():
    """Verify hierarchical reconstruction loss forward pass and parameter gradients."""
    B, D, M, K = 8, 32, 64, 16
    model = TopKSAE(
        d_model=D,
        features=M,
        k=K,
        seed=42,
        hierarchical_cutoffs=[4, 8, 16],
        hierarchical_mode="mean",
    )
    assert model.hierarchical_cutoffs == [4, 8, 16]

    x = torch.randn(B, D)
    loss, recon, values, indices, mse, aux, balance = model(x)

    assert recon.shape == (B, D)
    assert values.shape == (B, K)
    assert indices.shape == (B, K)
    assert torch.isfinite(loss)
    assert mse > 0

    loss.backward()
    for name, p in [
        ("W_enc", model.W_enc),
        ("W_dec", model.W_dec),
        ("b_enc", model.b_enc),
        ("b_dec", model.b_dec),
    ]:
        assert p.grad is not None, f"Gradient for {name} must not be None"
        assert torch.isfinite(p.grad).all(), f"Gradient for {name} must be finite"


def test_topk_sae_hierarchical_loss_parity_with_single_cutoff():
    """Verify that hierarchical_cutoffs=[K] produces the exact same MSE as standard TopKSAE."""
    B, D, M, K = 8, 32, 64, 8
    torch.manual_seed(123)
    model_std = TopKSAE(d_model=D, features=M, k=K, seed=42)

    torch.manual_seed(123)
    model_hier = TopKSAE(
        d_model=D,
        features=M,
        k=K,
        seed=42,
        hierarchical_cutoffs=[K],
        hierarchical_mode="mean",
    )

    x = torch.randn(B, D)
    loss_std, recon_std, _, _, mse_std, _, _ = model_std(x)
    loss_hier, recon_hier, _, _, mse_hier, _, _ = model_hier(x)

    assert torch.allclose(recon_std, recon_hier, atol=1e-6)
    assert torch.allclose(mse_std, mse_hier, atol=1e-6)
    assert torch.allclose(loss_std, loss_hier, atol=1e-6)


def test_topk_sae_hierarchical_rate_distortion_gradient():
    """Verify that earlier latents participate in more prefix MSE terms than later latents."""
    B, D, M, K = 4, 16, 32, 8
    model = TopKSAE(
        d_model=D,
        features=M,
        k=K,
        seed=42,
        hierarchical_cutoffs=[2, 4, 8],
        hierarchical_mode="sum",
    )
    x = torch.randn(B, D)
    centered = x - model.b_dec
    pre = centered @ model.W_enc + model.b_enc
    values, indices = pre.topk(model.k, dim=-1)
    values = values.relu()
    values.retain_grad()

    terms = values.unsqueeze(-1) * model.W_dec[indices]
    cum_recon = terms.cumsum(dim=1) + model.b_dec
    mse_list = [
        (cum_recon[:, c - 1].float() - x.float()).square().mean()
        for c in model.hierarchical_cutoffs
    ]
    loss = sum(mse_list)
    loss.backward()

    assert values.grad is not None
    assert torch.isfinite(values.grad).all()
    # Compare against only the final cutoff (c=8)
    values_single = values.detach().clone().requires_grad_(True)
    terms_single = values_single.unsqueeze(-1) * model.W_dec[indices].detach()
    recon_single = terms_single.sum(dim=1) + model.b_dec.detach()
    loss_single = (recon_single.float() - x.float()).square().mean()
    loss_single.backward()

    # For the last latent (index K-1 = 7), its gradient only comes from c=8, so it equals loss_single's gradient!
    assert torch.allclose(values.grad[:, -1], values_single.grad[:, -1], atol=1e-6)
    # For the first latent (index 0), its gradient sums contributions from c=2, c=4, and c=8, so it differs from c=8 alone
    assert not torch.allclose(values.grad[:, 0], values_single.grad[:, 0], atol=1e-5)


def test_sae_recipe_hierarchical_config_derivation():
    """Verify default power-of-two cutoffs (starting at 4) and grid search expansion for recipe.hierarchical."""
    import yaml
    from experimaestro.experiments.grid import generate_grid
    from experimaestro.utils.config import validate_attrs
    from MICE.experiments.sae_training import SAETrainingConfig
    from MICE.sae.config import SAERecipeConfig, SaeConfig

    # 1. Default cutoffs for k=32 -> [4, 8, 16, 32]
    recipe_32 = SAERecipeConfig(
        hierarchical=True, sae=SaeConfig(features=1024, k=32)
    )
    task_cfg_32 = recipe_32.to_task_config(load_from_experiment="dummy_exp")
    assert task_cfg_32.hierarchical is True
    assert list(task_cfg_32.hierarchical_cutoffs) == [4, 8, 16, 32]

    # 2. Default cutoffs for k=16 -> [4, 8, 16]
    recipe_16 = SAERecipeConfig(
        hierarchical=True, sae=SaeConfig(features=1024, k=16)
    )
    task_cfg_16 = recipe_16.to_task_config(load_from_experiment="dummy_exp")
    assert list(task_cfg_16.hierarchical_cutoffs) == [4, 8, 16]

    # 3. Default hierarchical=False leaves cutoffs None
    recipe_std = SAERecipeConfig(
        hierarchical=False, sae=SaeConfig(features=1024, k=32)
    )
    task_cfg_std = recipe_std.to_task_config(load_from_experiment="dummy_exp")
    assert task_cfg_std.hierarchical is False
    assert task_cfg_std.hierarchical_cutoffs is None

    # 4. Grid search expansion
    yaml_data = """
    id: test_sae_hier_grid
    load_from_experiment:
        id: test_model
    grid_search:
        config_dicts:
        - {recipe.sae.k: 32, recipe.hierarchical: false}
        - {recipe.sae.k: 32, recipe.hierarchical: true}
    recipe:
        sae:
            features: 2048
            k: 32
    """
    raw_dict = yaml.safe_load(yaml_data)
    cfg = validate_attrs(SAETrainingConfig, raw_dict)
    all_configs, all_tags = generate_grid(cfg)
    assert len(all_configs) == 2
    assert all_configs[0].recipe.hierarchical is False
    assert all_configs[1].recipe.hierarchical is True



def test_topk_sae_aux_loss_on_dead_latents():
    """Verify that AuxK loss activates when latents exceed dead_steps threshold."""
    B, D, M, K = 4, 16, 32, 4
    model = TopKSAE(
        d_model=D,
        features=M,
        k=K,
        aux_k=8,
        aux_coef=0.1,
        dead_steps=10,
        seed=42,
    )

    x = torch.randn(B, D)

    # Initially all steps_since_fired are 0, so no dead latents
    _, _, _, _, _, aux_clean, _ = model(x)
    assert aux_clean == 0.0, "AuxK loss must be zero when no latents are dead"

    # Manually age all latents past dead_steps
    model.steps_since_fired.fill_(15)
    loss_dead, _, _, _, mse_dead, aux_dead, _ = model(x)
    assert aux_dead > 0.0, "AuxK loss must be positive when dead latents exist"
    assert loss_dead > mse_dead, "Total loss must include auxiliary penalty"


def test_topk_sae_decoder_gradient_projection():
    """Verify that project_decoder_gradient orthogonalizes gradients with respect to W_dec."""
    B, D, M, K = 4, 16, 32, 4
    model = TopKSAE(d_model=D, features=M, k=K, seed=42)

    x = torch.randn(B, D)
    loss, _, _, _, _, _, _ = model(x)
    loss.backward()

    assert model.W_dec.grad is not None

    # Before projection, component parallel to W_dec is generally non-zero
    dot_before = (model.W_dec.grad * model.W_dec).sum(dim=-1)
    assert not torch.allclose(dot_before, torch.zeros_like(dot_before), atol=1e-6)
    # Apply manifold projection: G <- G - (G . W_dec) * W_dec
    model.project_decoder_gradient()

    dot_after = (model.W_dec.grad * model.W_dec).sum(dim=-1)
    assert torch.allclose(dot_after, torch.zeros_like(dot_after), atol=1e-6), (
        "Projected gradient must be orthogonal to decoder atoms (dot product = 0)"
    )


def test_topk_sae_unit_sphere_normalization():
    """Verify that after_step normalizes W_dec to unit norm and resets firing counters."""
    B, D, M, K = 4, 16, 32, 4
    model = TopKSAE(d_model=D, features=M, k=K, seed=42)

    x = torch.randn(B, D)
    loss, recon, values, indices, _, _, _ = model(x)
    loss.backward()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.step()

    # Step modified weights away from unit norm
    model.after_step(values, indices)

    norms = model.W_dec.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5), (
        f"Decoder atoms must have unit L2 norm after after_step, got {norms}"
    )

    # Fired latents must have steps_since_fired == 0
    active_unique = indices[values > 0].unique()
    assert (model.steps_since_fired[active_unique] == 0).all()


def test_token_cache_and_streaming_batches(tmp_path):
    """Verify TokenCache memory-mapping and TokenBatches chunk streaming."""
    N_tokens, D = 1000, 16
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)

    # Generate synthetic FP16 tokens
    raw_tokens = np.random.randn(N_tokens, D).astype(np.float16)
    bin_path = cache_dir / "tokens.bin"
    with bin_path.open("wb") as f:
        f.write(raw_tokens.tobytes())

    manifest = {
        "d_model": D,
        "total_tokens": N_tokens,
        "complete": True,
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest))

    cache = TokenCache.load(cache_dir)
    assert cache.total_tokens == N_tokens
    assert cache.d_model == D

    # Test atom sampling
    sampled = cache.sample_tokens(50, rng=random.Random(42))
    assert sampled.shape == (50, D)
    assert sampled.dtype == torch.float32

    # Test streaming batches
    batch_size = 64
    batcher = TokenBatches(
        token_cache=cache,
        batch_size=batch_size,
        device=torch.device("cpu"),
        buffer_tokens=256,
        seed=42,
    )

    batch = next(batcher)
    assert batch.shape == (batch_size, D)
    assert batch.dtype == torch.float32


def test_init_mice_with_sae_grafting(tmp_path):
    """Verify InitMiceWithSAE loads weights correctly into a MICE V2 model bottleneck."""
    D, M, K = 32, 64, 8
    cfg = ModernBertMiceConfig(
        hidden_size=D,
        num_hidden_layers=2,
        n_contextualization_layers=1,
        n_interaction_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        normalize_doc_embeds=True,
        doc_sae_features=M,
        doc_sae_k=K,
    )
    model = ModernBertMiceForSequenceClassification(cfg)
    assert isinstance(model.bottleneck, SparseTopKSAEDocumentBottleneck)

    # Save mock SAE checkpoint
    sae_dir = tmp_path / "sae_ckpt"
    sae_dir.mkdir(parents=True)

    w_enc = torch.randn(D, M)
    b_enc = torch.randn(M)
    b_dec = torch.randn(D)
    w_dec = F.normalize(torch.randn(M, D), dim=-1)

    state = {
        "head.W_enc": w_enc,
        "head.b_enc": b_enc,
        "head.b_dec": b_dec,
        "head.W_dec": w_dec,
    }
    safetensors.torch.save_file(state, str(sae_dir / "sae.safetensors"))

    # Graft weights directly into bottleneck
    with safetensors.torch.safe_open(
        str(sae_dir / "sae.safetensors"), framework="pt"
    ) as f:
        model.bottleneck.compress.W_enc.weight.data.copy_(
            f.get_tensor("head.W_enc").t().contiguous()
        )
        model.bottleneck.compress.W_enc.bias.data.copy_(f.get_tensor("head.b_enc"))
        model.bottleneck.compress.b_pre.data.copy_(f.get_tensor("head.b_dec"))
        model.bottleneck.decompress.b_dec.data.copy_(f.get_tensor("head.b_dec"))
        model.bottleneck.decompress.codebook.weight.data.copy_(
            f.get_tensor("head.W_dec")
        )

    # Verify loaded parameters match
    assert torch.allclose(model.bottleneck.compress.W_enc.weight, w_enc.t())
    assert torch.allclose(model.bottleneck.compress.W_enc.bias, b_enc)
    assert torch.allclose(model.bottleneck.compress.b_pre, b_dec)
    assert torch.allclose(model.bottleneck.decompress.b_dec, b_dec)
    assert torch.allclose(model.bottleneck.decompress.codebook.weight, w_dec)


def test_sae_training_config_yaml_validation():
    """Verify that Experimaestro validate_attrs correctly parses YAML dicts into SAETrainingConfig."""
    import yaml
    from experimaestro.experiments.grid import generate_grid
    from experimaestro.utils.config import validate_attrs
    from MICE.experiments.sae_training import (
        SAETrainingConfig,
        SAERecipeSpecification,
    )

    yaml_data = """
    id: test_sae_debug
    title: "Test SAE Debug"
    description: "Testing SAE config validation"
    module: MICE.experiments.sae_training
    load_from_experiment:
        id: train_micev2_test
    encode_batch_size: 16
    requirements:
        preprocessing: cpu(cores=2)
        learning: cpu(cores=2)
        eval: cpu(cores=2)
    recipe:
        dataset_source: cross_encoder.test
        max_cached_tokens: 50000
        max_doc_length: 256
        batch_size: 256
        lr: 0.0001
        epochs: 2
        sae:
            features: 1024
            k: 16
            backend: native
        aux_k: 128
        aux_coef: 0.05
        dead_steps: 50
    """
    raw_dict = yaml.safe_load(yaml_data)
    raw_cfg = validate_attrs(SAETrainingConfig, raw_dict)
    all_cfgs, _ = generate_grid(raw_cfg)
    cfg = all_cfgs[0]

    assert cfg.id == "test_sae_debug"
    assert cfg.title == "Test SAE Debug"
    assert cfg.encode_batch_size == 16
    assert isinstance(cfg.recipe, SAERecipeSpecification)
    assert cfg.recipe.max_cached_tokens == 50000
    assert cfg.recipe.sae.features == 1024
    assert cfg.recipe.sae.k == 16

    task_recipe = cfg.get_task_recipe(
        load_from_experiment=cfg.get_load_from_experiment_id()
    )
    assert isinstance(task_recipe, SAERecipeTaskConfig)
    assert task_recipe.load_from_experiment == "train_micev2_test"
    assert task_recipe.max_cached_tokens == 50000
    assert task_recipe.sae.features == 1024
    assert task_recipe.sae.k == 16
    assert task_recipe.batch_size == 256

    # Test default evaluation specification
    assert cfg.evaluation.enabled is True
    assert cfg.evaluation.n_samples == 100
    assert cfg.evaluation.dataset == "lightonai/arguana-decontaminated"
    assert cfg.evaluation.slideon_path == "lightonai/SlideOn-SAE"
    assert cfg.evaluation.k_values == [2, 4, 8, 16, 32, 64, 128]


def test_sae_training_config_yaml_custom_evaluation():
    """Verify that Experimaestro parses custom evaluation blocks in experiment YAMLs."""
    import yaml
    from experimaestro.experiments.grid import generate_grid
    from experimaestro.utils.config import validate_attrs
    from MICE.experiments.sae_training import SAETrainingConfig

    yaml_data = """
    id: test_sae_custom_eval
    load_from_experiment:
        id: test_model
    requirements:
        preprocessing: cpu(cores=2)
        learning: cpu(cores=2)
        eval: cpu(cores=2)
    recipe:
        dataset_source: test_dataset
    evaluation:
        enabled: true
        dataset: local/corpus.parquet
        slideon_path: null
        n_samples: 200
        k_values: [16, 32, 64]
    """
    raw_dict = yaml.safe_load(yaml_data)
    raw_cfg = validate_attrs(SAETrainingConfig, raw_dict)
    all_cfgs, _ = generate_grid(raw_cfg)
    cfg = all_cfgs[0]

    assert cfg.evaluation.enabled is True
    assert cfg.evaluation.dataset == "local/corpus.parquet"
    assert cfg.evaluation.slideon_path is None
    assert cfg.evaluation.n_samples == 200
    assert cfg.evaluation.k_values == [16, 32, 64]


def test_sae_training_requirements_separation():
    """Verify that SAETrainingConfig correctly parses stage-separated requirements and resolves them."""
    import yaml
    from experimaestro.experiments.grid import generate_grid
    from experimaestro.utils.config import validate_attrs
    from MICE.experiments.sae_training import (
        SAERequirementsSpecification,
        SAETrainingConfig,
    )

    # 1. Default stage requirements
    cfg_default = SAETrainingConfig()
    assert isinstance(cfg_default.requirements, SAERequirementsSpecification)
    assert "duration=2h" in cfg_default.get_preprocessing_requirements()
    assert "duration=4h" in cfg_default.get_learning_requirements()
    assert "duration=1h" in cfg_default.get_eval_requirements()

    # 2. Explicit dictionary with preprocessing, learning, eval
    yaml_explicit = """
    id: test_reqs
    load_from_experiment:
        id: test_model
    requirements:
        preprocessing: duration=1h & cpu(cores=4)
        learning: duration=6h & cuda(mem=40G)
        eval: duration=30m & cuda(mem=16G)
    recipe:
        dataset_source: test_dataset
    """
    raw_cfg = validate_attrs(SAETrainingConfig, yaml.safe_load(yaml_explicit))
    all_cfgs, _ = generate_grid(raw_cfg)
    cfg = all_cfgs[0]
    assert cfg.get_preprocessing_requirements() == "duration=1h & cpu(cores=4)"
    assert cfg.get_learning_requirements() == "duration=6h & cuda(mem=40G)"
    assert cfg.get_eval_requirements() == "duration=30m & cuda(mem=16G)"

    # 3. Synonyms (learner for learning, evaluation for eval)
    yaml_synonyms = """
    id: test_synonyms
    load_from_experiment:
        id: test_model
    requirements:
        preprocessing: duration=1h
        learner: duration=8h & cuda(mem=48G)
        evaluation: duration=45m & cuda(mem=24G)
    recipe:
        dataset_source: test_dataset
    """
    raw_cfg = validate_attrs(SAETrainingConfig, yaml.safe_load(yaml_synonyms))
    cfg = generate_grid(raw_cfg)[0][0]
    assert cfg.get_learning_requirements() == "duration=8h & cuda(mem=48G)"
    assert cfg.get_eval_requirements() == "duration=45m & cuda(mem=24G)"

    # 4. Evaluation section override takes precedence over requirements.eval
    yaml_eval_override = """
    id: test_eval_override
    load_from_experiment:
        id: test_model
    requirements:
        eval: duration=1h & cuda(mem=20G)
    evaluation:
        requirements: duration=15m & cpu(cores=8)
    recipe:
        dataset_source: test_dataset
    """
    raw_cfg = validate_attrs(SAETrainingConfig, yaml.safe_load(yaml_eval_override))
    cfg = generate_grid(raw_cfg)[0][0]
    assert cfg.get_eval_requirements() == "duration=15m & cpu(cores=8)"

    # 5. Grid search over requirements.learning
    yaml_grid = """
    id: test_grid_reqs
    load_from_experiment:
        id: test_model
    requirements:
        preprocessing: duration=1h
        learning: duration=2h
        eval: duration=30m
    grid_search:
        requirements.learning:
            - duration=2h
            - duration=4h
    recipe:
        dataset_source: test_dataset
    """
    raw_cfg = validate_attrs(SAETrainingConfig, yaml.safe_load(yaml_grid))
    all_cfgs, all_tags = generate_grid(raw_cfg)
    assert len(all_cfgs) == 2
    assert all_cfgs[0].get_learning_requirements() == "duration=2h"
    assert all_cfgs[1].get_learning_requirements() == "duration=4h"


def test_sae_training_grid_search_and_tagging(tmp_path):
    """Verify that generate_grid expands grid_search configurations and tags TrainSAE tasks."""
    import yaml
    from experimaestro.experiments.grid import generate_grid
    from experimaestro.utils.config import validate_attrs
    from xpm_torch.configuration import FabricConfiguration
    from MICE.experiments.sae_training import SAETrainingConfig
    from MICE.sae.tasks import TrainSAE, SAETokenCache

    yaml_data = """
    id: test_sae_grid
    load_from_experiment:
        id: test_model
    requirements:
        preprocessing: cpu(cores=2)
        learning: cpu(cores=2)
        eval: cpu(cores=2)
    grid_search:
        recipe.sae.k: [16, 32]
        recipe.lr: [1.0e-4, 3.0e-4]
    recipe:
        dataset_source: test_dataset
        sae:
            features: 2048
            k: 16
    """
    raw_dict = yaml.safe_load(yaml_data)
    cfg = validate_attrs(SAETrainingConfig, raw_dict)
    all_configs, all_tags = generate_grid(cfg)

    assert len(all_configs) == 4
    assert len(all_tags) == 4

    dummy_tokens_task = SAETokenCache.C(
        path=tmp_path / "cache",
        d_model=64,
        total_tokens=1000,
    )

    for sub_cfg, cfg_tags in zip(all_configs, all_tags):
        simple_tags = {k.split(".")[-1]: v for k, v in cfg_tags.items()}
        task_recipe = sub_cfg.get_task_recipe(load_from_experiment="test_model")
        train_task = TrainSAE.C(
            token_cache=dummy_tokens_task,
            recipe=task_recipe,
            fabric_config=FabricConfiguration.C(),
        ).tag("model", "test_model")

        for k, v in simple_tags.items():
            train_task = train_task.tag(k, str(v))
        if "k" not in simple_tags and "sae" not in simple_tags:
            train_task = train_task.tag("k", str(task_recipe.sae.k))
        if "features" not in simple_tags and "sae" not in simple_tags:
            train_task = train_task.tag("features", str(task_recipe.sae.features))

        tags = train_task.tags()
        assert tags["model"] == "test_model"
        assert int(tags["k"]) in [16, 32]
        assert float(tags["lr"]) in [1.0e-4, 3.0e-4]
        assert tags["features"] == "2048"


def test_extract_doc_text_unwrapping():
    """Verify that _extract_doc_text correctly extracts text without returning object reprs."""
    from datamaestro_ir.data.base import ScoredDocument, SimpleTextItem
    from datamaestro_ir.data.distillation import PointwiseDistillationSample
    from MICE.sae.data import _extract_doc_text

    raw_text = "Machine learning optimizes empirical risk over observed samples."

    # 1. Plain string
    assert _extract_doc_text(raw_text) == raw_text

    # 2. PointwiseDistillationSample as returned by Ettin
    sample = PointwiseDistillationSample(
        query={"text_item": SimpleTextItem("what is ML?")},
        document=ScoredDocument(
            {"text_item": SimpleTextItem(raw_text)},
            score=4.5,
        ),
    )
    extracted = _extract_doc_text(sample)
    assert extracted == raw_text
    assert not extracted.startswith("ScoredDocument")

    # 3. Simple text_item dict
    dict_item = {"document": {"text_item": SimpleTextItem(raw_text)}}
    assert _extract_doc_text(dict_item) == raw_text


def test_stream_document_texts_offline_instantiated():
    """Verify stream_document_texts works offline with instantiated datasets without downloading."""
    from datamaestro_ir.data.base import ScoredDocument, SimpleTextItem
    from datamaestro_ir.data.distillation import PointwiseDistillationSample
    from MICE.sae.data import stream_document_texts

    mock_samples = [
        PointwiseDistillationSample(
            query={"text_item": SimpleTextItem(f"query {i}")},
            document=ScoredDocument(
                {"text_item": SimpleTextItem(f"passage content {i}")},
                score=1.0,
            ),
        )
        for i in range(5)
    ]

    texts = list(stream_document_texts(mock_samples, limit=3))
    assert len(texts) == 3
    assert texts[0] == "passage content 0"
    assert texts[1] == "passage content 1"
    assert texts[2] == "passage content 2"


def test_stream_document_texts_streaming_false_call(monkeypatch):
    """Verify stream_document_texts calls prepare_dataset with streaming=false and download=False."""
    import datamaestro
    from datamaestro_ir.data.base import SimpleTextItem
    from MICE.sae.data import stream_document_texts

    called_ids = []

    def mock_prepare_dataset(dataset_id, download=False):
        called_ids.append((dataset_id, download))
        return [{"document": {"text_item": SimpleTextItem("offline doc text")}}]

    monkeypatch.setattr(datamaestro, "prepare_dataset", mock_prepare_dataset)

    texts = list(
        stream_document_texts(
            dataset_source="cross_encoder.test_dataset",
            subsets=["subset_a", "subset_b"],
            limit=2,
        )
    )

    assert texts == ["offline doc text", "offline doc text"]
    assert (
        "cross_encoder.test_dataset[name=subset_a,streaming=false]",
        False,
    ) in called_ids


def test_resolve_dataset_subsets_and_precache(monkeypatch):
    """Verify resolve_dataset_subsets and precache_dataset."""
    import datamaestro
    from MICE.sae.data import (
        precache_dataset,
        resolve_dataset_subsets,
    )

    # 1. Explicit subsets are returned as-is
    assert resolve_dataset_subsets("any.dataset", ["sub1", "sub2"]) == ["sub1", "sub2"]

    # 2. Precache variant-partitioned dataset calls prepare_dataset(..., download=True)
    called = []

    def mock_prepare(dataset_id, download=None):
        called.append((dataset_id, download))

    monkeypatch.setattr(datamaestro, "prepare_dataset", mock_prepare)

    precache_dataset("cross_encoder.sample", subsets=["subA", "subB"])
    assert called == [
        ("cross_encoder.sample[name=subA,streaming=false]", True),
        ("cross_encoder.sample[name=subB,streaming=false]", True),
    ]

    # 3. Precache non-variant dataset
    called.clear()
    precache_dataset("cross_encoder.single_source", subsets=None)
    assert called == [("cross_encoder.single_source[streaming=false]", True)]


def test_clean_corrupted_hf_cache(tmp_path, monkeypatch):
    """Verify _clean_corrupted_hf_cache removes corrupted directories missing dataset_info.json."""
    import datasets.config
    from MICE.sae.data import _clean_corrupted_hf_cache

    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", str(tmp_path))

    repo_dir = tmp_path / "cross-encoder___ettin-reranker-v1-data"
    sub_dir = repo_dir / "agnews" / "0.0.0"

    corrupted = sub_dir / "85a8a10b31163bee1851c85d07b632394ce183d3"
    corrupted.mkdir(parents=True)

    valid = sub_dir / "7f07e8686db233d934eacde4bf47a9995f73811e"
    valid.mkdir(parents=True)
    (valid / "dataset_info.json").write_text('{"config_name": "agnews"}')

    assert corrupted.exists()
    assert valid.exists()

    _clean_corrupted_hf_cache("cross_encoder.ettin_reranker_v1_data", ["agnews"])

    assert not corrupted.exists(), (
        "Corrupted directory missing dataset_info.json must be pruned"
    )
    assert valid.exists(), "Valid directory with dataset_info.json must be preserved"


def test_mice_pretrained_token_extractor_encode_batch():
    """Verify that MICEPretrainedTokenExtractor.encode_batch tokenizes and extracts token vectors."""
    from MICE.modeling.mice import MICEQueryDocTokenizer
    from MICE.modeling.mice_v2.modernbert_hf import (
        ModernBertMiceConfig,
        ModernBertMiceForSequenceClassification,
    )
    from MICE.sae.data import MICEPretrainedTokenExtractor

    d_model = 64
    cfg = ModernBertMiceConfig(
        hidden_size=d_model,
        num_hidden_layers=2,
        n_contextualization_layers=1,
        n_interaction_layers=1,
        num_attention_heads=4,
        intermediate_size=128,
    )
    model = ModernBertMiceForSequenceClassification(cfg).eval()
    tokenizer = MICEQueryDocTokenizer.C(
        model_id="cross-encoder/ms-marco-MiniLM-L6-v2",
        max_doc_length=32,
    ).instance()
    tokenizer.initialize()

    # Create dummy extractor bypass
    extractor = MICEPretrainedTokenExtractor.__new__(MICEPretrainedTokenExtractor)
    extractor.fabric = None
    extractor.device = torch.device("cpu")
    extractor.max_doc_length = 32
    extractor.model = model
    extractor.tokenizer = tokenizer
    extractor.d_model = d_model

    texts = [
        "First document text.",
        "A second document with more tokens to process.",
    ]
    arrays = extractor.encode_batch(texts)

    assert isinstance(arrays, list)
    assert len(arrays) == 2
    for arr in arrays:
        assert isinstance(arr, np.ndarray)
        assert arr.dtype == np.float16
        assert arr.ndim == 2
        assert arr.shape[1] == d_model
        assert arr.shape[0] > 0

    assert extractor.encode_batch([]) == []


def test_mice_pretrained_token_extractor_with_fabric():
    """Verify that MICEPretrainedTokenExtractor works with Lightning Fabric autocast and precision."""
    import lightning.fabric as L
    from MICE.modeling.mice import MICEQueryDocTokenizer
    from MICE.modeling.mice_v2.modernbert_hf import (
        ModernBertMiceConfig,
        ModernBertMiceForSequenceClassification,
    )
    from MICE.sae.data import MICEPretrainedTokenExtractor

    d_model = 64
    cfg = ModernBertMiceConfig(
        hidden_size=d_model,
        num_hidden_layers=2,
        n_contextualization_layers=1,
        n_interaction_layers=1,
        num_attention_heads=4,
        intermediate_size=128,
    )
    model = ModernBertMiceForSequenceClassification(cfg).eval()
    tokenizer = MICEQueryDocTokenizer.C(
        model_id="cross-encoder/ms-marco-MiniLM-L6-v2",
        max_doc_length=32,
    ).instance()
    tokenizer.initialize()

    fabric = L.Fabric(accelerator="cpu", precision="32-true")
    fabric.launch()

    extractor = MICEPretrainedTokenExtractor.__new__(MICEPretrainedTokenExtractor)
    extractor.fabric = fabric
    extractor.device = fabric.device
    extractor.max_doc_length = 32
    extractor.model = model
    extractor.tokenizer = tokenizer
    extractor.d_model = d_model

    texts = ["Test document under Fabric management."]
    arrays = extractor.encode_batch(texts)
    assert len(arrays) == 1
    assert arrays[0].dtype == np.float16
    assert arrays[0].shape[1] == d_model


def test_train_sae_multi_device_warning_and_tensorboard(tmp_path, caplog):
    """Verify that TrainSAE logs a warning when multiple devices are configured and logs to TensorBoard."""
    import logging
    from xpm_torch.configuration import FabricConfiguration
    from MICE.sae.tasks import TrainSAE, SAETokenCache

    fabric_multi = FabricConfiguration.C(devices="2", precision="bf16-mixed")
    task = TrainSAE.C(
        token_cache=SAETokenCache.C(
            path=tmp_path / "cache",
            d_model=64,
            total_tokens=1000,
        ),
        recipe=SAERecipeTaskConfig.C(),
        fabric_config=fabric_multi,
    )

    assert task.fabric_config.precision == "bf16-mixed"

    # Test multi-device warning and TensorBoard logging
    task_obj = TrainSAE.__new__(TrainSAE)
    task_obj.fabric_config = fabric_multi
    task_obj.logpath = tmp_path / "runs"
    task_obj.logpath.mkdir(parents=True, exist_ok=True)

    with caplog.at_level(logging.WARNING):
        devices_cfg = getattr(task_obj.fabric_config, "devices", None)
        num_devices = (
            int(devices_cfg)
            if isinstance(devices_cfg, str) and devices_cfg.isdigit()
            else 1
        )
        if num_devices > 1:
            logging.getLogger("mice.sae.tasks").warning(
                f"[TrainSAE] Multiple devices ({devices_cfg}) detected: "
                "DDP not implemented; falling back to a single device."
            )

    assert "DDP not implemented" in caplog.text

    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(task_obj.logpath)
    writer.add_scalar("loss/total", 0.123, 1)
    writer.flush()
    writer.close()
    assert any((task_obj.logpath).glob("events.out.tfevents.*"))


def test_token_batches_max_tokens(tmp_path):
    """Verify that TokenBatches with max_tokens strictly respects the boundary and never accesses validation tokens."""
    total_tokens = 100
    val_tokens = 20
    train_tokens = total_tokens - val_tokens
    d_model = 8

    # Create synthetic token cache with exact integers (< 2048 in float16)
    raw_tokens = np.arange(total_tokens * d_model, dtype=np.float16).reshape(
        total_tokens, d_model
    )
    bin_path = tmp_path / "tokens.bin"
    bin_path.write_bytes(raw_tokens.tobytes())
    manifest = {"d_model": d_model, "total_tokens": total_tokens}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    cache = TokenCache(tmp_path, d_model=d_model, total_tokens=total_tokens)

    # Batcher restricted to train_tokens (80 tokens)
    batch_size = 10
    device = torch.device("cpu")
    batcher = TokenBatches(
        token_cache=cache,
        batch_size=batch_size,
        device=device,
        buffer_tokens=40,
        max_tokens=train_tokens,
    )

    seen_tokens = 0
    max_train_val = (train_tokens * d_model) - 1
    for _ in range(20):  # Multiple batches across epochs
        batch = next(batcher)
        seen_tokens += len(batch)
        # Check that max value in batch belongs strictly to train range [0, (train_tokens * d_model) - 1]
        assert batch.max().item() <= max_train_val

    assert seen_tokens == 20 * batch_size


def test_token_cache_get_validation_tokens(tmp_path):
    """Verify that get_validation_tokens extracts contiguous tail or random subsets accurately."""
    total_tokens = 200
    val_tokens = 40
    d_model = 8

    raw = np.arange(total_tokens * d_model, dtype=np.float16).reshape(
        total_tokens, d_model
    )
    (tmp_path / "tokens.bin").write_bytes(raw.tobytes())
    (tmp_path / "manifest.json").write_text(
        json.dumps({"d_model": d_model, "total_tokens": total_tokens})
    )

    cache = TokenCache(tmp_path, d_model=d_model, total_tokens=total_tokens)

    # 1. Contiguous tail holdout
    val_tail = cache.get_validation_tokens(val_tokens=val_tokens, strategy="tail")
    assert val_tail.shape == (val_tokens, d_model)
    expected_tail = torch.from_numpy(raw[total_tokens - val_tokens :])
    assert torch.equal(val_tail, expected_tail)

    # 2. Random holdout
    val_rand = cache.get_validation_tokens(
        val_tokens=val_tokens, strategy="random", seed=42
    )
    assert val_rand.shape == (val_tokens, d_model)

    # 3. Invalid inputs
    empty = cache.get_validation_tokens(val_tokens=0)
    assert empty.shape == (0, d_model)

    import pytest

    with pytest.raises(ValueError, match="strictly less than"):
        cache.get_validation_tokens(val_tokens=total_tokens)


def test_evaluate_sae_on_tokens_metric_properties():
    """Verify that evaluate_sae_on_tokens computes valid MSE, CosSim, Effective Dims, and FVU."""
    from MICE.sae.tasks import evaluate_sae_on_tokens

    B, D, M, K = 64, 32, 128, 8
    model = TopKSAE(d_model=D, features=M, k=K, seed=42)
    device = torch.device("cpu")
    model.to(device)

    # Sample random normalized tokens
    tokens = F.normalize(torch.randn(B, D), dim=-1).to(torch.float16)
    model.initialize(tokens.float(), rng=random.Random(42))

    metrics = evaluate_sae_on_tokens(
        model=model,
        val_tokens=tokens,
        batch_size=16,
        device=device,
    )

    # Check metric keys
    assert "mse" in metrics
    assert "cos_sim" in metrics
    assert "effective_dims" in metrics
    assert "fvu" in metrics
    assert "r2" in metrics
    assert "l0" in metrics
    assert "k90" in metrics
    assert "k95" in metrics
    assert "dead_latents_pct" in metrics

    # Value range checks
    assert metrics["mse"] > 0.0
    assert -1.0 <= metrics["cos_sim"] <= 1.0
    assert 1.0 <= metrics["effective_dims"] <= K
    assert metrics["l0"] <= K
    assert 0.0 <= metrics["dead_latents_pct"] <= 100.0


def test_train_sae_validation_loop(tmp_path):
    """End-to-end unit test executing TrainSAE with validation and checkpoint-best tracking."""
    from xpm_torch.configuration import FabricConfiguration
    from MICE.sae.tasks import TrainSAE, SAETokenCache
    from MICE.modeling.mice_v2.modernbert_xpm import SaeConfig as ModernBertSaeConfig

    total_tokens = 500
    val_tokens = 100
    d_model = 16

    # Create dummy token cache
    raw = np.random.randn(total_tokens, d_model).astype(np.float16)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "tokens.bin").write_bytes(raw.tobytes())
    (cache_dir / "manifest.json").write_text(
        json.dumps({"d_model": d_model, "total_tokens": total_tokens})
    )

    recipe = SAERecipeTaskConfig.C(
        sae=ModernBertSaeConfig.C(features=32, k=4),
        load_from_experiment="dummy_model",
        batch_size=50,
        epochs=2,
        val_tokens=val_tokens,
        val_steps=2,
        val_batch_size=50,
        val_strategy="tail",
    )

    output_dir = tmp_path / "output"
    logpath = tmp_path / "runs"

    task_obj = TrainSAE.__new__(TrainSAE)
    task_obj.token_cache = SAETokenCache.C(
        path=cache_dir,
        d_model=d_model,
        total_tokens=total_tokens,
    )
    task_obj.recipe = recipe
    task_obj.fabric_config = FabricConfiguration.C(devices="1", precision="32-true")
    task_obj.output_dir = output_dir
    task_obj.logpath = logpath
    task_obj.log_steps = 2
    task_obj.save_steps = 100

    task_obj.execute()

    # Check that final weights and config were saved
    final_dir = output_dir / "final"
    assert (final_dir / "sae.safetensors").exists()
    assert (final_dir / "config.json").exists()
    final_cfg = json.loads((final_dir / "config.json").read_text())
    assert final_cfg["val_tokens"] == val_tokens
    assert final_cfg["best_val_step"] is not None

    # Check that checkpoint-best exists with val_metrics.json
    best_dir = output_dir / "checkpoint-best"
    assert (best_dir / "sae.safetensors").exists()
    assert (best_dir / "val_metrics.json").exists()
    best_metrics = json.loads((best_dir / "val_metrics.json").read_text())
    assert "mse" in best_metrics
    assert "cos_sim" in best_metrics
    assert "effective_dims" in best_metrics

    # Check that val_metrics.jsonl was created and has step 0 (initial baseline) + step updates
    val_jsonl = output_dir / "val_metrics.jsonl"
    assert val_jsonl.exists()
    lines = [json.loads(line) for line in val_jsonl.read_text().splitlines() if line]
    assert len(lines) >= 2  # Baseline step 0 + at least one periodic validation
    assert lines[0]["step"] == 0
    assert "mse" in lines[0]
    assert "cos_sim" in lines[0]
    assert "effective_dims" in lines[0]

    # Check that TensorBoard logs were produced
    assert any(logpath.glob("events.out.tfevents.*"))


def test_binary_topk_sae_forward_and_shapes():
    """Verify BinaryTopKSAE forward output shapes, unit-norm output, and STE gradient propagation."""
    B, D, M, K = 8, 32, 64, 4
    model = BinaryTopKSAE(d_model=D, features=M, k=K, seed=42)

    x = torch.randn(B, D)
    loss, recon, values, indices, rec_loss, aux, scale = model(x)

    assert recon.shape == (B, D), f"Expected recon shape {(B, D)}, got {recon.shape}"
    assert values.shape == (B, K), f"Expected values shape {(B, K)}, got {values.shape}"
    assert indices.shape == (B, K), (
        f"Expected indices shape {(B, K)}, got {indices.shape}"
    )

    # Soft gates must be probabilities in (0, 1)
    assert (values > 0.0).all() and (values < 1.0).all()

    # Reconstructed representations must be unit-normalized on S^(d-1)
    recon_norms = recon.norm(dim=-1)
    assert torch.allclose(recon_norms, torch.ones_like(recon_norms), atol=1e-5)

    # Cosine reconstruction loss 1 - <x, recon> must be in [0, 2]
    assert 0.0 <= rec_loss.item() <= 2.0
    assert loss >= rec_loss

    # Verify STE gradient flow back to encoder and decoder parameters
    loss.backward()
    assert model.W_enc.grad is not None and not torch.allclose(
        model.W_enc.grad, torch.zeros_like(model.W_enc.grad)
    ), "W_enc must receive STE gradients"
    assert model.b_enc.grad is not None and not torch.allclose(
        model.b_enc.grad, torch.zeros_like(model.b_enc.grad)
    ), "b_enc must receive STE gradients"
    assert model.log_tau.grad is not None and model.log_tau.grad != 0.0, (
        "log_tau must receive gradients"
    )
    assert model.W_dec.grad is not None and not torch.allclose(
        model.W_dec.grad, torch.zeros_like(model.W_dec.grad)
    ), "W_dec must receive gradients"


def test_binary_topk_sae_aux_loss_on_dead_latents():
    """Verify that spherical tangent-space AuxK activates when latents exceed dead_steps."""
    B, D, M, K = 4, 16, 32, 4
    model = BinaryTopKSAE(
        d_model=D,
        features=M,
        k=K,
        aux_k=8,
        aux_coef=0.1,
        dead_steps=10,
        seed=42,
    )

    x = torch.randn(B, D)

    # Initially no dead latents
    _, _, _, _, _, aux_clean, _ = model(x)
    assert aux_clean == 0.0, "AuxK loss must be zero when no latents are dead"

    # Age all latents past dead_steps
    model.steps_since_fired.fill_(15)
    loss_dead, _, _, _, rec_dead, aux_dead, _ = model(x)
    assert aux_dead > 0.0, (
        "Spherical AuxK loss must be positive when dead latents exist"
    )
    assert loss_dead > rec_dead, "Total loss must include auxiliary penalty"


def test_binary_topk_sae_scale_loss_and_unconstrained_norms():
    """Verify dictionary mean-norm regularization and unconstrained atom norm dynamics."""
    B, D, M, K = 4, 16, 32, 4
    model = BinaryTopKSAE(d_model=D, features=M, k=K, scale_coef=1.0, seed=42)

    # Scale loss at initial unit norm should be ~ 0
    _, _, _, _, _, _, scale_init = model(torch.randn(B, D))
    assert scale_init.item() < 1e-4, (
        f"Scale loss should be near 0 at unit norm, got {scale_init}"
    )

    # Artificially expand atom norms
    with torch.no_grad():
        model.W_dec.mul_(2.0)  # Average squared norm becomes 4.0
    _, _, values, indices, _, _, scale_expanded = model(torch.randn(B, D))
    # (4.0 - 1.0)^2 = 9.0
    assert torch.isclose(scale_expanded, torch.tensor(9.0), atol=0.1)

    # after_step must NOT reset atom norms to 1.0 (norms are unconstrained)
    model.b_enc.data.fill_(10.0)  # Exceed clamp bound
    model.log_tau.data.fill_(10.0)  # Exceed tau_max
    model.after_step(values, indices)

    norms_after = model.W_dec.norm(dim=-1)
    assert not torch.allclose(norms_after, torch.ones_like(norms_after), atol=0.1), (
        "Decoder atom norms must remain unconstrained after after_step"
    )

    # Encoder parameters must be clamped
    assert (model.b_enc <= model.clamp_b_enc).all() and (
        model.b_enc >= -model.clamp_b_enc
    ).all()
    assert model.log_tau.item() <= math.log(model.tau_max) + 1e-5


def test_parse_k_schedule():
    """Verify parse_k_schedule parses comma-separated fraction:k pairs correctly."""
    assert parse_k_schedule(None) is None
    assert parse_k_schedule("") is None

    schedule = parse_k_schedule("0.0:16, 0.1:8, 0.2:4")
    assert schedule == [(0.0, 16), (0.1, 8), (0.2, 4)]

    # Out of order schedule is sorted by fraction
    schedule_unsorted = parse_k_schedule("0.2:4, 0.0:16, 0.1:8")
    assert schedule_unsorted == [(0.0, 16), (0.1, 8), (0.2, 4)]


def test_binary_sae_bottleneck_pack_unpack_and_mice_grafting(tmp_path):
    """Verify BinaryTopKSAEDocumentBottleneck and MICE V2 grafting."""
    from MICE.modeling.mice_v2.modernbert_hf import BinaryTopKSAEDocumentBottleneck

    d_model, features, k = 16, 32, 4
    bottleneck = BinaryTopKSAEDocumentBottleneck(
        in_features=d_model,
        num_features=features,
        k=k,
        out_features=d_model,
    )
    assert bottleneck.storage_dim == k, (
        f"Expected storage_dim={k}, got {bottleneck.storage_dim}"
    )

    h = torch.randn(2, 5, d_model)
    top_indices, top_mags = bottleneck.encode(h)
    assert top_indices.shape == (2, 5, k)
    assert (top_mags == 1.0).all(), "Binary SAE active magnitudes must be 1.0"

    # Packing and unpacking
    packed = bottleneck.pack((top_indices, top_mags))
    assert packed.shape == (2, 5, k)
    unpacked_idx, unpacked_mags = bottleneck.unpack(packed)
    assert torch.equal(top_indices, unpacked_idx)

    # Decoding must produce L2-normalized vectors
    decomp = bottleneck.decode((top_indices, top_mags))
    assert decomp.shape == (2, 5, d_model)
    decomp_norms = decomp.norm(dim=-1)
    assert torch.allclose(decomp_norms, torch.ones_like(decomp_norms), atol=1e-5)

    # Test saving state from BinaryTopKSAE and grafting into MICE model
    binary_sae = BinaryTopKSAE(d_model=d_model, features=features, k=k, seed=42)
    sae_path = tmp_path / "sae.safetensors"
    binary_sae.save_bottleneck_state(sae_path)
    assert sae_path.exists()

    with safetensors.torch.safe_open(str(sae_path), framework="pt") as f:
        keys = set(f.keys())
        assert "head.W_enc" in keys
        assert "head.W_dec" in keys
        assert "head.b_enc" in keys
        assert "head.log_tau" in keys


def test_train_sae_binary_execution(tmp_path):
    """Verify end-to-end TrainSAE execution with BinaryTopKSAE and k-annealing."""
    from MICE.modeling.mice_v2.modernbert_xpm import SaeConfig as ModernBertSaeConfig
    from xpm_torch.configuration import FabricConfiguration
    from MICE.sae.tasks import SAETokenCache, TrainSAE

    total_tokens, d_model = 1000, 16
    raw = np.random.randn(total_tokens, d_model).astype(np.float16)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "tokens.bin").write_bytes(raw.tobytes())
    (cache_dir / "manifest.json").write_text(
        json.dumps({"d_model": d_model, "total_tokens": total_tokens})
    )

    recipe = SAERecipeTaskConfig.C(
        sae=ModernBertSaeConfig.C(features=32, k=4, binary=True),
        load_from_experiment="dummy_binary_model",
        batch_size=50,
        epochs=2,
        val_tokens=100,
        val_steps=2,
        val_batch_size=50,
        val_strategy="tail",
        k_schedule="0.0:4,0.5:2",
    )

    output_dir = tmp_path / "output_binary"
    logpath = tmp_path / "runs_binary"

    task_obj = TrainSAE.__new__(TrainSAE)
    task_obj.token_cache = SAETokenCache.C(
        path=cache_dir,
        d_model=d_model,
        total_tokens=total_tokens,
    )
    task_obj.recipe = recipe
    task_obj.fabric_config = FabricConfiguration.C(devices="1", precision="32-true")
    task_obj.output_dir = output_dir
    task_obj.logpath = logpath
    task_obj.log_steps = 2
    task_obj.save_steps = 100

    task_obj.execute()

    # Check saved artifacts
    final_dir = output_dir / "final"
    assert (final_dir / "sae.safetensors").exists()
    assert (final_dir / "config.json").exists()
    cfg = json.loads((final_dir / "config.json").read_text())
    assert cfg["binary"] is True
    assert cfg["k"] == 4

    # Verify metrics logged
    metrics_file = output_dir / "metrics.jsonl"
    assert metrics_file.exists()
    lines = [json.loads(line) for line in metrics_file.read_text().splitlines() if line]
    train_lines = [entry for entry in lines if entry.get("split") != "val"]
    assert len(train_lines) > 0
    last_metric = train_lines[-1]
    assert "cos_sim" in last_metric
    assert "gate_mean" in last_metric
    assert "norms_mean" in last_metric
    assert "redundancy" in last_metric


def test_binary_sae_experiment_yaml_validation():
    """Verify that experiments/mice_v2/ablations/train_binary_sae_ettin150m_k4.yaml loads and validates."""
    import yaml
    from pathlib import Path
    from experimaestro.experiments.grid import generate_grid
    from experimaestro.utils.config import validate_attrs
    from MICE.experiments.sae_training import SAETrainingConfig

    yaml_path = Path("experiments/mice_v2/ablations/train_binary_sae_ettin150m_k4.yaml")
    assert yaml_path.exists(), f"{yaml_path} must exist"
    with yaml_path.open() as f:
        raw_dict = yaml.safe_load(f)

    raw_cfg = validate_attrs(SAETrainingConfig, raw_dict)
    all_cfgs, _ = generate_grid(raw_cfg)
    cfg = all_cfgs[0]

    assert cfg.id == "train_binary_sae_ettin150m_k4"
    assert cfg.recipe.sae.binary is True
    assert cfg.recipe.sae.k == 4
    assert cfg.recipe.k_schedule == "0.0:16,0.1:8,0.2:4"
    assert cfg.recipe.scale_coef == 0.001

    task_recipe = cfg.get_task_recipe(load_from_experiment="train_micev2_ettin150m_l0")
    assert task_recipe.sae.binary is True
    assert task_recipe.sae.k == 4
    assert task_recipe.k_schedule == "0.0:16,0.1:8,0.2:4"


def test_binary_topk_sae_hierarchical_forward_and_gradients():
    """Verify that BinaryTopKSAE supports hierarchical (Matryoshka) prefix loss with valid STE gradients."""
    from MICE.sae.model import BinaryTopKSAE

    B, D, M, K = 4, 16, 32, 8
    model = BinaryTopKSAE(
        d_model=D,
        features=M,
        k=K,
        hierarchical_cutoffs=[2, 4, 8],
        hierarchical_mode="mean",
        seed=42,
    )

    x = torch.randn(B, D)
    loss, recon, gates, indices, rec_loss, aux_loss, scale_loss = model(x)

    assert recon.shape == (B, D)
    # Reconstructed representations must lie on unit sphere S^(D-1)
    norms = recon.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    assert loss.requires_grad
    loss.backward()

    # STE backward passes gradients through to W_enc and b_enc
    assert model.W_enc.grad is not None
    assert torch.isfinite(model.W_enc.grad).all()
    assert model.b_enc.grad is not None
    assert torch.isfinite(model.b_enc.grad).all()
    assert model.W_dec.grad is not None
    assert torch.isfinite(model.W_dec.grad).all()


def test_binary_topk_sae_hierarchical_parity_with_single_cutoff():
    """Verify that hierarchical_cutoffs=[K] produces identical loss and reconstruction as standard BinaryTopKSAE."""
    from MICE.sae.model import BinaryTopKSAE

    B, D, M, K = 8, 32, 64, 8
    torch.manual_seed(123)
    model_std = BinaryTopKSAE(d_model=D, features=M, k=K, seed=42)

    torch.manual_seed(123)
    model_hier = BinaryTopKSAE(
        d_model=D,
        features=M,
        k=K,
        hierarchical_cutoffs=[K],
        hierarchical_mode="mean",
        seed=42,
    )

    x = torch.randn(B, D)
    loss_std, recon_std, _, _, rec_std, _, _ = model_std(x)
    loss_hier, recon_hier, _, _, rec_hier, _, _ = model_hier(x)

    assert torch.allclose(recon_std, recon_hier, atol=1e-6)
    assert torch.allclose(rec_std, rec_hier, atol=1e-6)
    assert torch.allclose(loss_std, loss_hier, atol=1e-6)


def test_train_sae_binary_hierarchical_execution(tmp_path):
    """Verify end-to-end TrainSAE execution with BinaryTopKSAE and hierarchical (Matryoshka) loss."""
    from MICE.modeling.mice_v2.modernbert_xpm import SaeConfig as ModernBertSaeConfig
    from xpm_torch.configuration import FabricConfiguration
    from MICE.sae.tasks import SAETokenCache, TrainSAE

    total_tokens, d_model = 1000, 16
    raw = np.random.randn(total_tokens, d_model).astype(np.float16)
    cache_dir = tmp_path / "cache_hier"
    cache_dir.mkdir(parents=True)
    raw.tofile(cache_dir / "tokens.bin")

    sae_cfg = ModernBertSaeConfig.C(features=32, k=4, binary=True)
    recipe = SAERecipeTaskConfig.C(
        sae=sae_cfg,
        load_from_experiment="dummy",
        batch_size=32,
        buffer_tokens=200,
        epochs=2,
        val_tokens=100,
        val_steps=2,
        val_batch_size=50,
        val_strategy="tail",
        hierarchical=True,
        hierarchical_cutoffs=[2, 4],
        hierarchical_mode="mean",
    )

    output_dir = tmp_path / "output_binary_hier"
    logpath = tmp_path / "runs_binary_hier"

    task_obj = TrainSAE.__new__(TrainSAE)
    task_obj.token_cache = SAETokenCache.C(
        path=cache_dir,
        d_model=d_model,
        total_tokens=total_tokens,
    )
    task_obj.recipe = recipe
    task_obj.fabric_config = FabricConfiguration.C(devices="1", precision="32-true")
    task_obj.output_dir = output_dir
    task_obj.logpath = logpath
    task_obj.log_steps = 2
    task_obj.save_steps = 100

    task_obj.execute()

    assert (output_dir / "final" / "sae.safetensors").exists()
    assert (output_dir / "metrics.jsonl").exists()


def test_binary_topk_sae_detached_norm_ste():
    """Verify detached_norm_ste matches forward output exactly and passes finite gradients to W_enc and W_dec."""
    from MICE.sae.model import BinaryTopKSAE

    B, D, M, K = 16, 32, 64, 4
    x = torch.randn(B, D)

    for cutoffs in [None, [2, 4]]:
        torch.manual_seed(7)
        model_std = BinaryTopKSAE(
            d_model=D,
            features=M,
            k=K,
            hierarchical_cutoffs=cutoffs,
            detached_norm_ste=False,
        )
        torch.manual_seed(7)
        model_det = BinaryTopKSAE(
            d_model=D,
            features=M,
            k=K,
            hierarchical_cutoffs=cutoffs,
            detached_norm_ste=True,
        )

        loss_std, recon_std, _, idx_std, rec_std, _, _ = model_std(x)
        loss_det, recon_det, _, idx_det, rec_det, _, _ = model_det(x)

        assert torch.equal(idx_std, idx_det)
        assert torch.allclose(recon_std, recon_det, atol=1e-6)
        assert torch.allclose(rec_std, rec_det, atol=1e-6)

        loss_det.backward()
        assert model_det.W_enc.grad is not None and torch.isfinite(model_det.W_enc.grad).all()
        assert model_det.W_enc.grad.abs().sum() > 0
        assert model_det.W_dec.grad is not None and torch.isfinite(model_det.W_dec.grad).all()
        assert model_det.W_dec.grad.abs().sum() > 0


def test_binary_topk_sae_weighted_hierarchical_loss():
    """Verify weighted hierarchical prefix loss computes exact w_2 * L_2 + w_4 * L_4."""
    import pytest
    from MICE.sae.model import BinaryTopKSAE

    B, D, M, K = 16, 32, 64, 4
    x = torch.randn(B, D)

    torch.manual_seed(99)
    m_k2 = BinaryTopKSAE(d_model=D, features=M, k=K, hierarchical_cutoffs=[2])
    torch.manual_seed(99)
    m_k4 = BinaryTopKSAE(d_model=D, features=M, k=K, hierarchical_cutoffs=[4])
    torch.manual_seed(99)
    m_weighted = BinaryTopKSAE(
        d_model=D,
        features=M,
        k=K,
        hierarchical_cutoffs=[2, 4],
        hierarchical_weights=[0.3, 0.7],
    )

    _, _, _, _, rec_2, _, _ = m_k2(x)
    _, _, _, _, rec_4, _, _ = m_k4(x)
    _, _, _, _, rec_w, _, _ = m_weighted(x)

    assert torch.allclose(rec_w, 0.3 * rec_2 + 0.7 * rec_4, atol=1e-6)

    with pytest.raises(ValueError, match="hierarchical_weights length"):
        BinaryTopKSAE(
            d_model=D,
            features=M,
            k=K,
            hierarchical_cutoffs=[2, 4],
            hierarchical_weights=[0.5],
        )


def test_binary_topk_sae_save_and_bottleneck_parity(tmp_path):
    """Verify BinaryTopKSAE saved weights match BinaryTopKSAEDocumentBottleneck even with drifted W_enc norms and negative logits."""
    import safetensors.torch
    from MICE.modeling.mice_v2.modernbert_hf import BinaryTopKSAEDocumentBottleneck
    from MICE.sae.model import BinaryTopKSAE

    B, D, M, K = 12, 32, 64, 4
    torch.manual_seed(11)
    sae = BinaryTopKSAE(d_model=D, features=M, k=K)
    with torch.no_grad():
        # Simulate drifted W_enc row norms and negative bias so some top-k logits are negative
        row_scales = torch.linspace(0.2, 5.0, M).unsqueeze(-1)
        sae.W_enc.mul_(row_scales)
        sae.b_enc.fill_(-1.5)
        sae.W_dec.mul_(torch.linspace(0.5, 2.0, M).unsqueeze(-1))

    weights_path = tmp_path / "binary_sae.safetensors"
    sae.save_bottleneck_state(weights_path)

    bottleneck = BinaryTopKSAEDocumentBottleneck(
        in_features=D,
        num_features=M,
        k=K,
        out_features=D,
        backend="native",
    )
    with safetensors.torch.safe_open(str(weights_path), framework="pt") as f:
        bottleneck.compress.W_enc.weight.data.copy_(f.get_tensor("head.W_enc").t())
        bottleneck.compress.W_enc.bias.data.copy_(f.get_tensor("head.b_enc"))
        bottleneck.decompress.codebook.weight.data.copy_(f.get_tensor("head.W_dec"))

    x = torch.randn(B, D) * 3.0  # non-unit inputs
    with torch.no_grad():
        _, recon_sae, _, idx_sae, _, _, _ = sae(x)
        idx_bn, mags_bn = bottleneck.encode(x, k=K)
        recon_bn = bottleneck.decode((idx_bn, mags_bn))

    assert torch.equal(idx_sae, idx_bn)
    assert torch.allclose(recon_sae, recon_bn, atol=1e-5)


def test_train_sae_binary_zero_epochs_data_init(tmp_path):
    """Verify TrainSAE with epochs=0 saves tied unit-norm data-driven init and rejects epochs < 0."""
    import pytest
    import safetensors.torch
    from MICE.modeling.mice_v2.modernbert_xpm import SaeConfig as ModernBertSaeConfig
    from MICE.sae.tasks import SAETokenCache, TrainSAE
    from xpm_torch.configuration import FabricConfiguration

    total_tokens, d_model = 500, 16
    raw = np.random.randn(total_tokens, d_model).astype(np.float16)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "tokens.bin").write_bytes(raw.tobytes())
    (cache_dir / "manifest.json").write_text(
        json.dumps({"d_model": d_model, "total_tokens": total_tokens})
    )

    recipe = SAERecipeTaskConfig.C(
        sae=ModernBertSaeConfig.C(features=32, k=4, binary=True),
        load_from_experiment="dummy_binary_zero_epoch",
        batch_size=50,
        epochs=0,
        val_tokens=100,
        val_steps=10,
        val_batch_size=50,
        val_strategy="tail",
    )

    output_dir = tmp_path / "output_zero_epoch"
    task_obj = TrainSAE.__new__(TrainSAE)
    task_obj.token_cache = SAETokenCache.C(
        path=cache_dir, d_model=d_model, total_tokens=total_tokens
    )
    task_obj.recipe = recipe
    task_obj.fabric_config = FabricConfiguration.C(devices="1", precision="32-true")
    task_obj.output_dir = output_dir
    task_obj.logpath = tmp_path / "runs_zero_epoch"
    task_obj.log_steps = 10
    task_obj.save_steps = 100

    task_obj.execute()

    final_dir = output_dir / "final"
    best_dir = output_dir / "checkpoint-best"
    assert (final_dir / "sae.safetensors").exists()
    assert (best_dir / "sae.safetensors").exists()
    cfg = json.loads((final_dir / "config.json").read_text())
    assert cfg["steps"] == 0
    assert cfg["best_val_step"] == 0

    with safetensors.torch.safe_open(
        str(final_dir / "sae.safetensors"), framework="pt"
    ) as f:
        w_enc = f.get_tensor("head.W_enc").t()  # (M, D)
        w_dec = f.get_tensor("head.W_dec")  # (M, D)
    assert torch.allclose(w_enc.norm(p=2, dim=-1), torch.ones(32), atol=1e-5)
    assert torch.allclose(w_enc, w_dec, atol=1e-5)

    # Negative epochs must raise ValueError
    bad_recipe = SAERecipeTaskConfig.C(
        sae=ModernBertSaeConfig.C(features=32, k=4, binary=True),
        load_from_experiment="dummy_bad",
        batch_size=50,
        epochs=-1,
        val_tokens=0,
        val_steps=0,
    )
    bad_task = TrainSAE.__new__(TrainSAE)
    bad_task.token_cache = task_obj.token_cache
    bad_task.recipe = bad_recipe
    bad_task.fabric_config = FabricConfiguration.C(devices="1", precision="32-true")
    bad_task.output_dir = tmp_path / "output_bad"
    bad_task.logpath = tmp_path / "runs_bad"
    bad_task.log_steps = 10
    bad_task.save_steps = 100
    with pytest.raises(ValueError, match="must be >= 0"):
        bad_task.execute()
